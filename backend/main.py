import io
import logging
import os
import time
import warnings
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError
import tensorflow as tf

from patches import denoise_image

# Ограничиваем размер загруженного файла и отдельно число пикселей изображения.
# Предупреждение Pillow о превышении лимита пикселей обрабатывается как ошибка.
MAX_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 4_000_000
ALLOWED = {'.png': 'PNG', '.jpg': 'JPEG', '.jpeg': 'JPEG'}
# Записываем сообщения в консоль контейнера и в файл с ротацией.
# Каталог логов подключён через Docker volume и сохраняется при пересоздании контейнера.
logger = logging.getLogger('denoiser')
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
log_path = Path(os.getenv('LOG_PATH', '/app/logs/service.log'))
log_path.parent.mkdir(parents=True, exist_ok=True)
for handler in (logging.StreamHandler(), RotatingFileHandler(log_path, maxBytes=5_000_000, backupCount=3)):
    handler.setFormatter(formatter)
    logger.addHandler(handler)
# Синхронный обработчик может выполняться в нескольких потоках. Блокировка
# запускает модель последовательно, ограничивая нагрузку на память и процессор.
lock = Lock()

def load_model():
    # Для предсказания функция потерь не нужна: compile=False не загружает её.
    path = os.getenv('MODEL_PATH', '/app/models/best_text_cleaner.keras')
    logger.info('Loading model from %s', path)
    model = tf.keras.models.load_model(path, compile=False)
    # Обработка фрагментов рассчитана на вход и выход RGB размером 128 × 128.
    if tuple(model.input_shape[1:]) != (128, 128, 3) or tuple(model.output_shape[1:]) != (128, 128, 3):
        raise RuntimeError('Expected a model with input and output shape (128, 128, 3)')
    logger.info('Model loaded')
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Загружаем модель при старте, затем её можно перечитать без перезапуска.
    app.state.model = load_model()
    yield

app = FastAPI(title='Document denoising API', lifespan=lifespan)

@app.middleware('http')
async def log_request(request: Request, call_next):
    # Измеряем время всех запросов, включая ошибки проверки, не записывая содержимое файла.
    started = time.perf_counter()
    try:
        response = await call_next(request)
        logger.info('%s %s status=%s duration_ms=%.1f', request.method, request.url.path, response.status_code, (time.perf_counter() - started) * 1000)
        return response
    except Exception:
        logger.exception('%s %s failed duration_ms=%.1f', request.method, request.url.path, (time.perf_counter() - started) * 1000)
        raise

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.post('/reload-model')
def reload_model(request: Request):
    # Общая блокировка не допускает одновременного предсказания и замены модели.
    # Сначала загружаем и проверяем новую модель: при ошибке старая остаётся в памяти.
    try:
        with lock:
            model = load_model()
            request.app.state.model = model
    except Exception:
        logger.exception('Model reload failed; previous model retained')
        raise HTTPException(500, 'Could not load the model. The previous model is still active; check server logs.')
    return {'status': 'ok', 'message': 'Model reloaded.'}

@app.post('/denoise')
def denoise(request: Request, file: UploadFile = File(...)):
    # Проверяем расширение и фактический формат: одно расширение не гарантирует,
    # что файл действительно содержит изображение поддерживаемого типа.
    suffix = Path(file.filename or '').suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, 'Supported file types: PNG and JPEG.')
    # Читаем на один байт больше лимита, чтобы обнаружить слишком большой файл,
    # не загружая его целиком в этот буфер.
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, 'The uploaded file is empty.')
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'The file exceeds the 10 MB limit.')
    try:
        # Отклоняем изображения с чрезмерным числом пикселей, учитываем ориентацию
        # из EXIF и переводим изображение в формат RGB, ожидаемый моделью.
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format != ALLOWED[suffix]:
                    raise HTTPException(415, 'The image format does not match its extension.')
                image = ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning, ValueError):
        raise HTTPException(400, 'The image is invalid or too large to decode.')
    try:
        # Усредняем предсказания перекрывающихся фрагментов и возвращаем PNG.
        with lock:
            prediction = denoise_image(image, request.app.state.model)
        result = Image.fromarray(prediction, 'RGB')
        output = io.BytesIO()
        result.save(output, format='PNG')
        return Response(output.getvalue(), media_type='image/png')
    except Exception:
        logger.exception('Model inference failed')
        raise HTTPException(500, 'The image could not be processed.')
