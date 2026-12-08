# Создаём отдельное окружение Python для API внутри образа.
FROM python:3.13-slim
# Отключаем файлы .pyc и буферизацию логов, сокращаем вывод TensorFlow.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /app
# Сначала копируем список зависимостей: это позволяет Docker использовать кэш
# установки библиотек, если меняется только исходный код приложения.
COPY requirements.txt .
# Показываем прогресс pip и не сохраняем кэш скачанных пакетов в образе.
RUN FORCE_COLOR=1 pip install --progress-bar on --no-cache-dir -r requirements.txt
# Модель подключается отдельно при запуске и в этот образ не копируется.
COPY main.py patches.py ./
# Слушаем все интерфейсы контейнера, чтобы Docker мог передавать запросы API.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
