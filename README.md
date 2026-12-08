# Document denoising — lab 4, part 2

The service runs a saved Keras autoencoder on document images. The frontend and FastAPI backend run in separate Docker Compose containers. Nginx forwards `/api/` to the backend using the `API_URL` environment variable.

## Run

Put the model at `models/best_text_cleaner.keras` (the supplied model is included), then run:

```sh
docker compose build
docker compose up
```

Open <http://localhost:8080>, select a PNG or JPEG image up to 10 MB, and click **Denoise**. The first startup may take a little time while TensorFlow loads the model. Stop with Ctrl+C or `docker compose down`.

The API is also available on port 8000: `GET /health`, `POST /denoise` (multipart field `file`, PNG response), and `/docs`. Logs are written to the console and the `api-logs` Docker volume (`/app/logs/service.log` in the container).

## Image processing

The supplied model has RGB input and output of 128×128, and a sigmoid output. As in the supplied notebook, the service converts the image to RGB, extracts 128×128 patches with stride 64, scales values to [0, 1], runs batches of 16, and averages overlapping predictions. The output retains the original dimensions. Images smaller than a patch are padded at the bottom and right by repeating their edge pixels, and cropped after inference. The service limits decoded images to 4 million pixels (8 million is rejected by Pillow's decompression-bomb error), to bound memory use; PNG and JPEG files are limited to 10 MB.

## Reload the model without restarting containers

The model is mounted from the `models` directory, so you can replace it while the containers are running:

1. Copy the complete replacement `.keras` model into `models` with a temporary name such as `new_model.keras`.
2. Once copying has finished, rename it to `best_text_cleaner.keras`, replacing the existing file. For example, from the project directory:

   ```sh
   mv models/new_model.keras models/best_text_cleaner.keras
   ```

3. On the web page, click **Reload model** and wait for **Model reloaded**. You can then process images using the new model.

Copying to a temporary file before renaming prevents the service from reading an incomplete file. Alternatively, call `POST /reload-model` on the API. Reloading and inference wait for one another.

The replacement must be a complete Keras model with RGB input and output of 128×128 and must use the same preprocessing. If loading fails, the previous model remains active; details are recorded in the API log. The API has no authentication and is intended for a trusted environment.

## Запуск из архива без сборки

Архив содержит папку проекта с файлом модели и `docker-images.tar` с готовыми образами `lab4-part2-api:latest` и `lab4-part2-frontend:latest`. На другом компьютере нужны установленный и запущенный Docker и Docker Compose.

1. Распакуйте ZIP и перейдите в распакованную папку `lab4-part2`.
2. Загрузите образы в Docker:

   ```sh
   docker load -i docker-images.tar
   ```

3. Запустите контейнеры, используя загруженные образы, без сборки и скачивания образов:

   ```sh
   docker compose -p lab4-part2 up -d --no-build --pull never
   ```

4. Откройте <http://localhost:8080>. При первом запуске дождитесь загрузки модели. Посмотреть состояние и логи можно командами:

   ```sh
   docker compose -p lab4-part2 ps
   docker compose -p lab4-part2 logs -f api
   ```

   Для выхода из просмотра логов нажмите Ctrl+C. Для остановки контейнеров выполните `docker compose -p lab4-part2 down`.

Флаг `-p lab4-part2` сохраняет имена образов, даже если проект распакован в папку с другим именем. Папка `models` должна оставаться рядом с `docker-compose.yml`: файл модели подключается к контейнеру отдельно и не содержится в образе. Архив образов предназначен для Linux-контейнеров `linux/amd64`; на другой архитектуре может потребоваться эмуляция, а работа TensorFlow зависит также от поддерживаемых процессором инструкций. Если поменять исходный код после загрузки архива, для применения изменений потребуется пересборка соответствующего образа.
# qwqwqw
