import numpy as np

# Как в ноутбуке, используем RGB-фрагменты 128 × 128 с перекрытием 64 пикселя.
# Обрабатываем не более 16 фрагментов за раз, чтобы ограничить расход памяти.
PATCH_SIZE = 128
STRIDE = 64
BATCH_SIZE = 16


def patch_coordinates(length):
    # Если обычный шаг не дошёл до края, добавляем фрагмент вплотную к краю.
    # Вызывающий код заранее дополняет размеры, меньшие PATCH_SIZE.
    positions = list(range(0, length - PATCH_SIZE + 1, STRIDE))
    if positions[-1] + PATCH_SIZE < length:
        positions.append(length - PATCH_SIZE)
    return positions


def denoise_image(image, model):
    # Если размер меньше фрагмента, повторяем крайние строки или столбцы.
    # После сборки обрезаем дополнение до исходного размера.
    pixels = np.asarray(image, dtype=np.uint8)
    height, width = pixels.shape[:2]
    pad_y, pad_x = max(0, PATCH_SIZE - height), max(0, PATCH_SIZE - width)
    pixels = np.pad(pixels, ((0, pad_y), (0, pad_x), (0, 0)), mode='edge')
    h, w = pixels.shape[:2]
    # Накапливаем сумму предсказаний и число фрагментов для каждого пикселя.
    # Одноканальная карта количества применяется ко всем трём каналам RGB.
    total = np.zeros((h, w, 3), dtype=np.float32)
    count = np.zeros((h, w, 1), dtype=np.uint16)
    coordinates = [(y, x) for y in patch_coordinates(h) for x in patch_coordinates(w)]
    for start in range(0, len(coordinates), BATCH_SIZE):
        group = coordinates[start:start + BATCH_SIZE]
        # Нормализуем RGB в диапазон [0, 1], как в ноутбуке. training=False
        # переводит слои, например BatchNormalization, в режим предсказания.
        batch = np.stack([pixels[y:y + PATCH_SIZE, x:x + PATCH_SIZE] for y, x in group]).astype(np.float32) / 255.0
        predictions = np.asarray(model(batch, training=False))
        if predictions.shape != batch.shape or not np.isfinite(predictions).all():
            raise ValueError('Invalid model output')
        # Усредняем перекрывающиеся области, как в ноутбуке.
        for (y, x), patch in zip(group, predictions):
            total[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += patch
            count[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += 1
    # Восстанавливаем исходный размер и переводим предсказания в диапазон байтов.
    return (np.clip(total[:height, :width] / count[:height, :width], 0, 1) * 255).astype(np.uint8)
