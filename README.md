# Локальный запуск мониторинга пожаров

Здесь подготовлена рабочая копия решения `wildfire-07546` и присланного тестового набора. Модели уже обучены. Для получения ответов повторное обучение не требуется.

Контрольный запуск 19 сентября 2026 года завершился успешно: 269 фрагментов, 447 строк ответа, 77,786 секунды на этом компьютере при 8 потоках. Все 6 встроенных тестов прошли. SHA256 результата в точности совпал с эталоном: `2ff3b2f3a4f2abd434f253850a99f214ef2b44f37d085951fae86842cd76920a`. Это локальный замер, не замер на инфраструктуре организаторов.

## Повторить расчёт

Откройте PowerShell в этой папке:

```powershell
.\run.ps1 -Overwrite
```

Скрипт обрабатывает подготовленный тест, проверяет формат ответа и требует точного совпадения с эталоном этой версии. `-Overwrite` разрешает заменить ранее полученные файлы результата. Число потоков можно задать через `-Threads 4`.

Если запуск PowerShell-скриптов ограничен системной политикой, можно вызвать Python напрямую:

```powershell
.\.venv\Scripts\python.exe .\wildfire-07546\predict.py --data .\data\test --output .\results\submission.csv --reference .\wildfire-07546\reference\submission.csv --overwrite
```

## Результаты

- `results/submission.csv` — файл предсказаний для организаторов.
- `results/submission.validation.json` — проверка формата и совпадения с эталонным файлом.
- `results/submission.bs_areas.csv` — предсказанная площадь по степеням поражения для каждого фрагмента.
- `results/prediction_preview.png` — два примера снимков до/после и предсказанных масок.

Пересоздать картинку после расчёта:

```powershell
.\.venv\Scripts\python.exe -X utf8 .\tools\make_prediction_preview.py
```

Площади разных фрагментов нельзя автоматически складывать в площадь уникальной территории. Координаты и даты теста скрыты; эти данные не предназначены для географической демонстрации на карте.

## Что находится в папках

- `wildfire-07546/` — исходная поставка с моделями, кодом, документацией и эталонным ответом.
- `data/test/` — распакованный тест: 180 AF и 89 BS фрагментов.
- `.venv/` — отдельное локальное окружение Python 3.12.
- `tools/` — вспомогательная визуализация результатов.

Исходные архивы в Downloads сохранены. Файлы весов и базовые параметры модели сохранены; для веб-сервиса добавлен адаптер загрузки и отдельный сервисный вариант BS-модели. Данные и окружение исключены из Git.

## Если переносите проект на другой компьютер

Создайте новое окружение Python 3.12 и установите зависимости:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\wildfire-07546\requirements.txt
```

Папка `.venv` не переносится между компьютерами. Данные должны находиться в `data/test/`.

Полное описание исходного решения и его ограничений находится в `wildfire-07546/README.md` и `wildfire-07546/docs/`. Совпадение с эталонным CSV подтверждает воспроизводимость файла; оценка 0,7546 в исходном комплекте записана со слов автора и отдельно здесь не измеряется.

## Запуск веб-сервиса в Docker

В проекте есть готовый сервис: модель запускается внутри контейнера, а в браузере открывается аналитическая панель загрузки снимков.

Из корня проекта выполните:

```powershell
docker compose up -d --build
Invoke-RestMethod http://localhost:8080/health
Start-Process http://localhost:8080/
```

Остановка:

```powershell
docker compose down
```

В браузере выберите ZIP одного комплекта, тип `AF` или `BS`, при необходимости дату и нажмите «Запустить модель».

Формат ZIP для AF:

```text
<chip>_VIIRS_I1-I5.tif
<chip>_AUX.tif
```

Формат ZIP для BS:

```text
<chip>_Sentinel-2_pre.tif
<chip>_Sentinel-2_post.tif
<chip>_Sentinel-1_pre.tif
<chip>_Sentinel-1_post.tif
<chip>_AUX.tif
```

GeoTIFF должен быть размером 256×256 или 512×512. Для карты и площадей нужны CRS, transform и корректное совмещение слоёв; если CRS отсутствует, сервис всё равно выдаст PNG-маску, но не будет притворяться, что знает географию. Анонимизированные тестовые чипы из задания нельзя использовать для восстановления координат.

После анализа панель показывает изображения до/после, маску модели, площадь гари по степеням 1–3, термоточки AF и GeoJSON-контуры. Результаты доступны для скачивания ZIP-архивом.

Для полного тестового набора соревнования используйте отдельный endpoint, который возвращает именно `submission.csv`. Поддерживаются `.zip`, `.tar`, `.tar.gz` и `.tgz`:

```powershell
curl.exe -X POST "http://localhost:8080/api/predict?threads=4" `
  -F "file=@C:\path\to\fire-test.zip" `
  -o submission.csv
```

Пример для TAR:

```powershell
curl.exe -f -X POST "http://localhost:8080/api/predict?threads=4" `
  -F "file=@C:\Users\uusti\Downloads\fire-test-renamed.tar" `
  -o submission.csv
```

Вместо ZIP можно передать набор GeoTIFF/метаданных с относительными путями:

```powershell
curl.exe -X POST "http://localhost:8080/api/predict?threads=4" `
  -F "files=@test\meta.csv" `
  -F "files=@test\sample_submission.csv" `
  -F "files=@test\bs\sentinel2_pre\BS_te_000001_Sentinel-2_pre.tif" `
  -o submission.csv
```

Для браузерной аналитики `/api/analyze` теперь также принимает несколько файлов через поле `files`; для одной сцены достаточно ZIP или полного набора её GeoTIFF-слоёв.

### REST API

Проверка готовности модели:

```powershell
Invoke-RestMethod http://localhost:8080/health
```

Запуск расчёта без браузера:

```powershell
curl.exe -X POST http://localhost:8080/api/analyze `
  -F "file=@C:\path\to\scene.zip" `
  -F "kind=auto" `
  -F "observed_date=2026-09-19" `
  -F "threads=4"
```

В ответе будет `job_id`. Для него доступны:

```text
GET /api/jobs/{job_id}/result.json
GET /api/jobs/{job_id}/contours.geojson
GET /api/jobs/{job_id}/hotspots.geojson
GET /api/jobs/{job_id}/results.zip
GET /api/jobs/{job_id}/map
```

Интерактивная документация REST находится по адресу `http://localhost:8080/docs`. Число потоков задаётся `MODEL_THREADS` в `docker-compose.yml`; контейнер намеренно запускает один worker, чтобы не дублировать модель в памяти.

По умолчанию включена улучшенная BS-модель из `service_models/bs_improved`, а AF идёт по исходному воспроизводимому пути. Для сравнения со старой BS-моделью задайте в `docker-compose.yml` `BS_MODEL_VARIANT: original` и пересоздайте контейнер.
