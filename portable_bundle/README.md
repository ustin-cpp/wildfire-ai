# Wildfire AI — web-сервис

Сервис принимает спутниковые данные, запускает модели и возвращает маски, площади, GeoJSON и `submission.csv`.

## Запуск

```powershell
docker compose up -d --build
Invoke-RestMethod http://localhost:8080/health
Start-Process http://localhost:8080/
```

Остановить:

```powershell
docker compose down
```

Документация API: `http://localhost:8080/docs`.

## Анализ сцены: `/api/analyze`

Используется для одной сцены или небольшого набора (до 50 комплектов). Возвращает PNG-маски, изображения до/после, площади, GeoJSON-контуры, термоточки и ZIP результатов.

```powershell
curl.exe -X POST http://localhost:8080/api/analyze `
  -F "file=@C:\path\to\scene.zip" `
  -F "kind=auto" `
  -F "threads=4"
```

Вместо `file` можно передать несколько файлов через поле `files`. Поддерживаются `.zip`, `.tar`, `.tar.gz`, `.tgz`, `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`, `.csv` и `.json`.

Ответ содержит `job_id`. Результаты:

```text
GET /api/jobs/{job_id}/result.json
GET /api/jobs/{job_id}/results.zip
GET /api/jobs/{job_id}/contours.geojson
GET /api/jobs/{job_id}/hotspots.geojson
GET /api/jobs/{job_id}/map
GET /api/jobs/{job_id}/files/{filename}.png
```

## Полный тест: `/api/predict`

Используется для полного набора соревнования. Все чипы из `sample_submission.csv` обрабатываются, а ответ возвращается сразу как `submission.csv`.

```powershell
curl.exe -f -X POST "http://localhost:8080/api/predict?threads=4" `
  -F "file=@C:\Users\uusti\Downloads\fire-test-renamed.tar" `
  -o submission.csv
```

Поддерживаются `.zip`, `.tar`, `.tar.gz` и `.tgz`. Архив должен содержать:

```text
meta.csv
sample_submission.csv
af/
bs/
```

В браузере для полного теста выбирайте архив и нажимайте **«Получить submission.csv»**. Кнопка **«Запустить анализ сцены»** предназначена для небольших наборов до 50 сцен.

## Слои данных

AF:

```text
<chip>_VIIRS_I1-I5.tif
<chip>_AUX.tif
```

BS:

```text
<chip>_Sentinel-2_pre.tif
<chip>_Sentinel-2_post.tif
<chip>_Sentinel-1_pre.tif
<chip>_Sentinel-1_post.tif
<chip>_AUX.tif
```

Размеры: 256×256 для AF и 512×512 для BS. Для географических контуров нужны CRS и геопривязка GeoTIFF.

## Модели и переменные

AF использует исходную CatBoost-модель. BS использует улучшенную pixel-модель и object-filter из `service_models/bs_improved`.

| Переменная | Назначение | Значение по умолчанию |
|---|---|---|
| `BS_MODEL_VARIANT` | `improved` или `original` | `improved` |
| `MODEL_THREADS` | Потоки CPU | `4` |
| `MAX_UPLOAD_BYTES` | Лимит загрузки | 2 ГБ |
| `JOBS_DIR` | Каталог заданий | `/tmp/wildfire-jobs` |

## Запуск без Docker

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements-api.txt
.\.venv\Scripts\python.exe -m uvicorn service:app --host 127.0.0.1 --port 8080
```

Архивы проверяются на небезопасные пути и симлинки. Результаты хранятся во временном каталоге; обработка большого TAR может занимать несколько минут.
