# Wildfire CosmoHack 2026 — submission package

## Запуск

Требуемая единая команда:

```bash
python inference.py --data-dir /path/to/test --output /path/to/submission.csv
```

`--data-dir` должен содержать `meta.csv`, `sample_submission.csv`, папки `af/` и `bs/` в структуре набора организаторов. Скрипт обрабатывает все строки шаблона, включая облачные чипы, и завершает работу без интерактивного ввода. Дополнительные файлы рядом с CSV: `.validation.json` и `.bs_areas.csv`.

По умолчанию используется CPU и 4 потока. Число потоков можно изменить параметром `--threads 8`. Для повторяемости зафиксированы версии зависимостей и seed в сохранённых CatBoost-моделях; inference не обучает модель и не требует GPU или сети.

## Установка без Docker

Python 3.12 (64-bit):

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python inference.py --data-dir /path/to/test --output /path/to/submission.csv
```

В Windows используйте `.venv\\Scripts\\python.exe` вместо `.venv/bin/python`.

## Docker

```bash
docker build -t wildfire-cosmohack .
docker run --rm -v /absolute/path/to/test:/data:ro -v /absolute/path/to/result:/out wildfire-cosmohack \
  python inference.py --data-dir /data --output /out/submission.csv
```

## Что внутри

- `inference.py` — единственная точка входа проверки;
- `wildfire-07546/` — воспроизводимый inference-конвейер, AF-модель и базовые конфигурации;
- `service_models/bs_improved/` — улучшенная BS pixel-модель и объектный фильтр;
- `training/train_models.py` — скрипт обучения, запуск при проверке не нужен.

AF оставлена исходной. BS-модель переобучена на 224 размеченных чипах, после чего применяется object-filter с порогом 0.4. На разработческой отложенной проверке прирост BS-вклада составил около 0.0087; независимая оценка тестового лидерборда для этой финальной refit-модели не выполнялась.

Ожидаемый формат CSV: ровно `chip_id,class_id,rle`, порядок и ключи совпадают с `sample_submission.csv`. На тестовом наборе из проекта это 447 строк: 180 AF и 89×3 BS.
