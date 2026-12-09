# Запуск эксперимента у друга

Первая задача — обучить на GPU BS-модель увеличенной сложности с дополнительными признаками окружающей области снимка: 119 признаков, 1000 деревьев, глубина 8 и learning rate 0,04. Первые CPU-эксперименты с дополнительными сложными примерами фона не дали выигрыша, поэтому сейчас приоритет у контекстных признаков. Результат этого GPU-эксперимента ещё не проверен; повышение качества и скор 0,9 заранее не обещаны.

После приоритетного запуска обучи исходную модель с 95 признаками как контроль. Она нужна для сравнения на одинаковых снимках. GPU-обучение не обязано совпадать с CPU-обучением при том же seed. [Описание GPU-обучения в документации CatBoost](https://catboost.ai/docs/en/features/training-on-gpu).

Для этих команд нужны NVIDIA-видеокарта, доступная CUDA и подходящий драйвер. В Windows запусти `nvidia-smi`: сохрани модель видеокарты и объём памяти для отчёта. PyTorch не нужен.

В ZIP находятся только код и инструкции. Архив `fire-train-renamed.tar` передаётся отдельно; готовых моделей, снимков, кэшей и Python-окружения здесь нет. Подробности проверки оборудования и исходного резервного решения — в [docs/HARDWARE.md](docs/HARDWARE.md).

## 1. Папка и Python

Открой PowerShell в корне полученной папки. Рядом должны находиться `wildfire-07546/` и `experiments/bs_improvement/`, внутри второй — `features_context/wildfire/bs_features.py`. Все команды выполняются из этого корня, по очереди.

Нужен Python 3.12. Создай отдельное окружение и установи зависимости проекта:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r wildfire-07546/requirements.txt
```

На Linux вместо первой команды используй `python3.12 -m venv .venv`, а во всех остальных замени `.\.venv\Scripts\python.exe` на `.venv/bin/python`.

## 2. Обучающие данные

Положи исходный `fire-train-renamed.tar` в корень и распакуй его в `data/`. В архиве уже есть папка `train/`:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
tar -xf fire-train-renamed.tar -C data
```

На Linux папку создаёт `mkdir -p data`; команда `tar` та же. После распаковки должен существовать файл `data/train/bs/meta.csv`. Архив с тестовыми данными не нужен.

Разбиение фиксировано: обучение — 124 снимка 2019–2022 годов; калибровка — 18 снимков 2023 года; отложенная проверка — 82 снимка 2024 года. Здесь запускаем только калибровку 2023 года. Часть 2024 года команда проверит отдельно после выбора кандидата.

## 3. Сначала контекстная модель на GPU

Подготовь отдельный кэш из 119 признаков. Параметр `--source` обязателен для этой модели:

```powershell
.\.venv\Scripts\python.exe experiments/bs_improvement/prepare_cache.py --data data/train/bs --source experiments/bs_improvement/features_context --cache experiments/bs_improvement/cache_context_gpu --manifest experiments/bs_improvement/splits_gpu.json
```

Запусти обучение:

```powershell
.\.venv\Scripts\python.exe experiments/bs_improvement/train_models.py --cache experiments/bs_improvement/cache_context_gpu --manifest experiments/bs_improvement/splits_gpu.json --output runs/gpu_context1000 --variant baseline --threads 8 --task-type GPU --devices 0 --iterations 1000 --depth 8 --learning-rate 0.04
```

Здесь `--variant baseline` задаёт способ выбора обучающих пикселей. Модель получает новые контекстные признаки из `cache_context_gpu`; это не запуск исходной модели с 95 признаками.

Сразу после обучения запусти калибровку с тем же источником признаков:

```powershell
.\.venv\Scripts\python.exe experiments/bs_improvement/evaluate_model.py --data data/train/bs --source experiments/bs_improvement/features_context --manifest experiments/bs_improvement/splits_gpu.json --split calibration --model runs/gpu_context1000/model.cbm --kind multiclass --predictions runs/gpu_context1000/calibration_predictions --output runs/gpu_context1000/calibration --calibrate --threads 8
```

В `runs/gpu_context1000/calibration/` появятся `metrics.json`, `decisions.json` и `all_grid.json`. Это оценка на 2023 годе и выбранные по нему настройки. Готовый результат этого шага можно сразу вернуть команде, пока выполняется следующий.

## 4. Исходная GPU-модель для сравнения

Для контрольного запуска используй отдельный кэш с исходными 95 признаками. Разбиение `splits_gpu.json` остаётся тем же:

```powershell
.\.venv\Scripts\python.exe experiments/bs_improvement/prepare_cache.py --data data/train/bs --cache experiments/bs_improvement/cache_gpu --manifest experiments/bs_improvement/splits_gpu.json
.\.venv\Scripts\python.exe experiments/bs_improvement/train_models.py --cache experiments/bs_improvement/cache_gpu --manifest experiments/bs_improvement/splits_gpu.json --output runs/gpu_baseline --variant baseline --threads 8 --task-type GPU --devices 0 --iterations 250 --depth 6 --learning-rate 0.08
.\.venv\Scripts\python.exe experiments/bs_improvement/evaluate_model.py --data data/train/bs --manifest experiments/bs_improvement/splits_gpu.json --split calibration --model runs/gpu_baseline/model.cbm --kind multiclass --predictions runs/gpu_baseline/calibration_predictions --output runs/gpu_baseline/calibration --calibrate --threads 8
```

В этих командах параметр `--source` опущен намеренно: по умолчанию берётся исходный `wildfire-07546/src`. Кэши и модели с 95 и 119 признаками нельзя смешивать. Контроль остаётся отдельным результатом; исходная поставка `wildfire-07546/` не меняется.

Если исходная GPU-база уже обучена по прежней инструкции, её можно сохранить и вернуть вместе с отчётами; повторное обучение не требуется. Опыты со сложными примерами фона сейчас имеют более низкий приоритет и не входят в основной запуск.

## 5. Ошибки и повторный запуск

Каждое обучение требует отдельную новую или пустую папку результата. Готовые модели не перезаписываются. После ошибки обучения пришли текст ошибки и название шага; не запускай калибровку незавершённой модели.

Если GPU недоступен, команда может работать на CPU с `--task-type CPU` без `--devices 0`, но 1000 деревьев глубины 8 могут занять существенно больше времени. Для CPU используй новую папку результата и соответственно замени путь модели в команде калибровки.

Используй только `--split calibration`. Запускать `holdout` и выбирать настройки по 2024 году не нужно.

## 6. Что вернуть

Пришли из каждой завершённой папки результата `model.cbm`, `features.json`, `training.json` и папку `calibration/` с тремя JSON-отчётами. В первую очередь ждём `runs/gpu_context1000/`, затем контрольный `runs/gpu_baseline/`. Также приложи `experiments/bs_improvement/splits_gpu.json` и напиши модель GPU и объём памяти.

Целиком кэш признаков, исходные снимки и папки `calibration_predictions/` передавать не нужно. Если часть файлов ещё считается, можно сначала вернуть результаты завершённой модели.
