# Поиск таблиц на архивных сканах YAT-19

Программа находит таблицы и выдаёт координаты четырёх углов каждой таблицы в пикселях исходного скана. Рабочая модель — **YOLO26n-pose `yat19_416_curated`**, чекпойнт **`epoch4.pt`**, размер входа **416**, порог уверенности **0,175**, геометрия **`lines`**. Модель находит ограничивающую рамку, а постобработка уточняет её наклон по линиям внутри области. При слабых или противоречивых признаках сохраняется прямоугольная рамка.

## Структура репозитория

```text
ai_table_detection/
├── annotations/                 # Исходные XML, разбиение и заметки по разметке
│   └── curated/                 # Дополнительные XML, итоговое разбиение, списки тестовых сканов
├── configs/
│   ├── experiment_cpu.yaml      # Первое обучение на 168 сканах
│   └── train_curated.yaml       # Дообучение на 316 сканах
├── scripts/
│   ├── prepare_data.py          # Индексирует ZIP и добавляет метаданные
│   ├── convert_annotations.py  # Готовит данные YOLO и эталонные контуры
│   ├── train.py                 # Запускает обучение по конфигурации
│   ├── predict.py               # Находит таблицы и возвращает координаты углов
│   ├── evaluate.py              # Считает метрики и сохраняет примеры
│   └── common.py                # Чтение данных и проверка контуров
├── examples/                    # Четыре JPG с наложенной разметкой и предсказаниями
├── results/                     # Метрики, выбор чекпойнта и сводки по данным
├── requirements.txt             # Версии зависимостей Python
├── .gitignore
└── README.md
```

Для запуска используются локальные каталоги, исключённые из Git.

| Путь | Содержимое |
| --- | --- |
| `data/raw/` | Архив `images 0.zip` и `metadata.csv` |
| `data/manifest.csv` | Индекс сканов, который создаёт `prepare_data.py` |
| `data/prepared/`, `data/prepared_curated/` | Данные YOLO и эталонные контуры для двух этапов работы |
| `data/final/` | Предсказания по архиву и список страниц с таблицами |
| `data/smoke/`, `data/evaluation/` | Выходные файлы быстрого запуска и оценки |
| `runs/` | Результаты обучения и чекпойнты |
| `.venv/` | Виртуальное окружение Python |

Отчёт в формате DOCX сдаётся отдельным файлом.

## Данные и разметка

Использованы 5 000 сканов из [YAT-19](https://huggingface.co/datasets/konstantinkozhin/YAT-19). Скачайте [images 0.zip](https://huggingface.co/datasets/konstantinkozhin/YAT-19/blob/main/images%201440/images%200.zip) и [metadata.csv](https://huggingface.co/datasets/konstantinkozhin/YAT-19/blob/main/metadata.csv) в `data/raw/`. Скрипты читают ZIP напрямую.

Разметка в XML содержит по четыре угла на каждую таблицу. Все страницы одного архивного дела относятся к одной выборке. Итоговое дообучение использует 316 визуально размеченных сканов целиком. Отдельно проверены 24 ранее не размеченные страницы из 24 архивных дел, которые не использовались для подбора параметров.

| Выборка | Сканы | Сканы с таблицами | Таблицы |
| --- | ---: | ---: | ---: |
| Обучение | 316 | 164 | 210 |
| Валидация | 36 | 21 | 33 |
| Основной тест | 90 | 29 | 37 |
| Дополнительная проверка | 24 | 10 | 11 |

[Разбиение](annotations/curated/splits.csv) · [Сводка по разметке](results/dataset_summary.json)

## Запуск

Команды выполняются из корня проекта в PowerShell. Нужен Python 3.12. Сохраните файл по пути `runs/pose/runs/yat19_416_curated/weights/epoch4.pt`. [Скачать веса модели epoch4.pt](https://github.com/WirrWarr-rgb/ai_table_detection/releases/download/v1.0.0/epoch4.pt)

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python scripts/prepare_data.py --metadata data/raw/metadata.csv

$weights = "runs/pose/runs/yat19_416_curated/weights/epoch4.pt"
& $python scripts/predict.py --weights $weights --imgsz 416 --confidence 0.175 --geometry lines --limit 5 --output data/smoke/predictions.jsonl --summary data/smoke/pages_with_tables.csv
```

Контрольная сумма SHA-256 чекпойнта сохранена в [selection.json](results/selection.json). Чтобы самостоятельно получить веса, используйте раздел [«Воспроизведение обучения и оценки»](#воспроизведение-обучения-и-оценки). Для полного прогона используйте команду ниже. При необходимости передайте свой путь к весам через `--weights`.

```powershell
& $python scripts/predict.py --weights $weights --imgsz 416 --confidence 0.175 --geometry lines --output data/final/predictions.jsonl --summary data/final/pages_with_tables.csv
```

В `predictions.jsonl` находится одна запись на скан. Она содержит идентификатор, статус чтения и список таблиц с уверенностью и углами в порядке обхода от верхнего левого угла по часовой стрелке. В `pages_with_tables.csv` перечислены страницы с детекциями и число контуров на каждой.

## Воспроизведение обучения и оценки

Первый этап — 12 эпох на CPU с исходными весами YOLO26n-pose и 168 размеченными обучающими сканами. Второй этап — 5 эпох на CPU с весами первого этапа и расширенной обучающей выборкой из 316 сканов. В чистом запуске пути к весам совпадают с приведёнными ниже. Если Ultralytics создал каталог с другим именем, укажите фактический путь к `best.pt` в поле `model` файла `configs/train_curated.yaml`, а путь к итоговому `epoch4.pt` — в переменной `$weights`.

```powershell
& $python scripts/convert_annotations.py annotations/train.xml annotations/val.xml annotations/test.xml --output data/prepared
& $python scripts/train.py --config configs/experiment_cpu.yaml --data data/prepared/dataset.yaml

& $python scripts/convert_annotations.py annotations/train.xml annotations/val.xml annotations/test.xml annotations/curated/train_extra.xml annotations/curated/test_extra.xml --splits annotations/curated/splits.csv --output data/prepared_curated
& $python scripts/train.py --config configs/train_curated.yaml --data data/prepared_curated/dataset.yaml
```

Для повторной конвертации выберите пустой каталог и подставьте его в следующих командах. Для оценки с уже готовым чекпойнтом достаточно второй команды конвертации и следующего прогона.

```powershell
$truth = "data/prepared_curated/ground_truth.jsonl"
foreach ($cohort in "test90", "fresh24") {
    $pages = "annotations/curated/${cohort}_pages.txt"
    & $python scripts/predict.py --weights $weights --pages $pages --output "data/evaluation/${cohort}.jsonl" --summary "data/evaluation/${cohort}_pages.csv"
    & $python scripts/evaluate.py "data/evaluation/${cohort}.jsonl" --truth $truth --pages $pages --confidence 0.175 --output "data/evaluation/${cohort}_metrics.csv" --examples "data/evaluation/${cohort}_examples"
}
```

## Результаты

| Выборка | F1 страниц | F1 таблиц при IoU ≥ 0,50 | F1 таблиц при IoU ≥ 0,75 |
| --- | ---: | ---: | ---: |
| Валидация, 36 сканов | 0,976 | 0,921 | 0,825 |
| Основной тест, 90 сканов | 0,842 | 0,811 | 0,703 |
| Дополнительная проверка, 24 скана | 0,889 | 0,900 | 0,700 |

На основном тесте при IoU ≥ 0,50 сопоставлено 30 из 37 таблиц. На дополнительной проверке — 9 из 11. IoU измеряет отношение площади пересечения двух контуров к площади их объединения.

**Архивный прогон:** обработано 5 000 сканов, ошибок чтения — 0. На 1 849 страницах модель выдала 2 640 контуров. Это объём предсказаний. Качество измерено по размеченным сканам из таблицы.

[Подробные метрики](results/metrics.csv) · [Выбор чекпойнта и порога по валидации](results/selection.json) · [Сводка архивного прогона](results/archive_summary.json)

## Примеры

Голубой контур — эталонная разметка, зелёный — предсказание.

- [Удачная детекция с уточнением наклона, IoU 0,830](examples/match_00015_4_269_0_-_6_5503042.jpg)
- [Неточное положение контура, IoU 0,376](examples/localization_00019_4_12_0_2.5_558_5505714.jpg)
- [Пропущенная таблица](examples/miss_00003_4_12_0_2.2_157_5508841.jpg)
- [Ложное срабатывание на странице без таблиц](examples/false_positive_00011_4_12_0_2.5_645_5506189.jpg)

## Вклад команды

- **WirrWarr-rgb** — подготовка данных, разбиение по архивным делам, разметка и конвертация в YOLO Pose.
- **SerafimaLoisen** — конфигурации обучения, инференс, расчёт метрик и сводки результатов.
