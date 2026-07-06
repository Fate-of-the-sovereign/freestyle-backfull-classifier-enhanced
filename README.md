# Freestyle Back Full-Full-Full Classifier

Учебно-практический репозиторий к итоговой аттестационной работе по теме:

> **Классификация нахождения спортсмена Дребенков Игорь в дисциплине фристайл при выполнении элемента Back Full-Full-Full нейросетевой библиотекой Hugging Face Transformers (Vision Models)**

Проект повторяет формат полноценного ML-репозитория: подготовка видео, извлечение кадров, разметка фаз элемента, обучение модели Hugging Face Transformers, оценка качества, инференс по новому видео, REST API, простой Streamlit-интерфейс, тесты, Docker и CI.

> В репозитории нет персональных видео спортсмена. Для проверки воспроизводимости предусмотрен `smoke`-контур с синтетическими кадрами. Его метрики служат только для проверки работоспособности pipeline и не должны использоваться как научный результат.

## Реализовано

- структура проекта в формате `src/`;
- CLI-команды для подготовки и проверки датасета;
- извлечение кадров из видео с заданным FPS;
- CSV-разметка фаз элемента Back Full-Full-Full;
- стратифицированное разделение `train/val/test`;
- обучение image-classification модели на базе Hugging Face Transformers;
- шаблон video-classification обучения для VideoMAE;
- инференс по изображению и видео;
- сохранение артефактов эксперимента в `runs/<timestamp>/`;
- FastAPI REST API;
- Streamlit UI;
- smoke-данные для демонстрационного запуска;
- тесты, Ruff, mypy, GitHub Actions и Docker Compose.

## Классы проекта

В работе классифицируются не личности, а **фазы нахождения спортсмена внутри элемента**:

| ID | Класс | Смысл |
|---:|---|---|
| 0 | `approach` | подготовка и вход в прыжок |
| 1 | `takeoff` | отталкивание |
| 2 | `full_1` | первая фаза полного вращения |
| 3 | `full_2` | вторая фаза полного вращения |
| 4 | `full_3` | третья фаза полного вращения |
| 5 | `landing` | раскрытие и приземление |
| 6 | `other` | кадры вне целевого элемента |

Термин `Back Full-Full-Full` соответствует коду `bFFF` в таблице FIS Aerials Degree of Difficulty.

## Быстрый smoke-запуск

Требуется Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
make smoke-pipeline
```

Smoke pipeline создаёт синтетические кадры, проверяет датасет, строит split и формирует отчёты:

```text
data/smoke/labels.csv
artifacts/smoke/dataset_report.json
artifacts/smoke/splits.csv
artifacts/smoke/validation_report.json
```


## Расширенная версия практической части

В этой версии репозиторий дополнен материалами, которые удобно использовать на проверке и защите:

- `PRACTICAL_PART.md` — готовое описание практической части проекта;
- `MODEL_CARD.md` — карточка модели с назначением, входами, выходами и ограничениями;
- `DATA_CARD.md` — карточка датасета и правил разметки;
- `docs/USER_GUIDE.md` — пошаговая инструкция по запуску;
- `docs/PRACTICAL_PART_FOR_REPORT.md` — текст, который можно перенести в итоговую работу;
- `docs/DEFENSE_NOTES.md` — тезисы для защиты;
- `examples/` — примеры кадров, CSV-разметки, инференса и матрицы ошибок;
- `scripts/run_full_pipeline.sh` — запуск полного smoke-pipeline одной командой;
- `scripts/export_report_artifacts.py` — экспорт демонстрационных отчетов в `artifacts/smoke_report/`.

Полная проверка без реальных персональных видео:

```bash
bash scripts/run_full_pipeline.sh
```

После выполнения будут созданы файлы:

```text
artifacts/smoke/validation_report.json
artifacts/smoke/dataset_report.json
artifacts/smoke/splits.csv
artifacts/smoke_report/metrics.json
artifacts/smoke_report/predictions_sample.csv
artifacts/smoke_report/confusion_matrix.csv
artifacts/smoke_report/confusion_matrix.png
```

## Подготовка реального видео

Ожидается, что исходные видео будут помещены в каталог `data/raw/`:

```text
data/raw/
├── drebenkov_back_full_full_full_01.mp4
├── drebenkov_back_full_full_full_02.mp4
└── ...
```

Извлечение кадров:

```bash
freestyleclf extract-frames \
  --input data/raw/drebenkov_back_full_full_full_01.mp4 \
  --output data/frames/video_01 \
  --fps 10
```

После ручной разметки формируется CSV:

```csv
path,label,video_id,frame_index,athlete,element
frames/video_01/frame_000001.jpg,approach,video_01,1,Drebenkov Igor,bFFF
frames/video_01/frame_000042.jpg,takeoff,video_01,42,Drebenkov Igor,bFFF
```

Проверка данных:

```bash
freestyleclf validate-data data/dataset --labels data/dataset/labels.csv
freestyleclf analyze-data data/dataset --labels data/dataset/labels.csv --output artifacts/dataset_report.json
freestyleclf split-data data/dataset/labels.csv --output artifacts/splits.csv
```

## Обучение image-classification модели

```bash
pip install -e ".[ml]"
freestyleclf train-image --config configs/default.yaml
```

Каждый запуск сохраняется в отдельный каталог:

```text
runs/<UTC timestamp>/
├── config_resolved.json
├── label2id.json
├── id2label.json
├── train_metrics.json
├── eval_metrics.json
├── model/
└── predictions_val.csv
```

## Вариант VideoMAE

Для анализа коротких фрагментов видео предусмотрен отдельный контур:

```bash
freestyleclf train-video --config configs/videomae.yaml
```

Image-контур классифицирует отдельные кадры, VideoMAE-контур классифицирует короткие клипы и лучше учитывает временную динамику вращения.

## Инференс

Классификация одного изображения:

```bash
freestyleclf infer-image \
  --model runs/<run>/model \
  --image data/frames/video_01/frame_000120.jpg
```

Классификация видео:

```bash
freestyleclf infer-video \
  --model runs/<run>/model \
  --video data/raw/drebenkov_back_full_full_full_01.mp4 \
  --output artifacts/video_predictions.csv
```

## API и UI

Демонстрационный backend:

```bash
freestyleclf serve-api --backend demo
freestyleclf serve-ui
```

Маршруты API:

| Метод | Маршрут | Назначение |
|---|---|---|
| `GET` | `/health/live` | проверка процесса |
| `GET` | `/health/ready` | готовность backend |
| `GET` | `/api/v1/classes` | список классов |
| `POST` | `/api/v1/classify` | классификация изображения |

## Контроль качества

```bash
make quality
```

Команда запускает форматирование, статический анализ и тесты:

```bash
ruff format --check .
ruff check .
mypy src tests
pytest
```

## Структура

```text
freestyle-backfull-classifier/
├── .github/workflows/      CI
├── assets/                 демонстрационные изображения
├── configs/                YAML-конфигурации
├── data/                   локальные данные, не коммитятся
├── docker/                 Dockerfile
├── docs/                   архитектура, эксперименты, QA, руководство, защита
├── notebooks/              исследовательские ноутбуки
├── prompts/                инструкция по разметке
├── scripts/                служебные скрипты и полный pipeline
├── src/freestyleclf/       основной Python-пакет
├── tests/                  тесты
├── examples/               демонстрационные кадры и отчеты
├── PRACTICAL_PART.md       текст практической части
├── MODEL_CARD.md           карточка модели
├── DATA_CARD.md            карточка датасета
├── Makefile
├── pyproject.toml
└── docker-compose.yml
```

## Источники

- FIS. *Aerial Jump Code and Degree of Difficulty Chart*, 2023.
- Hugging Face. *Image classification task*.
- Hugging Face. *Video classification task*.
- GitHub-проект-пример: `useroqqq/StreetCamSegmentation`.
