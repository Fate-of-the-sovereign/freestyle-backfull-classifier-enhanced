# User Guide

## 1. Установка

```bash
git clone <repo-url>
cd freestyle-backfull-classifier
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Для обучения модели дополнительно:

```bash
pip install -e ".[ml]"
```

Для API и UI:

```bash
pip install -e ".[web]"
```

## 2. Быстрая проверка проекта

```bash
bash scripts/run_full_pipeline.sh
```

Команда создает синтетический датасет, проверяет разметку, строит split и экспортирует демонстрационные отчеты.

## 3. Подготовка реального видео

Положите исходные видео в `data/raw/`:

```text
data/raw/drebenkov_back_full_full_full_01.mp4
```

Извлеките кадры:

```bash
freestyleclf extract-frames \
  --input data/raw/drebenkov_back_full_full_full_01.mp4 \
  --output data/frames/video_01 \
  --fps 10
```

## 4. Разметка

Создайте `labels.csv` по примеру:

```csv
path,label,video_id,frame_index,athlete,element
frames/video_01/frame_000001.jpg,approach,video_01,1,Drebenkov Igor,bFFF
```

Проверка:

```bash
freestyleclf validate-data data/dataset --labels data/dataset/labels.csv
```

## 5. Обучение

```bash
freestyleclf train-image --config configs/default.yaml
```

Результат сохраняется в `runs/<timestamp>/`.

## 6. Инференс

```bash
freestyleclf infer-image --model runs/<run>/model --image path/to/frame.jpg
```

Демо-режим:

```bash
freestyleclf infer-image --backend demo --image examples/sample_frame_approach.jpg
```

## 7. API

```bash
freestyleclf serve-api --backend demo
```

Проверка:

```bash
curl http://127.0.0.1:8000/health/live
```

## 8. UI

```bash
freestyleclf serve-ui --backend demo
```

Откройте локальный адрес Streamlit в браузере.
