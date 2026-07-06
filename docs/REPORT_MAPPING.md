# Соответствие репозитория тексту практической части

| Раздел практической части | Файл/папка репозитория |
|---|---|
| Архитектура проекта | `docs/ARCHITECTURE.md`, `src/freestyleclf/` |
| Подготовка данных | `src/freestyleclf/data/` |
| Извлечение кадров | `src/freestyleclf/data/frames.py` |
| Разметка | `docs/DATASET.md`, `prompts/annotation_guidelines.md` |
| Обучение ViT | `src/freestyleclf/ml/train_image.py` |
| VideoMAE | `src/freestyleclf/ml/train_video.py`, `configs/videomae.yaml` |
| Метрики | `src/freestyleclf/ml/metrics.py` |
| API | `src/freestyleclf/api/` |
| UI | `src/freestyleclf/ui/` |
| Тесты | `tests/` |
| Docker | `docker/`, `docker-compose.yml` |
