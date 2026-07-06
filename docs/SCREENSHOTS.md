# Screenshots and Demonstration Materials

В репозиторий добавлены демонстрационные файлы в каталоге `examples/`. Они нужны для проверки структуры практической части и для вставки в отчет.

## Доступные материалы

| Файл | Назначение |
|---|---|
| `examples/sample_frame_approach.jpg` | пример кадра класса `approach` |
| `examples/sample_frame_full_2.jpg` | пример кадра класса `full_2` |
| `examples/labels_sample.csv` | пример CSV-разметки |
| `examples/inference_result_sample.json` | пример результата инференса |
| `examples/confusion_matrix_sample.png` | демонстрационная матрица ошибок |

## Как получить актуальные артефакты

```bash
bash scripts/run_full_pipeline.sh
```

После выполнения команды отчеты появятся в каталоге `artifacts/smoke_report/`.
