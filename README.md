# ЛР2. Базовый RAG на SciFact

[Отчёт](report.md) · [Подробное объяснение и защита](explain.md) · [Прогноз до опытов](forecast.md) · [Манифест SciFact](data/manifest.json)

Стенд сравнивает Qwen3-4B без контекста, с найденными аннотациями и с эталонным обоснованием. Из выдачи можно отдельно проверить попадание нужного документа, передачу полных предложений и согласие ссылки с разметкой.

## Воспроизведение

1. Если папка получена без обычного Git checkout, восстановите историю командой `git clone lr2.bundle lr2-repro`. Для точного повторения переключитесь на коммит из `runs/<run_id>/metadata.json`.
2. Используйте Python 3.12 x64 для Windows. Установите зафиксированные зависимости командой `python -m pip install -r requirements.txt`.
3. Поднимите `llama-server` сборки b12977 с GGUF из [паспорта ЛР1](../lb1/passport.md). Если соседней папки ЛР1 нет, используйте [релиз сервера](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) и [зафиксированные веса](https://huggingface.co/olivergallego/Qwen3-4B-Q4_K_M-GGUF/tree/db07c3e565ffd51c3031f276092bca40029c13b1). Из папки ЛР2 команда для стенда ЛР1 выглядит так.

```powershell
..\lb1\.local\llama-server.exe -m ..\lb1\.local\models\qwen3-4b-q4_k_m.gguf -ngl 99 -c 4096 -np 1 -t 6 -tb 6 --jinja --alias qwen-local --host 127.0.0.1 --port 8082 --no-context-shift -lv 3
```

В другом терминале подготовьте корпус и индекс. Скрипт проверит SHA-256 релиза SciFact и зафиксирует разбиение. Индекс кодируется на CPU, подготовку можно пропустить при наличии `index/` из архива. Кодировщик скачивается по закреплённой ревизии в `.local/huggingface`. С распакованным локальным снимком используйте `--encoder-dir <путь>` для индекса и обеих серий.

```powershell
python -B prepare_data.py
python -B index.py
python -B checks.py
python -B run.py --series exp1
python -B run.py --series exp2
```

Перед итоговым запуском `git status --porcelain` должен быть пустым. Для продолжения прерванной серии передайте её прежние параметры и `--resume runs/<run_id>`. Уже записанные исходы сохраняются, включая ошибки. Прогревочные ответы лежат отдельно.

## Пересчёт и артефакты

Архив `lr2-artifacts.zip` содержит матрицу, паспорт индекса, два каталога запусков и переносимый журнал MLflow. Распакуйте его в корень текущей ветки `main`, чтобы открыть ссылки из отчёта. Для пересчёта таблиц достаточно результатов и конфигураций запусков, исходный SciFact нужен для пересборки контекста. Оба опыта выполнены из коммита `9edc208363b862c429b2942a0ed5de021591e428`. Для его повторного запуска используйте отдельный checkout с подготовленными данными и индексом.

```powershell
$exp1 = 'runs/dd6640a62dcc4d369571796d2e6a239b'
$exp2 = 'runs/9d93874d487444489891f96bff161f8b'
python -B summarize.py $exp1
python -B summarize.py $exp2
python -B report_tables.py $exp1 $exp2 --report report.md --figure report_figures/evidence.png
python -B budget.py $exp1 --budget 1024
```

Последняя команда обращается к `/apply-template` и `/tokenize` сервера для пересчёта покрытия обоснований. В MLflow обе серии находятся в эксперименте `lr2`. Чтобы открыть базу из архива, перейдите в распакованную папку `mlflow` и выполните `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
