# harness/ — My Harness: CLI + библиотека (этап 4)

Отдельный процесс (Python), общается с сервером только по OpenAI-совместимому API
и служебным эндпоинтам (`/v1/models`, `/health`, `/metrics`) — жёсткой связки с сервером
внутри процесса быть не должно (ТЗ §6, п.6).

Планируемые команды (ТЗ F11, F13):

```
my-harness run     --dataset <yaml|jsonl> --model <имя> --server <url>   # прогон + метрики
my-harness compare --baseline <отчёт> --candidate <отчёт>                # A/B-дифф
my-harness start   <claude|codex|...> --model <имя>                      # агентский режим
my-harness report  --from <runs...>                                      # сборка отчётов
```

Планируемая структура:

```
harness/
├── pyproject.toml
├── my_harness/
│   ├── cli.py           # команды (typer/click)
│   ├── client.py        # OpenAI-совместимый клиент + SSE
│   ├── datasets.py      # загрузка YAML/JSONL, валидация
│   ├── metrics.py       # точность по шаблону, ROUGE/BLEU, чекеры, needle-check
│   ├── runner.py        # прогон, метрики (tok/s, TTFT, очередь), конкурентность
│   ├── reports.py       # JSON + Markdown/HTML, дифф отчётов (F10)
│   ├── agents.py        # выдача конфигурации внешним агентам (по образцу unsloth start)
│   └── presets.py       # пресеты сэмплинга, единый YAML с сервером (F15)
└── tests/               # фикстурные датасеты (ТЗ N5)
```

Статус: создание — этап 4; раннер замеров этапа 0 — в `scripts/bench/`.
