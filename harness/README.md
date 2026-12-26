# My Harness — этап 1: скелет + роутер

Трёхслойная система (ТЗ `my_hurness.md` v0.3): слой 1 — агентный цикл (не знает о бэкендах),
слой 2 — роутер (выбор бэкенда по модели/дефолту + ручное переопределение + failover),
слой 3 — адаптеры (oMLX — основной, llama.cpp — фолбэк, Magnitude — каркас для больших моделей).

**Stack:** Python ≥ 3.10, только stdlib (urllib/json/argparse) — ноль зависимостей.

## Быстрый старт

```bash
# 1. поднять основной бэкенд (проверенный пресет, bench/FINDINGS.md §9)
~/.venvs-omlx/bin/omlx serve --model-dir /Users/alexander/models --host 127.0.0.1 --port 8125 --memory-guard off --paged-ssd-cache-dir /Users/alexander/omlx-cache

# 2. статус бэкендов
python3 -m harness.cli models
`harness doctor` — диагностика окружения (конфиг, бэкенды, oMLX-процесс, SSD-кэш, память, диск; OK/WARN/FAIL + подсказки).

# 3. диалог / агентный цикл с инструментами
python3 -m harness.cli ask "Сколько будет 17*23?" --tools --verbose
python3 -m harness.cli chat --backend omlx

# 4. встроенный бенчмарк (ТЗ §3.4)
python3 -m harness.cli bench -n 5 --max-tokens 192

# 5. сессии и инструменты (этап 4)
harness chat --session work --yes     # REPL с автосохранением истории
harness tools                         # built-in + MCP инструменты
harness sessions                      # список сессий

# 6. eval качества квантов (31 детерминированная задача)
harness eval --category logic         # или полный прогон: harness eval

# 7. приёмка
python3 tests/smoke.py                # этап 1
python3 tests/stage4_test.py          # этап 4
```

Инструкция по запуску/остановке LLM-сервера (oMLX) и все его параметры — в
[`SERVER.md`](../SERVER.md) в корне проекта.

Глобальная команда `harness` установлена в `/opt/homebrew/bin/harness` (обёртка над
`python3 -m harness.cli` с PYTHONPATH) — работает из любого каталога:
`harness models`, `harness chat`, `harness ask "..." --no-think`. Либо запускайте из
каталога `harness/` напрямую: `python3 -m harness.cli ...`.

## Приёмка (ТЗ)

### Этап 1

- [x] Диалог через oMLX без изменения кода слоя 1 (`smoke.py`: ask/стриминг/tools e2e).
- [x] Роутер с ручным переопределением и failover (`--backend`, registry в config.json).
- [x] Встроенный бенчмарк (`harness bench`).
- [ ] Адаптер Magnitude проверен на живом Magnitude (сейчас каркас; приоритет понижен 21.12).
- [ ] llama.cpp-адаптер проверен на живом llama-server (код общий с oMLX; проверить после поднятия).

### Этап 4 (22.12) — `tests/stage4_test.py`, 7/7

- [x] Инструменты: calculator, read/write/edit_file, list_dir, search, run_shell (песочница).
- [x] Права: confirm/deny + CLI-подтверждение (`--yes` для авто-пропуска).
- [x] MCP: stdio-клиент, конфиг `mcp_servers`, инструменты `mcp__<сервер>__<имя>`.
- [x] Компрессия контекста: бюджет + саммари моделью, защита tool-пар от разрыва.
- [x] Сессии: `chat --session NAME` (автосохранение), `harness sessions`.
- [x] Приёмочный сценарий ТЗ (правка файла + запуск тестов) — агент выполил на живом oMLX.

## Eval качества квантов (22.12)

`harness eval` — 31 задача × 6 категорий (arithmetic, code — с запуском в песочнице, logic, format,
russian, needle); проверка детерминированная, без LLM-судаьи; temperature=0, reasoning выключен.
Модели — config `eval.models` (по умолчанию MLX-4bit и oQ4e-mtp); `--category` — выборочно.
Отчёт: `bench/EVAL_QUANT.md` + `.csv` (перезаписывается при каждом прогоне), сырые ответы провалов —
`bench/eval_raw/`, затыки сервера >60 с помечаются в detail. Результат 22.12 (финал, чекер v2):
**MLX-4bit 28/31 (90%) = oQ4e-mtp 28/31 (90%)** — качество вничью, oQ4e-mtp чуть быстрее в декоде
(med 67.2 vs 59.4 t/s); первичные баллы (29/31 и 22/31) искажены затыками сервера при двух моделях
в памяти и багом MCQ-чекера. Правило: одна квантованная модель в памяти за раз. Анализ — §11 FINDINGS.

## Структура

```
harness/
├── config.json            # бэкенды, роутер, настройки агента
├── harness/
│   ├── config.py          # загрузка конфига (+ HARNESS_CONFIG)
│   ├── router.py          # слой 2: resolve/backend→model, failover, status
│   ├── mcp.py             # MCP-клиент (stdio, JSON-RPC 2.0)
│   ├── cli.py             # models | ask | chat | bench | tools | sessions | eval
│   ├── eval.py            # eval качества квантов: 31 задача + верификаторы
│   ├── backends/
│   │   ├── base.py        # contract: Backend, ChatResult, StreamChunk, ToolCall
│   │   ├── openai_compat.py  # универсальный /v1-адаптер (SSE, tool-calls)
│   │   ├── omlx.py        # oMLX: пресет + подсказки + метрики из usage
│   │   └── magnitude.py   # каркас: local:<name>:<hash>, Anthropic-формат
│   └── agent/
│       ├── loop.py        # слой 1: цикл + компрессия + история диалога
│       ├── tools.py       # 7 инструментов + права + MCP-реестр (sandbox)
│       ├── compress.py    # компрессия контекста (саммари моделью)
│       └── session.py     # персистентность сессий (JSON)
└── tests/
    ├── smoke.py           # приёмка этапа 1
    └── stage4_test.py     # приёмка этапа 4 (+ mcp_mock.py)
```

## Заметки

- **Метрики**: oMLX кладёт `generation_tokens_per_second`/`time_to_first_token` прямо в `usage` —
  адаптер вытаскивает их в `result.metrics` (видно с `--verbose`).
- **Песочница**: файловые инструменты и shell ограничены `agent.sandbox_root` (config.json);
  выход по `..` и абсолютные пути снаружи → `PermissionError`.
- **Reasoning-модели**: oMLX/Qwen4 возвращает `reasoning_content` — отдельное поле `ChatResult.reasoning`.
- **Magnitude**: формат по доке, не проверен (сервер не поднят); помечено TODO в коде.
- **Сессии**: `harness chat --session work` — история в `my_hurness/sessions/`, автосохранение
  после каждого хода; `harness sessions` — список.
- **Компрессия**: при превышении `agent.context_budget_tokens` (config.json) средние turn'ы
  заменяются саммари модели; tool-пары не рвутся. Один разовый prefill-miss после сжатия —
  норма (SSD-кэш перестраивается).
- **MCP**: `"mcp_servers": [{"name": "...", "command": "...", "args": [...]}]` в config.json;
  инструменты появляются как `mcp__<сервер>__<имя>` (`harness tools` — список).
- **Права**: `"permissions": {"confirm": ["run_shell"], "deny": [...]}` — confirm запрашивает
  ввод в REPL (или `--yes`), deny блокирует инструмент.
