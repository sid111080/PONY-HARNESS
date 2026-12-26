# LLM-сервер (oMLX) — запуск, остановка, параметры

Инференс-сервер проекта: **oMLX** (Apple Silicon, OpenAI-совместимый API).
Модель по умолчанию: `Qwen4-35B-A3B-MLX-4bit` (проверенный пресет: decode **103.6 t/s**, 18k warm 77.6 t/s, TTFT 18k 0.26–0.30 с — см. `bench/FINDINGS.md` §9).

## Где что лежит

| Что | Путь |
|---|---|
| Исполняемый файл oMLX | `~/.venvs-omlx/bin/omlx` (виртуальное окружение) |
| Каталог моделей | `/Users/alexander/models/` (корень: подкаталог = модель; `Qwen4-35B-A3B-MLX-4bit/`, `Qwen3.5-2B-MLX-4bit/`) |
| Harness (клиент) | `~/my_hurness/harness/` + глобальная команда `harness` |
| Логи сервера | `~/my_hurness/bench/omlx_srv*.log` |
| Порт | **8125** (не 8152!) |

## Запуск

**С 24.12 — простая обёртка `omlx-serve`** (`bin/omlx-serve`, глобально): `omlx-serve` /
`omlx-serve status` / `omlx-serve stop` / `omlx-serve -p PORT` — проверенный пресет внутри,
подробности в RUNBOOK.md. Ниже — низкоуровневые команды.

**В фоне (рекомендуется):**
```bash
nohup ~/.venvs-omlx/bin/omlx serve \
  --model-dir /Users/alexander/models --host 127.0.0.1 --port 8125 \
  --memory-guard off --paged-ssd-cache-dir ~/omlx-cache \
  > ~/my_hurness/bench/omlx_srv.log 2>&1 &
```

**В foreground** (остановка — Ctrl+C, удобно для отладки):
```bash
~/.venvs-omlx/bin/omlx serve --model-dir /Users/alexander/models --host 127.0.0.1 --port 8125 --memory-guard off --paged-ssd-cache-dir ~/omlx-cache
```

### Префикс-кэш на SSD (`--paged-ssd-cache-dir`, добавлен 22.12)

Кэш префиксов переживает перезапуск сервера: KV-снапшоты лежат в `~/omlx-cache`
(block_size 2048 токенов). Замерено 22.12 (`bench/stage2_test.py`, `bench/STAGE2_RESULTS.md`):
промпт 8356 токенов — холодный TTFT **23.5 с**, после перезапуска сервера с тем же
каталогом кэша — **0.14 с** (ускорение в 168 раз). Первый запуск с новым каталогом
будет холодным, дальше префиксы (системный промпт qwen CLI, долгие сессии)
пропускают prefill.

⚠️ Каталоги `~/omlx-cache` должны существовать (создаются автоматически при первом запуске).

⚠️ **`--memory-guard off` обязателен.** По умолчанию включён guard уровня `balanced`,
который держит ~8% RAM свободными и при нехватке роняет скорость декода
с 103.6 до ~37 t/s (замерено 21.12, FINDINGS §9). На 96 GB с одной моделью
(34 GB) guard не нужен.

Загрузка модели занимает ~15–25 с (34 GB с диска). Первый запрос после старта —
«холодный» (prefill ~335–400 t/s), дальше кэш прогрет.

## Проверка, что сервер жив

```bash
curl http://127.0.0.1:8125/v1/models        # JSON со списком моделей
harness models                              # то же самое через harness
open http://127.0.0.1:8125/v1/models        # в браузере
```

Base URL для любых OpenAI-совместимых клиентов: `http://127.0.0.1:8125/v1`
(API-ключ не требуется, модель: `Qwen4-35B-A3B-MLX-4bit`).

## Остановка

```bash
# мягко (по порту):
lsof -ti:8125 | xargs kill

# или жёстко (все процессы omlx):
pkill -f "omlx serve"
```

Перезапуск — той же командой из «Запуск». После перезагрузки машины сервер сам
не поднимается (см. «Автозапуск» внизу).

## Смена модели

oMLX автоматически находит модели в подкаталогах `--model-dir` (LRU-выгрузка
неактивной модели из памяти). Модели проекта лежат в `/Users/alexander/models/`
(корневой `--model-dir`, с 24.12):

| Модель | Роль | Скорость |
|---|---|---|
| `Qwen4-35B-A3B-MLX-4bit` | основная (production), дефолт харнесса | 80–103 t/s decode |
| `Qwen3.5-2B-MLX-4bit` | субагент: роутинг/фон (`--role router`) | 186 t/s, TTFT 0.03–0.08 с |

oQ4e-mtp удалена 24.12 (качество вничью 28/31 при −18% скорости; FINDINGS §11);
9B удалена после замеров связок (FINDINGS §16).

Переключение — полем `model` в запросе (`"model": "Qwen3.5-2B-MLX-4bit"`) или
в `harness` через `--model` / пресет `--role router`. Загрузка ленивая: 2B ~4 с,
35B ~15–40 с; с `--memory-guard off` обе модели живут в памяти одновременно (~41.5 GB).

## Параметры `omlx serve` (полный справочник)

### Сеть и адресация
| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--host` | `127.0.0.1` | адрес привязки (оставляйте loopback — безопасность) |
| `--port` | `8000` | порт (у нас **8125**) |
| `--tls-port/--tls-cert/--tls-key` | 8443 / — / — | HTTPS |
| `--base-path` | `~/.omlx` | каталог данных oMLX |
| `--api-key` | — | ключ авторизации (обязателен при привязке не к loopback) |

### Память (самое важное для скорости)
| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--memory-guard` | `balanced` | уровень guard: `off` / `safe` (~20% RAM) / `balanced` (~8%) / `aggressive` (~2%). **У нас `off`** |
| `--memory-guard-gb` | — | свой потолок guard в GB |
| `--max-concurrent-requests` | 8 | максимум одновременных запросов |
| `--initial-cache-blocks` | 256 | преаллокация кэш-блоков (меньше оверхед на больших контекстах) |

### Кэш префиксов (SSD)
| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--paged-ssd-cache-dir` | — | включает SSD-кэш префиксов (указывает каталог). **У нас `~/omlx-cache`** |
| `--paged-ssd-cache-max-size` | 100GB | максимум SSD-кэша |
| `--hot-cache-max-size` | 0 (выкл) | in-memory hot-кэш, напр. `8GB` |
| `--hot-cache-write-through` | выкл | немедленная запись hot-кэша на SSD |
| `--no-cache` | выкл | полностью выключить SSD-кэш |

### Загрузка/медиа
| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--max-audio-upload-size` | 100MB | лимит аудио для /v1/audio/* |
| `--max-image-upload-size` | 50MB | лимит картинок (VLM) |
| `--max-image-side-length` | 2048 | даунскейл больших картинок (0 = выкл) |
| `--embedding-batch-size` | 32 | батч эмбеддингов |

### Интеграции и сеть-исключения
| Флаг | Что делает |
|---|---|
| `--mcp-config` | конфиг MCP для интеграции инструментов |
| `--hf-endpoint` / `--ms-endpoint` | зеркала HuggingFace / ModelScope |
| `--hf-cache` / `--no-hf-cache` | искать модели в локальном HF-кэше (вкл. по умолчанию) |
| `--http-proxy` / `--https-proxy` / `--no-proxy` / `--ca-bundle` | прокси и TLS-interception |

### Прочее
| Флаг | По умолчанию | Что делает |
|---|---|---|
| `--log-level` | `info` | `trace`/`debug`/`info`/`warning`/`error` (trace = полный контент сообщений) |
| `--sse-keepalive-mode` | `chunk` | keepalive для SSE: `chunk`/`comment`/`off` |
| `--headless` | выкл | API без web UI |

## Автозапуск при входе в систему (опционально)

Чтобы сервер поднимался сам после перезагрузки — launchd-агент. Скажите «делай
автозапуск» — создам `~/Library/LaunchAgents/com.omlx.server.plist` с той же
командой и `KeepAlive`.

## Диагностика

```bash
tail -f ~/my_hurness/bench/omlx_srv.log     # лог сервера
lsof -iTCP:8125 -sTCP:LISTEN                # кто слушает порт
memory_pressure | tail -1                   # свободная память
harness bench -n 3                          # встроенный замер скорости
```

Если скорость внезапно упала до ~37 t/s — проверьте, не поднят ли сервер без
`--memory-guard off` (второй экземпляр на том же порту не поднимется, но на
другом — поднимется; `lsof -iTCP -sTCP:LISTEN | grep -i python`).
