# Этап 0. Аналитическая записка
## LLM-сервер на Swift + MLX и инференс-харнесс My Harness

**Статус:** черновик v0.2 — на утверждение (гейт этапа 0, ТЗ §3: «Начало разработки без утверждения записки не допускается»)
**Дата:** 2026-12-19
**Основание:** ТЗ `my_hurness.md`
**Платформа:** macOS 26.6.2, Apple M2 Max, 96 ГБ unified memory (~72 ГБ wire limit по умолчанию), Metal 3; Swift 6.4 (Xcode 27.0); свободно на диске 459 ГБ; сеть до HuggingFace/GitHub доступна

---

## 1. Что изучали и как

| Проект | Источники | Факты |
|---|---|---|
| **SwiftLM** (SharpAI/SwiftLM) | GitHub (README, бенчмарки, скрипты тестов/профилирования), GitHub API | MIT, Swift, 813★, 58 форков, активен (push 2026-12-19) |
| **vllm-mlx** (waybarrios/vllm-mlx) | GitHub (README/docs), PyPI, GitHub API | Apache-2.0, Python, 1677★, v0.4.1, активен (push 2026-12-18) |
| **Unsloth Desktop** | Локальный исходный код `/Users/alexander/unsloth` (`studio/`, `unsloth_cli/`) | AGPL-3.0 (studio) |

Проверка машины: M2 Max / 96 ГБ подтверждены (`hw.memsize` = 96 GiB); Swift 6.4 + Xcode 27 установлены; Python 3.15 (Homebrew); MLX/torch не установлены; локальных моделей нет (`~/models` и HF-кэш отсутствуют) — модели придётся скачивать.

---

## 2. Анализ решений

### 2.1 SwiftLM (SharpAI/SwiftLM)

**Позиционирование:** нативный Swift-сервер инференса MLX-моделей, строгий OpenAI-совместимый API, без Python runtime и GIL, один self-contained binary (в комплекте `mlx.metallib`).

**Архитектура:**
- Нативный Swift поверх MLX; ML-модели — через **mlx-swift-lm** (SwiftLM использует форк SharpAI/mlx-swift-lm с собственными фиксами).
- Сборка из исходников: `./build.sh` (submodules, cmake, компиляция Metal-керNEL, Swift release build); есть готовые бинарники в Releases.
- Тесты: `make test` — bootstrap + `swift test`, 200+ тестов; обёртка **падает, если выполнено меньше 200 тестов** (ловит silent-fail, когда MLX абортит процесс из-за незагруженной Metal-библиотеки, а `swift test` возвращает 0).

**Ключевые функции:**
- OpenAI-compatible API (строгий);
- SSD-стриминг experts для oversize MoE (`--stream-experts`) — обход своппинга, чтение expert-слоёв прямо с NVMe;
- TurboQuant — гибридное сжатие KV-кэша V2+V3 (`--turbo-kv`);
- MTP speculative decoding (`--mtp`);
- sliding-window контекст, chunked prefill, prefix/prompt cache;
- vision (авто-детект, fallback в text-only при неполном конфиге);
- macOS-сервер + iOS-приложение (SwiftBuddy).

**Опубликованные замеры (из README; у них свои машины, не наша):**

M6 32 ГБ (base): gemma-4-26B-A4B 4-bit (MoE, ~4B active) — decode 53.9 tok/s, пик GPU 19.5 ГБ; Qwen3.6-35B-A3B 4-bit — 48.4 tok/s на GPU / 14.1 tok/s при SSD-стриминге (пик 5.7 ГБ); Qwen3.8-27B dense 4-bit — 9.5 tok/s (bandwidth-bound: ~107 ГБ/s ≈ 63% от 170 ГБ/s).

M5 Pro 64 ГБ, gemma-4-26B-A4B 4-bit (512 / 40K / 100K контекст):

| Конфигурация | tok/s (512/40K/100K) | Память на 40K |
|---|---|---|
| Vanilla | 77.5 / 44.3 / 27.5 | 48.7 ГБ |
| + TurboQuant | 77.3 / **70.1 / 66.9** | **18.2 ГБ** |
| MTP + TurboQuant | 72.1 / 65.2 / 62.1 (avg 66.2) | 17.3 ГБ |
| SSD Stream | 10.8 / 10.4 / 9.0 | 24.2 ГБ |

Выводы SwiftLM: MoE — «sweet spot» (активные experts читаются на токен, decode в 5–6× быстрее dense того же класса); TurboQuant даёт ~2× TTFT на 100K и сокращает память в ~2.3 раза; 8-bit модель на 26 ГБ требует SSD-стриминга и упирается в ~10K контекста; MTP на 4-bit MoE почти бесплатен, но не выигрывает (verify-прогон compute-bound).

**Методология их бенчмарков (берём целиком):** warm-up + медиана из 3 прогонов; уникальный nonce в начале каждого промпта (prompt cache не может попасть); «needle check» — спрятанное кодовое слово, которое ответ обязан вернуть (контроль качества, а не только скорости); memory guard — аборт кейса, если swap вырос более чем на 2 ГБ; time-weighted TPS = `total_tokens / sum(60/TPS)` (корректное wall-clock среднее, а не арифметическое).

**Что берём на проработку:** архитектуру «нативный Swift + MLX, один бинарник»; методологию бенчмарков; тест-практис (bootstrap Metallib, fail-if-few-tests); profiling-скрипты; приёмы борьбы с memory-багами на Limited-RAM машинах (ограниченный buffer cache, корректная оценка KV с учётом sliding-window/linear-attention слоёв).

**Риски:** зависимость от форкнутого mlx-swift-lm (рассинхрон с апстримом ломал SSD-путь в релизах b769/b773); `--turbo-kv` не действует при заданном `--ctx-size` (RotatingKVCache vs KVCacheSimple); CPU-слои MoE (`--gpu-layers`)都非常 медленные (~0.4 tok/s prefill) — годится только как способ «не уронить память», не как скорость.

### 2.2 vllm-mlx (waybarrios/vllm-mlx)

**Позиционирование:** «vLLM-style» сервер для Apple Silicon: continuous batching + OpenAI **и** Anthropic API в одном процессе, нативный MLX.

**Архитектура:** Python-пакет (PyPI `vllm-mlx`, Python 3.10+), Metal-керNELы через MLX, unified memory, без конвертации моделей.

**Ключевые функции:**
- APIs: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/responses`) + Anthropic (`/v1/messages` со стримингом, tools, system);
- **continuous batching, paged KV cache, trie-based prefix caching, SSD-tiered KV-кэш** (`--ssd-cache-dir`), warm prompts (`--warm-prompts`, 1.3–2.25× TTFT);
- MCP tool calling (19 парсеров: OpenAI, Anthropic, Gemini, Qwen, DeepSeek, Gemma…); structured output через lm-format-enforcer;
- мультимодальность: текст+image+video+audio, TTS (Kokoro, Chatterbox, VibeVoice, VoxCPM), STT (Whisper, RTF до 197× на M4 Max);
- reasoning-парсеры (Qwen3, DeepSeek-R1), MoE expert reduction (`--moe-top-k`, +7–16% на Qwen3-30B-A3B), speculative decoding (`--enable-mtp`), sparse prefill;
- **Prometheus `/metrics`**, встроенный benchmarker `vllm-mlx bench-serve` (прогоны промптов, CSV/JSON на выход);
- валидировано с 7 агентскими CLI (OpenCode, pi, Codex, Claude Code, Copilot CLI, Cline, OpenClaw) — streamed tool interaction + точный file edit.

**Опубликованные замеры (M4 Max 128 ГБ, greedy, один поток):** Qwen3-0.6B-8bit — 417.9 tok/s / 0.7 ГБ; Llama-3.2-3B-4bit — 205.6 tok/s / 1.8 ГБ; Qwen3-30B-A3B-4bit — 127.7 tok/s / ~18 ГБ.

**Что оцениваем/берём:** стратегии планирования (continuous batching, paged KV, prefix-trie, SSD-ярусы кэша) — как алгоритмы для переиспользования в Swift-реализации; формат метрик Prometheus; идею «один сервер — два API-профиля» (OpenAI + Anthropic) для агентского режима; bench-serve как прототип нашего харнесс-рана.

**Риски:** Python-оверхед (GIL/asyncio) против нативного Swift; молодой проект (создан 2025-12), API меняется; один мейнтейнер (bus factor). Отдельно: официального MLX-бэкенда у vLLM нет — это независимая «vLLM-style» реализация на чистом MLX.

### 2.3 Unsloth Desktop (локальный исходный код)

**Архитектура:**
- **Backend:** Python FastAPI (uvicorn), модульный монолит (`studio/backend/main.py` ~4.1K строк, `routes/` — 40+ модулей);
- **Inference:** оркестратор на подпроцессах (`core/inference/orchestrator.py`): постоянный подпроцесс на модель, при переключении моделей с разными версиями transformers — kill/spawn; движки: нативные бэкенды (MLX через mlx-lm/mlx-vlm, llama.cpp, whisper.cpp, audio_cpp…) и managed engines (vLLM, SGLang, lemonade, mxc, strata, tabbyapi…);
- **Frontend:** React + Vite (TypeScript), assistant-ui, radix; **desktop-shell:** Tauri (`src-tauri`);
- **CLI:** `unsloth_cli` (typer): команды `start`, `run`, `train`, `eval`, `export`, `doctor`, `studio`, `npu`, `mcp`, `chat`, `inference`.

**Агентский режим (`unsloth start <agent>`, `commands/start.py` ~9.9K строк) — механика подключения внешних агентов:**
- агенты: claude, codex, hermes, deepseek-harness, openclaw и др.;
- для Claude Code: env-переопределения `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL` + вымускирование конфликтующих переменных (`ANTHROPIC_API_KEY`, `CLAUDE_CODE_USE_*` и т.п.);
- для Codex: запись конфига с `base_url = <server>/v1`, профиль `unsloth_api`, env-ключ `UNSLOTH_STUDIO_AUTH_TOKEN`, tuned stream idle timeout (1_200_000 мс — под медленный первый токен локальной модели);
- чеканка API-ключей (`agent_api_key.json`), health-polling сервера (`UNSLOTH_STUDIO_URL`, дефолт `http://127.0.0.1:8888`), авто-запуск сервера, yolo-флаги per-agent;
- смена модели — через хаб, endpoint для агента не меняется.

**Chat/хаб/настройки:** история сессий, системные промпты, экспорт диалогов, вставка промптов; каталог моделей с picker'ом, фильтрами, пресетами; live-метрики генерации.

**Что переносим в My Harness (ТЗ §4.3):** механику `start <agent>` (env/config-выдача + ключи + health-poll + автозапуск); хаб как скан `models/` с карточками и пресетами; чат с экспортом в JSONL-датасет; единый источник настроек (YAML); naming-конвенции команд CLI.

**Риски/ограничения:** лицензия **AGPL-3.0** — используем только как референс UX и формата артефактов, код не копируем (по ТЗ F9 питоновская часть Unsloth вызывается как внешний CLI); огромная кодовая база —难 переиспользовать как библиотеку; оркестрация подпроцессами даёт оверхед, которого мы избежим нативным Swift.

---

## 3. Сравнительная таблица

| Критерий | SwiftLM | vllm-mlx | Unsloth Desktop |
|---|---|---|---|
| Ядро | Swift + MLX (mlx-swift-lm форк) | Python + MLX | Python + мультимодвижки (MLX/llama.cpp/vLLM/SGLang) |
| API | OpenAI (строгий) | OpenAI + Anthropic + MCP | свой API + OpenAI-совместимость |
| Continuous batching | не заявлен явно | **да** | через подпроцесс-движки |
| KV-кэш | TurboQuant-сжатие, prefix cache | paged + trie prefix + SSD-ярусы | зависит от движка |
| MoE/SSD | `--stream-experts` (проверено на 100B+) | `--moe-top-k`, SSD-tiered KV | managed engines |
| Speculative | MTP | MTP + sparse prefill | — |
| Мультимодальность | vision | text/image/video/audio + TTS/STT | media-генерация, RAG |
| Метрики | profiling-скрипты | Prometheus `/metrics` | api/health, api/system |
| Агент-режим | — | 7 CLI валидировано | **`start <agent>` — эталон** |
| Лицензия | MIT | Apache-2.0 | AGPL-3.0 |
| Роль для нас | **референс архитектуры сервера** | **референс планировщика/кэша** | **референс UX харнесса** |

---

## 4. Архитектурные решения (предложения на утверждение)

**D1. Сервер: Swift 6.x + MLX Swift.** Нативный Metal-путь без Python/GIL; strict concurrency (actors) для изоляции GPU-доступа (ТЗ §6). MLX Swift фиксируем в `Package.resolved`, обновления — только явным этапом (риск ТЗ §8).

**D2. HTTP: Vapor 4 (поверх SwiftNIO).** Быстрее в разработке: роутинг, middleware, валидация, async/await; SSE-стриминг и отмена — через стриминговые ответы Vapor с спуском до NIO-каналов при необходимости (backpressure, client disconnect → освобождение KV-слотов). Чистый SwiftNIO — альтернатива с большим контролем и большим Объёмом кода; не берём на MVP.

**D3. Токенизатор: нативный Swift-модуль + Python-фолбэк.** BPE/SentencePiece/WordPiece/Unigram на Swift (по образцу подходов Apple mlx-swift-examples); для кастомных токенизаторов (например, o200k у GPT-OSS) — вызов Python-токенизатора сабпроцессом (запасной вариант из ТЗ §8). Решение проверяем на этапе 1 на 2–3 архитектурах.

**D4. UI: web-интерфейс, который отдаёт сам сервер** (открытый вопрос №1 ТЗ). Быстрее в разработке, единый артефакт, работает из браузера; жёсткое требование ТЗ §6 соблюдается: UI ходит только в OpenAI-совместимый API и `/v1/models`, `/health`, `/metrics`. Нативный SwiftUI-клиент — бэклог.

**D5. Харнесс: Python 3.12+ (отдельный процесс).** CLI + библиотека (`my-harness run/compare/start`), ходит в сервер только по API (ТЗ §6, п.6). Экосистема: httpx, pydantic, sacrebleu/rouge, pandas/jinja для отчётов. Python 3.15 из Homebrew может быть свеж для части пакетов — при проблемах фиксируем venv на 3.12/3.13.

**D6. Компоненты (по ТЗ §6):** API Gateway (Vapor-роуты, SSE) → Scheduler (actor: очередь, continuous batching, fair scheduling) → Engine (actor: токенизация, forward, семплинг, KV) → Model Manager (реестр, лимиты памяти, dual-model) → Metrics/Logger (JSON-логи, Prometheus) → My Harness (внешний) → UI (внешний клиент).

**D7. Ожидаемая производительность на M2 Max (400 ГБ/s bandwidth, оценка для планирования KPI):** dense 8B 4-bit (~4.5 ГБ) — theoretical ~85 tok/s single stream, realistically 50–70; batch-8 KPI ≥30 tok/s достижим с continuous batching. Dense 24–30B 4-bit — ~13–25 tok/s single. MoE 80B-A3B 4-bit (~1.7 ГБ активных весов на токен) — decode потенциально 60–100+ tok/s при full-RAM размещении (~45 ГБ); SSD-стриминг — деградация до ~10–15 tok/s (по образцу замеров SwiftLM). TTFP ≤800 мс для 2K-промпта на 8B — реалистично. Финальные цифры — после контрольных замеров (§6).

---

## 5. Целевые модели (предложение; открытый вопрос №2 ТЗ)

Покрытие архитектур из F1 (Qwen, Llama, Mistral, GPT-OSS, DeepSeek-MoE) + диапазон «8B dense → крупная MoE» под 96 ГБ:

| # | Модель | Класс | Оценка 4-bit | Что проверяем |
|---|---|---|---|---|
| 1 | Qwen3-8B | dense 8B | ~4.5 ГБ | базовый KPI N1 (30 tok/s @ batch 8, TTFT) |
| 2 | Llama-3.1-8B-Instruct | dense 8B | ~4.5 ГБ | Llama-family, токенизатор |
| 3 | Mistral-Small-3.2-24B-Instruct | dense 24B | ~13 ГБ | Mistral-family, средняя плотная |
| 4 | GPT-OSS-20B | MoE 21B/3.6B act | ~12 ГБ | GPT-OSS-архитектура, k/j вентили, o200k-токенизатор |
| 5 | Qwen3-Next-80B-A3B | MoE 80B/3B act | ~42–45 ГБ | крупная MoE (пример из ТЗ), длинный контекст |
| (+6, опц.) | DeepSeek-V2-Lite | MoE 16B/2.4B act | ~9 ГБ | DeepSeek-MoE из F1, дёшево докупить |

Бюджет памяти: худший кейс (модель №5) — ~45 ГБ веса + KV по конфигу; в 96 ГБ влезает с запасом. Dual-model режим: пары вида 8B+8B (~10 ГБ), 20B+8B, 24B+8B.

---

## 6. Методика контрольных замеров (статус: НЕ выполнены — план готов к запуску)

**Метрики на каждую модель × каждый сервер:**
- время загрузки cold/warm (веса + KV + прогреть);
- prefill/decode tok/s; time-weighted TPS;
- TTFT на длинах промпта 512 / 2K / 8K / 32K (и 128K где поддерживает модель);
- пик памяти: RSS процесса + GPU wired (контроль wire limit);
- суммарная пропускная способность при batch 8 и P99 latency при 16 параллельных;
- качество: needle check (кодовое слово в промпте, обязан быть в ответе) —speed без quality-контроля не засчитываем.

**Методология (перенята у SwiftLM):** warm-up + медиана 3 прогонов; уникальный nonce на промпт; memory guard (+2 ГБ swap → аборт кейса); фиксированные seed/temperature для скорости и отдельный прогон на качестве.

**Инструменты:** для референсов — собственные profiler-скрипты SwiftLM и `vllm-mlx bench-serve`; для нашего сервера — харнесс (этап 4), но для этапа 0 достаточно простого раннера на httpx + SSE-клиент (скрипт в `scripts/bench/`). Формат отчёта — единый JSON + Markdown (задел под F10).

**План запуска (после утверждения записки):**
1. Скачивание моделей (HF доступен; суммарно ~75–90 ГБ на диск — влезает в 459 ГБ);
2. Сборка SwiftLM (`build.sh`) и установка `vllm-mlx` в изолированный venv;
3. Прогон матрицы «модель × сервер» (наш сервер появится на этапе 1 — сначала прогоняем два референса, третий добавим позже);
4. Заполнение таблиц в этой записке + приloth-файлы в `reports/`.

Оценка машинного времени: ~2–4 часа чистого прогона + время на загрузку весов (зависит от канала).

---

## 7. Что переносим из Unsloth Desktop (UX, ТЗ §4.3)

- **Агентский режим:** `my-harness start <agent>` — та же механика, что у `unsloth start`: env-переопределения для агента (ANTHROPIC_BASE_URL/AUTH_TOKEN/MODEL; для Codex — запись конфига с base_url), чеканка локального API-ключа, health-poll, автозапуск сервера, вымускивание конфликтующих env; смена модели через хаб без перенастройки агента.
- **Хаб моделей:** скан `models/`, карточка (архитектура, параметры, квантование, размер на диске, оценка влезаемости в 96 ГБ), load/unload из карточки, индикатор состояния.
- **Чат:** стриминг, история сессий между перезапусками, системные промпты на сессию, live-метрики (tok/s, TTFT, длина контекста), вставка промптов из файлов, экспорт в Markdown/JSONL (датасет для харнесса).
- **Настройки:** глобальные дефолты сэмплинга + per-model пресеты; единый YAML-источник (F7/F15); правка на лету.
- **Naming:** команды CLI в духе `start/run/eval/compare/export/doctor`.

---

## 8. Риски

**Из ТЗ §8 (подтверждены исследованием):**
1. Нестабильность API MLX Swift — фиксируем версию в lock-файле (SwiftLM-опыт: форк mlx-swift-lm ломался при sync с апстримом);
2. Токенизация — нативный Swift-модуль + Python-сабпроцесс как фолбэк (D3);
3. KV-кэш на 128K — десятки ГБ; обязательны сжатие (образец TurboQuant) и лимиты; тесты на границе wire limit;
4. MoE на SSD — деградация скорости; замерить и зафиксировать (у SwiftLM SSD-стриминг даёт ~3–5× деградацию против full-RAM);
5. Размер `models/` — проверка свободного места перед загрузкой + внятная ошибка;
6. Tool-calling качеством зависит от модели — агентские сценарии в чек-листе харнесса (F8);
7. Расхождение с Unsloth-пайплайном — сверка выходов на этапе 4.

**Новые из исследования:**
8. vllm-mlx — молодой проект с одним мейнтейнером: берём алгоритмы, не код; не строим на нём прод-зависимостей;
9. Unsloth AGPL-3.0: только референс, код не копируем; интеграция — через внешний CLI и HTTP API;
10. Python 3.15 (Homebrew) слишком свеж для ML-пакетов: харнесс-зависимости фиксировать в venv (3.12/3.13);
11. Metal toolchain: на Swift 6.4/Xcode 27 SwiftPM встраивает metallib сам, но нужен установленный Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`) — учитываем в bootstrap-скриптах (урок SwiftLM).

---

## 9. План этапа 1 (каркас) — после утверждения записки

- **M1.** SwiftPM-каркас сервера: исполняемый файл, конфиг (YAML + env + CLI, приоритет CLI > env > YAML, ТЗ F7), JSON-логирование, `/health`, заглушка `/metrics`;
- **M2.** Model Manager: скан `models/` (MLX-safetensors + GGUF), определение архитектуры, лимиты памяти (wire limit, веса, KV), проверка свободного места, hot load/unload;
- **M3.** Engine: токенизатор (нативный + фолбэк), загрузка весов, одиночная генерация без стриминга, KV-кэш;
- **M4.** API Gateway: `POST /v1/chat/completions` (без стриминга), `GET /v1/models`, валидация параметров (temperature/top_p/top_k/max_tokens/stop/seed/repetition_penalty), ошибки превышения контекста (F4);
- **M5.** Демо на Qwen3-8B + модульные тесты (≥70% логики API-слоя, ТЗ N5); критерий приёмки №1–2: OpenAI SDK (Python) работает без правок.

Этап 2 (стриминг SSE, continuous batching, отмена) — по ТЗ далее.

---

## 10. Открытые вопросы (нужны решения)

1. **Утверждаем записку?** (гейт начала разработки)
2. **UI:** web-интерфейс от сервера (рекомендация) или нативный SwiftUI-клиент?
3. **HTTP:** Vapor 4 (рекомендация) или чистый SwiftNIO?
4. **Токенизатор:** нативный Swift + Python-фолбэк (рекомендация)?
5. **Язык харнесса:** Python (рекомендация)?
6. **Целевые модели:** утвердить список из §5 (5 + опциональная 6-я)?
7. **Бенчмарки этапа 0:** запускать сразу после утверждения (скачивание ~75–90 ГБ моделей, 2–4 часа машинного времени) — или сначала каркас (M1–M2), замеры позже?

---

*Конец записки. Приложение: план замеров — `scripts/bench/README.md`; каркас каталогов — корень репозитория.*