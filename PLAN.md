# PLAN.md — My Harness 2.0: свой harness под свой сервер

**Статус:** фаза 0 выполнена (аудит + план), 26.12.2026
**Стек (решение пользователя):** Python-ядро (эволюция `harness/`) + FastAPI + vanilla/htmx-одностраничник; CLI остаётся тонким клиентом.
**Движок:** oMLX — чемпион замеров (§9–§19: 103.6 t/s, MTP, префикс-кэш ×190, tiered KV на SSD). НЕ форкаем. Magnitude берём идеями (append-only, KV-флексинг), не кодом.
**Версия ТЗ:** my_hurness.md 0.5 → после фазы 1 будет 0.6.

---

## 0. Аудит текущего состояния (факты, 26.12)

**Ядро** (`harness/`, 1764 строки Python, 14 модулей):

| Модуль | Строк | Что делает |
|---|---:|---|
| cli.py | 420 | 8 команд: models, ask, chat, bench, doctor, tools, sessions, eval |
| eval.py | 297 | eval качества: TASKS (арифметика/код/…), check-хендеры |
| agent/tools.py | 224 | Toolset: calculator, read_file, write_file, list_dir, run_shell, edit_file, search + песочница |
| backends/ | 343 | base + omlx + openai_compat + magnitude; default_model-фикс (§16) |
| agent/loop.py | 120 | агентная петля: tool_calls, стриминг, reasoning, max_steps |
| router.py / route.py | 132 | реестр моделей, failover; автороутинг (rule-префильтр + 2B-классификатор, §18) |
| agent/compress.py | 57 | локальное сжатие истории (без модели) |
| agent/session.py | 40 | сохранение/загрузка сессий |
| mcp.py | 81 | MCP-клиент (в конфиге серверов пока нет) |
| config.py | 43 | config.json: backends/router/roles/auto_route/agent/permissions |

**Что уже работает и проверено живьём:** роутер+роли (`--role router`), автороутинг (`--auto-route`, 10/10),
песочница, сессии, eval (31 задача), doctor (включая проверку загруженных моделей §17 и auto-route §18),
bench (gen t/s/TTFT), стриминг с метриками (§15.3), no-think.

**Чего нет (и будет в 2.0):** UI, reasoning-выбор per-model в UX, управление сервером из harness'а,
model manager (hf), датасеты, контракт append-only/компакция, упаковка.

---

## 1. Целевая архитектура

```
┌─────────────────────────────────────────────────────────┐
│  .app / .dmg / .pkg  (фаза 3: обёртка, не переписывание) │
│  ┌───────────────────────────────────────────────────┐  │
│  │  FastAPI-сервер harness'а (localhost)              │  │
│  │  • Web UI: vanilla/htmx (чат, настройки, статус)   │  │
│  │  • REST/SSE: тот же API для CLI и внешних клиентов │  │
│  │  • Ядро: router/agent/tools/sessions/compress      │  │
│  │    (существующий Python-код, инкапсулируется)      │  │
│  └──────────────────┬────────────────────────────────┘  │
│                     │ OpenAI-совместимый API             │
│  ┌──────────────────▼────────────────────────────────┐  │
│  │  oMLX (движок; запуск — кнопкой в UI = явная       │  │
│  │  команда пользователя, правило RUNBOOK соблюдается)│  │
│  │  35B + 2B, MTP, префикс-кэш, tiered KV             │  │
│  └────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

Принципы:
1. **Ядро не переписываем** — FastAPI-слой оборачивает существующие модули (router, Agent, Toolset, eval).
2. **CLI = клиент того же API** (тонкий режим), одна логика на два интерфейса.
3. **oMLX — отдельный процесс-движок**; harness его не эмулирует и не форкает.
4. **Append-only история** — контракт для всех сессий (урок dsh §17–§19: переписывание ранней истории
   ломает префикс-кэш → стойки TTFT 94–124 с; сессия крупнее окна → кламп max_tokens=1).

---

## 2. Требования пользователя → механизмы

### 2.1 Выбор уровня reasoning под конкретную модель
- UX-шаблон (у dsh): **off / low / medium / high**.
- Механизм: `chat_template_kwargs: {enable_thinking: bool}` + `thinking_budget` (если модель поддерживает).
- Возможности определяются **per-model** (oMLX-метаданные + probe при подключении), в UI показываются
  только поддерживаемые уровни.

| Модель | enable_thinking | thinking_budget | Примечание |
|---|---|---|---|
| Qwen4-35B-A3B-MLX-4bit | ✅ проверено (§12, --no-think) | ❓ проверить живьём | в model_settings.json oMLX есть поле thinking_budget_enabled |
| Qwen3.5-2B-MLX-4bit | ✅ проверено (§16: без no-think жжёт 128+ скрытых токенов) | ❓ проверить живьём | |

Маппинг уровней (черновик, цифры уточнить живьём): off → enable_thinking=false;
low → budget ~512; medium → ~2048; high → ~8192 (или без бюджета, если не поддерживается).

### 2.2 Настройка параметров модели в UI
Два слоя:
- **Harness-слой** (`config.json`): модель по умолчанию, роли, auto_route, агент-параметры (max_steps,
  sandbox_root, context_budget). UI редактирует через свой API.
- **oMLX-слой** (admin API, §15.4): temperature/top_p/top_k, thinking_budget, KV-кванты (позже).
  v1: только temperature/max_tokens/top_p + reasoning; глубже — кнопка «расширенные» после фазы 1.

### 2.3 Установка одним кликом (.pkg/.dmg) — фаза 3
- Bundled venv (Python- рантайм внутри) + `.app` bundle → `.dmg` (drag-to-Applications) + `.pkg`.
- Прецедент индустрии: Unsloth Desktop (`brew install --cask unsloth` + install.sh). Brew cask — опционально после.
- **oMLX не бандлим** (mlx-зависимости тяжёлые): приложение детектит oMLX при первом запуске,
  предлагает установить/указать путь (путь Magnitude/Unsloth). Приложение лёгкое.
- Запуск/остановка oMLX — только кнопками (явная команда; автозапуск запрещён, правило §11/RUNBOOK).

---

## 3. Тулз-слой в духе Unsloth (фаза 2)

Из доков Unsloth берём (проверено 26.12):
1. **Auto-compaction / rolling context window** — контракт истории: компакция при 80% окна,
   handoff-саммари (движок — 2B, как в dsh-профиле §19), append-only вне компакции.
2. **Model manager**: hf download/каталог/кванты/диск (обёртка над `hf` CLI — скилл hf-cli уже есть),
   статус моделей oMLX (загружено/память).
3. **Data Recipes**: датасеты из PDF/CSV/DOCX — задел, v2 фазы 2.
4. **Sandboxing**: существующая песочница + расширение (какие файлы доступны модели — как у Unsloth).
5. **Doctor в UI**: та же диагностика, что CLI (бэкенды, загруженные модели, память, диск, auto-route).

НЕ берём (осознанно): обучение/fine-tuning (это отдельный продукт; unsloth-библиотека herself),
browser/computer use, LAN/remote (v1 — только localhost).

---

## 4. Уроки dsh → контракт harness'а (обязательные инварианты)

1. **Append-only**: история сессии только добавляется; переписывание (праuner-типа) — только явной
   компакцией, и тогда префикс-кэш перестраивается осознанно (один раз), а не каждые 10 ходов.
2. **Окно и компакция**: контекст-окно объявляется для модели; компакция при 80%; саммари — отдельный
   вызов (движок настраиваем: 2B/35B).
3. **Никаких resumed-сессий крупнее окна** (урок §19 кра.case: max_tokens=1 кламп): при открытии
   сессии крупнее окна — предложить компакцию сразу, а не клампить вывод.
4. **max_tokens в запросах** = окно − промпт с запасом (как делает dsh) — но только после проверки п.3.

---

## 5. Фазы и критерии приёмки

### Фаза 0 — аудит + план ✅ (этот документ)

### Фаза 1 — UI-ядро
- **M1 (чат)**: ✅ ПРИНЯТ живьём (26.12): `harness/server/` (app.py, reasoning.py, static/),
  команда `harness serve`, секция `server` в config.json; 15/15 тестов (tests/test_server.py);
  попутно починен латентный баг router.py (импорт Backend). Живая приёмка на oMLX: стриминг,
  35B↔2B, reasoning off/on с бюджетами, сессии — всё зелёное (FINDINGS §20). Открытые вопросы
  §6 закрыты: thinking_budget работает только top-level полем (код исправлен).
  *Приёмка:* чат в браузере на oMLX со стримингом; переключение 35B↔2B; reasoning off/on виден
  в поведении 2B (нет скрытых токенов при off).
- **M2 (параметры+управление)**: ✅ код готов (26.12): GET/PUT /api/params (round-trip с
  config.json + валидация), тумблер auto-route (классификатор в /api/chat, событие start
  содержит вердикт), кнопки сервера /api/server/start|stop|status (omlxctl.py, пресет из
  SERVE_PRESET; клик = явная команда по RUNBOOK), GET /api/doctor (общий harness/doctor.py
  с CLI); top_p в бэкенде. 25/25 тестов.
  **Принят живьём (26.12)**: «Пуск»/«Стоп» через кнопки — полный цикл start→stop→start ✓;
  auto-route LIGHT→2B (перевод, 4.2 с) / HEAVY→35B (код, 13.1 с с холодной загрузкой) ✓;
  round-trip параметров ✓ (конфиг восстановлен). По пути починены два живых бага omlxctl:
  (1) Path.home() доверял $HOME (в обёртках запуска HOME=каталог проекта → путь к venv
  ломался; исправлено на pwd.getpwuid); (2) PYTHONPATH с "." утекал в ребёнка и затенял
  пакет omlx каталогом-репозиторием (namespace package → ImportError __version__;
  исправлено чистым окружением ребёнка).
  *Приёмка:* параметры round-trip через config.json; кнопки сервера работают и уважают правило
  «только явная команда»; auto-route в UI переключается и действует на новые запросы.

### Фаза 2 — тулз-слой
- Model manager (hf download/каталог/диск), компакция+append-only контракт, eval в UI, doctor-расширения.
  *Приёмка:* скачать модель из UI и увидеть её в oMLX; сессия проходит точку компакции без стоек TTFT > 10 с.

### Фаза 3 — упаковка
- .app/.dmg/.pkg, first-run детект oMLX, версионирование, (опц.) brew cask.
  *Приёмка:* чистая VM/пользователь: двойной клик по .dmg → приложение → кнопка «запустить oMLX» → чат.

---

## 6. Открытые вопросы — ЗАКРЫТЫ живьём 26.12 (подробно: bench/FINDINGS.md §20)

1. **thinking_budget**: работает, но только top-level полем запроса; в chat_template_kwargs
   молча игнорируется (35B: 445→140 симв / 150→67 токенов при budget=64, воспроизводимо).
   Код исправлен: openai_compat.py шлёт бюджет top-level; reasoning.py = build_ctk + budget_for.
2. **admin API**: 142 роута. Ключевые: /v1/models/{id}/load|unload, /v1/models/status,
   PUT /admin/api/models/{id}/settings (thinking_budget_enabled/tokens per-model),
   /admin/api/hf/* (model manager фазы 2), /admin/api/bench/*, /health, /tokenize.
   Аутентификация локально не требуется; GET на settings → 405.
3. **max_tokens > окна**: oMLX не клампит и не ошибается (999999 принят, finish=stop на EOS);
   дефолт сервера 32768. Кламп max_tokens=1 (§19) — на стороне клиента. Контракт: запас
   max_tokens ≥ бюджет reasoning + запас на ответ.
4. **Память 2B**: держать resident — 2.1 ГБ, warm ttft 0.13 с (дёшево, саммари-движок).
   35B холодная загрузка ~12 с (~3 ГБ/с NVMe).

---

*Источники фактов: bench/FINDINGS.md §9–§19, RUNBOOK.md, my_hurness.md 0.5, логи oMLX 21–25.12,
доки Unsloth (unsloth.ai/docs, 26.12), README Magnitude (Apache 2.0, inference engine, GGUF).*
