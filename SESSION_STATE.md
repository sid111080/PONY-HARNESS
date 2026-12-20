# SESSION_STATE — My Harness

_Обновлено: 2026-12-20 ~03:15 (loc). Назначение: непрерывность сессий — продолжать отсюда.
Главный документ проекта: `my_hurness.md` (v1.2, закоммичена). Этот файл — рабочий срез состояния._

## 1. Проект в двух словах

Свой harness (Python) + LMM-сервер (Swift, web-UI) по образцу Unsloth Desktop.
Сравниваем **Qwen4-35B-A3B-MLX-4bit (unsloth)** vs **Qwen4-35B-A3B-GGUF (UD-Q4_K_XL)**
на трёх серверах: **наш (новый)** / **Unsloth Studio** / **Magnitude**.
Этап 0 (аналитическая записка + методология + эталонные замеры) — решения S1–S10 утверждены,
скрипты готовы, smoke пройден; эталонные замеры 35B ждут RAM-окна.

## 2. Состояние на 2026-12-20 ~03:15

### Модели (`/Users/alexander/models`)

| Модель | Путь / источник | Статус |
|---|---|---|
| Qwen3-1.7B-4bit MLX (mlx-community, CI) | `Qwen3-1.7B-4bit/` | ✅ на диске, отпечаток сверен с HF API |
| Qwen3-1.7B GGUF UD-Q4_K_XL (unsloth, CI) | `Qwen3-1.7B-GGUF/Qwen3-1.7B-UD-Q4_K_XL.gguf` (1 132 952 128 B) | ✅ на диске |
| Qwen4-35B-A3B-MLX-4bit (unsloth, основной) | `Qwen4-35B-A3B-MLX-4bit/` | ⏳ загрузка: 19/25 файлов сверено (03:07), ~16 ГБ partial, ETA 1–1.5 ч; watcher-задача `bg-j5ku2jnr` |
| Qwen3-30B-A3B-4bit MLX (MoE-стенд, этап 3) | `Qwen3-30B-A3B-4bit/` | ⏳ загрузка (hf download в фоне) |
| Qwen4-35B-A3B-GGUF UD-Q4_K_XL | HF-кэш (snapshot 252c8a4e…) | ✅ на диске, обслуживается Студией |
| ~~lmstudio-community конверсия~~ | удалена пользователем 20.12 | S1 → вариант A (unsloth-загрузка) |

### Серверы и фоновые процессы (⚠️ умирают при рестарте Студии!)

- **Unsloth Studio**: llama-server (Qwen4-35B GGUF, product-профиль: ctx 256K, parallel 4,
  spec-default, reasoning on, mmproj) — порт **динамический** (был 51733 → стал 55594).
  Определять: `ps aux | grep llama-server` → флаг `--port`. API-ключ генерируется студией;
  рабочий ключ проверен (HTTP 200) 20.12 ~02:30 — выдан пользователем в чате, в репозиторий
  и файлы не записывать; при необходимости переспросить у пользователя.
  **Студию не выключать — пользователь в ней работает.**
- **Свой clean-инстанс** llama-server × Qwen3-1.7B GGUF: порт 51735, bg-задача `bg-9sc8bwjj`.
- **Magnitude 0.3.33** headless: bg-задача `bg-cxjg468r`, API `http://127.0.0.1:10100/inference/v1`
  (localhost — без ключа; Anthropic-совместимый — `/inference/anthropic`). Модель НЕ загружена
  (нужно RAM-окно). ⚠️ CLI из agent-shell только с префиксом `HOME=/Users/alexander`
  (иначе store уезжает в sandbox). Загрузка модели: `magnitude models load <model-id>`;
  id Qwen4-35B GGUF: `hf:unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`.
- **Watcher загрузки 35B MLX**: `bg-j5ku2jnr` (сверяет 25 файлов с HF API по размерам;
  по завершении: 25/25 → закрыть S1 → записка v1.3).

### git (repo `/Users/alexander/my_hurness`)

`bec9158` (этап 0: записка + каркас) → `3e16d1b` (v1.1: CI-пара + скрипты) → `a42aeee` (v1.2: smoke + фиксы).
Скрипты: `scripts/bench/bench_runner.py`, `scripts/bench/run_reference_instance.sh`.
Артефакты бенчей: `reports/` (в gitignore).

## 3. Ключевые факты (не выводить заново)

- **Magnitude — только Qwen4 из нашего стека.** Семейства 0.3.33: qwen35/qwen35moe/qwen4exp,
  gemma4, lfm2/3, nemotron_h_moe, muse-glimmer, inkling2, deepseek41, glm5-next, ergo.
  **qwen3 НЕ поддерживается** («No kernels for the qwen3 architecture») → 1.7B и 30B-A3B
  через Magnitude не запускаются; Magnitude валидирует только строку матрицы
  «Magnitude × GGUF (35B)». Их прогноз для Qwen4-35B UD-Q4_K_XL на M2 Max: **~75 tok/s, ctx 1M**
  (сверить с нашим замером студии 35–45 t/s).
- **bench_runner.py** (проверен, 2 бага исправлены в a42aeee): (1) считает любой delta-текст
  (`content` ИЛИ `reasoning_content`) — иначе thinking-модели ломают TTFT/decode;
  (2) флаг `--no-think` (префикс `/no_think`). tokens — из `usage.completion_tokens`
  (stream_options include_usage). Батчи: слоты сервера могут быть последовательны
  (parallel 1) — wall time растёт линейно, это не баг раннера.
- **Smoke 1.7B GGUF (clean, порт 51735)**: TTFT p50 = 0.10 с, decode = 133.25 t/s,
  tps_total = 121.38; batch-4 agg = 130.61 t/s; ошибок 0; загрузка модели ~1.2 с.
  Артефакты: `reports/stage0_bench_llama-cpp-1.7b-smoke*_*.json` + таблица.
- **Профили (записка §3.1, утверждено)**: clean = свой llama-server (бинарник студии),
  `-c 32768 --parallel 1 --flash-attn on -ngl -1 --kv-unified --jinja --metrics`
  (БЕЗ spec/reasoning/mmproj); product = живой инстанс Студии (ctx 256K, parallel 4,
  `--spec-default --reasoning on --mmproj --ctx-checkpoints 19`).
- **Правила замеров**: 3 повтора, медиана; cold prefix cache (nonce в промпте);
  правило 3 — два движка на 35B одновременно запрещены; правило 5 — «окно тишины»
  (пользователь не генерирует через студию во время прогона); машина: M2 Max 96 ГБ,
  Студия держит ~46.5 ГБ → для 35B нужно окно ~46 ГБ.
- **Машина**: Apple M2 Max, 96 ГБ RAM, батарея 80% (AC). Python 3.15 (homebrew).

## 4. Открытые вопросы (к пользователю)

1. **Q1(b)**: есть ли в UI Студии выгрузка/переключение модели из памяти БЕЗ выхода из
   приложения? Отвечает за схему 35B-окна: «eject → мои прогоны → возврат» или окно с
   закрытым приложением.
2. Когда возможно **«окно тишины»** для product-прогона 35B через студию?
3. (мелочь) Magnitude serve и 1.7B-инстанс на 51735 оставлены работать — снести или оставить?

## 5. Следующие шаги (по порядку)

1. **Watcher 35B MLX** → дождаться 25/25 → полная верификация размеров с HF API →
   S1 закрыть (записка v1.3) → commit. (Если Студия рестартнулась — watcher умер,
   перезапустить: сверка os.path.getsize с API HF repo, 25 файлов.)
2. **Перед 35B clean-прогоном**: сверить ctx/parallel-паритет с матрицей §3.1
   (product = ctx 256K; clean-дефолт runbook = 32K — для сравнимости, вероятно, нужен
   256K: KV ~26 ГБ влезет в окно с выгруженной Студией; проверить по §3.1).
   Команда: `GGUF=<35B gguf> PORT=<свободный> CTX=<...> bash scripts/bench/run_reference_instance.sh`
   + `bench_runner.py` (profile-label clean, engine-label unsloth-clean).
3. **Magnitude × 35B GGUF** (в том же окне): `HOME=/Users/alexander magnitude models load <id>`
   → bench_runner через `--url http://127.0.0.1:10100/inference/v1` (clean-профиль по §3.1/§3.2;
   POST без загруженной модели зависает — перепроверить после load).
4. **Product × 35B через студию** (окно тишины): определить порт (`ps`), ключ у пользователя,
   model-id `unsloth/Qwen4-35B-A3B-GGUF` → bench_runner (profile-label product).
5. Заполнить матрицу §3.1 (таблица эталонных замеров) → записка с результатами →
   утверждение пользователем → **этап 1** (SwiftPM-каркас, M1: сервер + токен-сервер…).

## 6. Рецепт «продолжить в новом чате»

1. Прочитать: `my_hurness.md` (v1.2) + этот файл.
2. Проверить фоновые задачи (`background_task status`): `bg-j5ku2jnr` (watcher 35B),
   `bg-cxjg468r` (magnitude serve), `bg-9sc8bwjj` (1.7B clean-инстанс).
   Если Студия рестартнулась — все три мертвы: перезапустить (Magnitude только с
   `HOME=/Users/alexander`; порт студии определить заново через ps).
3. Проверить загрузки: `ls /Users/alexander/models/Qwen4-35B-A3B-MLX-4bit/` (25 файлов,
   нет `*.incomplete`) и `.../Qwen3-30B-A3B-4bit/`.
4. Ключ студии: попросить у пользователя (в файлы и репозиторий не записывать).
