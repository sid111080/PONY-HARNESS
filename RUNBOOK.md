# RUNBOOK — запуск и остановка oMLX + harness

## Запуск сервера (ТОЛЬКО вручную, по явной команде)
Автозапуск запрещён (перегрев MacBook; plist отключён: `bench/com.omlx.server.plist.disabled`).

**Простая команда — скрипт `bin/omlx-serve` (глобально `omlx-serve`):**
```bash
omlx-serve           # запуск: порт 8125, лог bench/omlx_srv.log, проверенный пресет внутри
omlx-serve status    # жив ли + какие модели загружены/прогреты
omlx-serve stop      # остановка + проверка CLEAN
omlx-serve -p 8126   # другой порт
```
В скрипте зашит пресет: корневой `--model-dir ~/models` (35B+2B), `--memory-guard off`,
SSD-кэш `~/omlx-cache`; повторный запуск при занятом порту отклоняется (защита от «двойной
вставки»). Переопределение через переменные: `OMLX`, `MODEL_DIR`, `SSD_CACHE`, `LOG`, `PORT`.

**Низкоуровневая команда (для отладки / если скрипт сломан):**
```bash
/Users/alexander/.venvs-omlx/bin/omlx serve \
  --model-dir /Users/alexander/models \
  --host 127.0.0.1 --port 8125 \
  --memory-guard off \
  --paged-ssd-cache-dir /Users/alexander/omlx-cache \
  > /Users/alexander/my_hurness/bench/omlx_srv.log 2>&1 &
```

**Однострочник для вставки в терминал** (многострочная версия ломается при копировании —
теряются `\`-переносы: `unrecognized arguments` + `command not found: --host`):
```bash
~/.venvs-omlx/bin/omlx serve --model-dir /Users/alexander/models --host 127.0.0.1 --port 8125 --memory-guard off --paged-ssd-cache-dir /Users/alexander/omlx-cache > /Users/alexander/my_hurness/bench/omlx_srv.log 2>&1 &
```

`--model-dir` — **корень** каталога моделей (с 24.12): сервер обнаруживает 35B + Qwen3.5-2B
(субагент). Дефолтная модель харнесса
закреплена в `harness/config.json` (`default_model`) — иначе список oMLX открывает 2B
и голый `ask` попадёт в неё.

Готовность (порт отвечает за секунды; модель грузится лениво при первом запросе):
```bash
curl -s http://127.0.0.1:8125/v1/models | python3 -m json.tool | head
```

## Работа
> Зависимости (fastapi/uvicorn) живут в `.venv-harness/` проекта; глобальная обёртка
> `harness <cmd>` уже использует её. Голый `python3` после brew-апгрейда может их
> не иметь (инцидент 27.12: python 3.14→3.15 снёс site-packages) — тогда
> `.venv-harness/bin/python -m harness.cli …` или `harness …`.

```bash
cd /Users/alexander/my_hurness/harness
python3 -m harness.cli doctor                 # диагностика окружения (конфиг, бэкенды, загруженные модели, кэш, память, диск)
python3 -m harness.cli models                 # статус бэкендов и моделей
python3 -m harness.cli ask "задача" --tools --no-think --verbose   # разовый агентный прогон
python3 -m harness.cli chat --session имя --yes                    # интерактивный REPL с сессией
python3 -m harness.cli bench -n 3             #скоростной замер бэкенда (gen t/s, TTFT)
python3 -m harness.cli ask "задача" --role router            # роутерный пресет: 2B, max_tokens=128, temp 0, no-think
#                                              ^ пресеты — config.json → roles; явные --model/--max-tokens/--temperature
#                                                переопределяют значения роли (ask/chat/bench поддерживают --role)
python3 -m harness.cli eval --models Qwen4-35B-A3B-MLX-4bit --out ../bench/EVAL_QUANT_X.md
#                                              ^ eval КАЧЕСТВА: строго ОДНА модель за прогон!
```
Замеры в стрим-режиме не отдают метрики — для t/s использовать `--no-stream --verbose` или `bench`.

### Авто-роутинг 2B/35B (FINDINGS §18)
```bash
python3 -m harness.cli ask "задача" --auto-route         # разовый: классификация → LIGHT на 2B, HEAVY на 35B
python3 -m harness.cli chat --auto-route --session x     # REPL: классификация каждого сообщения
```
- Двухуровневый классификатор: rule-префильтр кодовых маркеров (0 с, детерминированно) → модель 2B (max_tokens=8, temp 0, no-think): 0.04–0.12 с на прогретой, первый вызов включает прогрев 2B (~4–12 с).
- Приоритет: `--tools`, явные `--model/--role/--backend` > `--auto-route`/`--no-auto-route` > `auto_route.enabled` в конфиге.
- Ошибка классификатора → fail-safe на дефолтную модель (35B). Решение печатается в stderr: `[auto-route: LIGHT → ...]`.
- Конфиг: `config.json → auto_route` (enabled, light_model, max_tokens, temperature).

## Остановка (СРАЗУ после прогона)
```bash
omlx-serve stop    # pkill + проверка, что порт свободен; должно напечатать CLEAN
# низкоуровнево: pkill -f "omlx serve" || pkill -f omlx-server; sleep 2; pgrep -fl omlx-server || echo CLEAN
```
В этом чате сервер может висеть фоновой задачей — останавливать через инструмент остановки задач,
затем проверить `pgrep`. Память: `vm_stat | head -4` (свободно должно вернуться к ~55–60 GB).

## Правила (обязательны)
1. **Одна 35B-модель в памяти за раз.** Две → трэшинг ~39 мин, перегрев, деградация ответов
   (обрезки/неверные ответы; FINDINGS §11). Не гонять eval двух моделей в одном прогоне.
2. Гасить сервер сразу после задачи; не оставлять висеть на ночь.
3. Странные/обрезанные ответы → перезапустить сервер начисто (свежий процесс, одна модель).
4. Порт занят (`Address already in use`) → `pkill -f omlx-server`, подождать 2 с, запустить заново.
5. **Параллельная генерация 35B с малой моделью допустима, но платная**: пока 2B генерит, 35B
   даёт 40.7 t/s (вместо ~89). 9B (удалена 24.12) роняла 35B до 25.6 t/s (−68%) — если тяжёлый
   субагент снова понадобится, его задачи только в простой между ходами (FINDINGS §16).

## Если нужно другое
- Модели (корневой `--model-dir`): основная `Qwen4-35B-A3B-MLX-4bit` (дефолт и победитель A/B;
  oQ4e-mtp удалена 24.12 — качество вничью 28/31, но медленнее на 18% и больше в RAM; FINDINGS §11);
  субагент `Qwen3.5-2B-MLX-4bit` (`--model Qwen3.5-2B-MLX-4bit`, 183 t/s соло, роутинг/фон).
  9B удалена 24.12 после замеров (FINDINGS §16).
- llama.cpp-фолбэк: адаптер технически есть (`--backend llamacpp`), но для Qwen4-35B путь
  **закрыт по замерам** (в 1.35–2.3× медленнее oMLX; DFlash2/n-gram отменены — FINDINGS §15).
