# PONY HARNESS

<p align="center">
  <img src="pony_harness.jpeg" alt="PONY HARNESS" width="640">
</p>

**PONY HARNESS** — собственный агентный harness для инференса на Apple Silicon:
FastAPI + vanilla/htmx веб-интерфейс поверх [oMLX](https://github.com/jundot/omlx)
(MLX-движок, 35B MoE на MacBook Pro M2 Max 96 GB), CLI-обвязка, бенчмарки и
набор инструментов в духе Unsloth (выбор моделей, управление сервером, агентная
разработка с reasoning-уровнями и настройкой параметров в UI).

Проект начинался как личный «сарафан» для проверки квантов (4-bit vs oQ4e-MTP) и
вырос в самостоятельный harness: маршрутизация 2B/35B, агентный цикл с
инструментами, сессии, компакция контекста и eval.

---

## Возможности

- **Маршрутизация**: лёгкая модель (2B) для роутинга/классификации, тяжёлая (35B)
  для генерации; auto-route переключается по правилу в `harness/config.json`.
- **Агентный цикл**: вызовы инструментов (calculator, search, run_shell и т.д.),
  append-only история, компакция при 80% окна (урок dsh: никогда не начинать
  сессию крупнее окна — клампит до 1 токена).
- **Reasoning-уровни per-model**: off / low / medium / high; доступность зависит
  от модели (Qwen4 — thinking; Qwen3.5-2B — без thinking). Определяется
  автоматически при загрузке модели.
- **Управление сервером**: кнопки запуска/остановки oMLX в UI (только явный
  запуск — правило из RUNBOOK: MacBook не перегревается).
- **Eval**: бенчмарки скорости и качества квантов; результаты в `bench/FINDINGS.md`.
- **Веб-UI**: FastAPI + htmx, одностраничник без сборки; чат со стримингом,
  выбор модели и reasoning-уровня, панель параметров.

## Стек

| Слой | Технологии |
|---|---|
| Бэкенд | Python 3.11+, FastAPI, oMLX (OpenAI-совместимый API, порт 8125) |
| Фронтенд | vanilla JS + htmx, без сборки |
| Инференс | MLX, oMLX 2.10.3 (MTP speculative decoding, paged SSD cache) |
| Модели | Qwen4-35B-A3B-MLX-4bit (основная), Qwen3.5-2B-MLX-4bit (роутинг) |
| Упаковка (план) | `.pkg` / `.dmg` одним кликом, oMLX не бандлим — first-run детект |

## Структура

```
pony_harness/
├── harness/          # ядро: CLI (models/ask/chat/bench/doctor/tools/sessions/eval)
│   ├── config.json   # настройки: auto-route, модели, параметры, компакция
│   └── README.md     # README ядра
├── bench/            # бенчмарки, FINDINGS.md, скрипты замеров
├── bin/              # обёртки (omlx-serve и т.п.)
├── PLAN.md           # план harness 2.0 (фазы 0–3, критерии приёмки)
├── RUNBOOK.md        # запуск/остановка oMLX, правило «только явная команда»
├── SERVER.md         # расположение моделей/логов, порты
├── SUMMARY.md        # сводка проекта
├── my_hurness.md     # ТЗ проекта (v0.5)
└── pony_harness.jpeg
```

## Быстрый старт

```bash
# 1. Поднять сервер oMLX (вручную — см. RUNBOOK.md)
omlx-serve

# 2. Проверить модели
harness models

# 3. Спросить что-нибудь
harness ask "Привет! Как дела?"

# 4. (план, фаза 1) Веб-интерфейс
# uvicorn server.app:app --port 8000 → http://localhost:8000
```

## Результаты замеров скорости (26.12.2026)

Живая приёмка M1: oMLX 2.10.3 · MacBook Pro M2 Max 96 GB · MTP-спецдекодинг · `--memory-guard off`.

**Чат через Web UI (SSE-стриминг, 5 запросов, 14:30–14:34):**

| Время | Модель | Токенов | Сек | **tok/s** | Prompt | TTFT | Finish |
|---|---|---|---|---|---|---|---|
| 14:30:24 | 35B | 8 | 0.48 | **84.1** | 79 | 0.39 с | stop |
| 14:30:58 | 35B | 1497 | 14.31 | **106.5** | 113 | 0.25 с | stop |
| 14:32:35 | 35B | 103 | 2.95 | **93.3** | 1635 | 1.85 с | stop |
| 14:33:31 | 35B | 2048 | 22.28 | **93.5** | 1765 | 0.38 с | length |
| 14:34:27 | 35B | 2048 | 26.89 | **90.3** | 3834 | 4.22 с | length |

**Сводка:**

- **35B (Qwen4-35B-A3B-4bit)**: 84–107 tok/s — в диапазоне эталона (медиана 103.6 t/s, FINDINGS §9);
  MTP accept-rate 70–89%, prefix-cache на всех запросах.
- **2B (Qwen3.5-2B-4bit**, приёмка 14:23): 152–209 tok/s, TTFT 0.09–0.15 с — дёшев для
  роутинга и саммари-движка (2.1 GB resident).
- **Холодная загрузка 35B**: ~12 с (34.7 GB, NVMe ~3 GB/s).
- **Reasoning**: off → 0 скрытых токенов; on → бюджет через top-level `thinking_budget`
  (oMLX игнорирует его внутри `chat_template_kwargs` — FINDINGS §20).
- Тесты harness-сервера: 15/15. Подробности всех замеров: [bench/FINDINGS.md](bench/FINDINGS.md) §20.

## A/B MTP: oQ4e-mtp vs MLX-4bit (27.12.2026)

Чистый 2×2 (модель × MTP): oMLX 0.8.8 · M2 Max 96 GB · фиксированный промпт, temp=0,
256 токенов · median of 5 · свежий сервер на раунд · Studio GGUF в RAM (idle, не мешает).
Проверка утверждений внешнего источника и полная методика: [bench/FINDINGS.md](bench/FINDINGS.md) §21.

| Конфигурация | Median gen, t/s | MTP |
|---|---|---|
| **oQ4e-mtp, MTP on** | **89.1** | accept 77.4%, tok/cycle 2.06 |
| MLX-4bit, MTP on | 77.0 | accept 74.7%, tok/cycle 2.02 |
| oQ4e-mtp, MTP off | 63.7 | — |
| MLX-4bit, MTP off | 64.4 | — |

- **MTP даёт прирост обеим моделям**: oQ4e **+40%** (1.40×), MLX-4bit **+20%** (1.20×).
  Тогглер `mtp_enabled` реально выключает/включает MTP (подтверждено логами).
- **Модели при MTP on ≈ равны**: разница 89.1 vs 77.0 — в пределах межпрогонного
  разброса ±13% (идентичная конфигурация MLX-4bit давала 87.2 и 77.0 t/s).
  «Двукратный выигрыш oQ4e» из источника не подтвердился; утверждения «в MLX-4bit
  нет MTP/vision» — неверны для копии unsloth (76 mtp-тензоров, vision_config).
- **Первый прогон после загрузки модели медленный** (46 t/s против ~89 тёплого)
  — cold cache + swap churn; первый ответ harness'а прогревать.
- Вывод: MTP держать включённым для обеих моделей; oQ4e-mtp (нативная MTP-голова,
  vision+видео, качество 28/31 — ничья) — кандидат на default harness'а,
  MLX-4bit — проверенный фолбэк.

## Планы

Полный план — в [`PLAN.md`](PLAN.md). Кратко:

- **Фаза 1 (M1)**: FastAPI-сервер + чат со стримингом + селектор моделей с
  reasoning-уровнями. CLI остаётся, но сервер — основной интерфейс.
- **Фаза 1 (M2)**: панель параметров (temperature/max_tokens/top_p), тумблер
  auto-route, кнопки сервера, doctor в UI.
- **Фаза 2**: model manager (скачать модель из UI и увидеть в oMLX), компакция
  сессий с `<compacted-summary>`, eval в UI, append-only контракт.
- **Фаза 3**: упаковка `.pkg`/`.dmg` одним кликом; oMLX не бандлим — детектим
  при первом запуске и предлагаем установить (прецедент — brew cask).

## Документация

- [`PLAN.md`](PLAN.md) — план harness 2.0
- [`RUNBOOK.md`](RUNBOOK.md) — запуск/остановка сервера
- [`SERVER.md`](SERVER.md) — расположение моделей и логов
- [`my_hurness.md`](my_hurness.md) — ТЗ (v0.5)
- [`bench/FINDINGS.md`](bench/FINDINGS.md) — результаты замеров и находки

## Железо

MacBook Pro M2 Max, 96 GB unified memory, macOS.

## Лицензия

MIT (планируется).


## Внешний вид интерфейса

![Preview](ph.png)
