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
