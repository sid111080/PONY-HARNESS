# scripts/bench/ — контрольные замеры этапа 0

Методика — в [docs/00_stage0_analiticheskaya_zapiska.md](../../docs/00_stage0_analiticheskaya_zapiska.md) §6.

## Цели

1. Замерить референсы на M2 Max 96 ГБ: **SwiftLM** и **vllm-mlx** (токены/сек, TTFT, память);
2. Позже — наш сервер (этап 1+) той же методикой; единый формат отчёта (JSON + Markdown).

## Матрица

Модели × серверы × длины промпта (512 / 2K / 8K / 32K) × режимы (одиночный / batch 8 / 16 параллельных).
Список моделей — в записке §5 (предложение ждёт утверждения).

## Методология (перенята у SwiftLM)

- warm-up + медиана из 3 прогонов;
- уникальный nonce в начале каждого промпта (prompt cache не попадает);
- needle check: кодовое слово в промпте, которое ответ обязан вернуть (speed без quality не засчитываем);
- memory guard: аборт кейса при росте swap > 2 ГБ;
- time-weighted TPS = total_tokens / sum(60/TPS).

## Порядок запуска (после утверждения записки)

```bash
# 1. Референс SwiftLM (сборка из исходников)
git clone --recursive https://github.com/SharpAI/SwiftLM ../ref/SwiftLM
cd ../ref/SwiftLM && ./build.sh

# 2. Референс vllm-mlx (изолированный venv; Python 3.15 из Homebrew может не подойти — берём 3.12/3.13)
python3.12 -m venv ../ref/venv-vllm-mlx && ../ref/venv-vllm-mlx/bin/pip install 'vllm-mlx==0.4.1'

# 3. Модели — в общий каталог (скрипт скачивания появится после утверждения списка)
#    HF-кэш: ~/.cache/huggingface; симлинк или MH-каталог models/

# 4. Прогон матрицы — раннер появится здесь (bench_runner.py); пока используем
#    собственные bench-скрипты референсов (SwiftLM scripts/profiling, vllm-mlx bench-serve)
```

Статус: **не запущено** — ожидается утверждение записки и списка моделей (открытые вопросы №1, №6, №7).
