# Eval качества квантов: MLX-4bit vs oQ4e-mtp

_Запуск: 22.12.2026 17:34; temperature=0; enable_thinking=false; задач на модель: 31._

> ⚠️ **Важно:** этот прогон — **первичный**: он выполнялся при двух 35B-моделях в памяти → oQ4e-mtp
> попал в затыки сервера (ответы 278–1326 с, tps=0; часть ответов деградировала), плюс баг MCQ-чекера
> (брал последнюю букву). Финальные прогоны (22.12 18:4x, чекер v2, одна модель в памяти):
> **MLX-4bit 28/31 (90%) = oQ4e-mtp 28/31 (90%)** — качество вничью, oQ4e-mtp чуть быстрее в декоде
> (med 67.2 vs 59.4 t/s). Отчёты: `EVAL_QUANT_{MLX,OQ4E}_FINAL.*`. Анализ — `bench/FINDINGS.md` §11.

| Категория | MLX-4bit | oQ4e-mtp |
|---|---|---|
| arithmetic | 5/6 | 3/6 |
| code | 6/6 | 4/6 |
| format | 5/5 | 4/5 |
| logic | 5/6 | 3/6 |
| needle | 3/3 | 3/3 |
| russian | 5/5 | 5/5 |
| **ИТОГО** | **29/31** | **22/31** |

## Провалы

- **MLX-4bit / arithmetic-02**: nums=[51] expect=33
- **MLX-4bit / logic-04**: nums=[5] expect=11
- **oQ4e-mtp / arithmetic-01**: nums=[] expect=391
- **oQ4e-mtp / arithmetic-02**: nums=[] expect=33
- **oQ4e-mtp / arithmetic-03**: nums=[] expect=27
- **oQ4e-mtp / code-02**: код упал rc=1: File "/tmp/harness-eval-sandbox/code-02.py", line 1 print(*[i for i in range(2, 31) if all(i % j for
- **oQ4e-mtp / code-06**: got=[1, 2, 3, 4, 5] expect=[1, 4, 9, 16, 25]
- **oQ4e-mtp / logic-02**: got='B' expect=C
- **oQ4e-mtp / logic-04**: nums=[7, 10, 3, 13, 2] expect=11
- **oQ4e-mtp / logic-06**: got='B' expect=C
- **oQ4e-mtp / format-04**: words=10/5
