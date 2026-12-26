# Ночной прогон oQ4e-mtp — результаты

_Завершено: 22.12.2026 01:00_

## A/B: oQ4e-mtp (ночь) против MLX-4bit (21.12 день, med по 30-мин прогону)

| Метрика | MLX-4bit (эталон дня) | oQ4e-mtp (ночь) |
|---|---|---|
| Decode short med (p5–p95) | 103.6 (100.3–104.3) | **85.1** (82.1–102.7), n=23 |
| Decode 18k warm med | 77.6 | **73.0**, n=5 |
| TTFT 18k warm | 0.26–0.30 с | **0.19** с |
| Cold prefill 18k | 405–413 t/s | **401, 395, 386** t/s |

**Вердикт: MLX-4bit остаётся чемпином по скорости — oQ4e медленнее**

Оговорки: условия как днём — Studio-resident (36 GB), n=20 против n=248,
качество кванта не оценивалось (нет eval-харнесса; imatrix у oQ4e обычно >=).
Термика в конце прогона: Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power
Данные: bench/omlx_oq4e_ab.csv, лог сервера: bench/omlx_srv_oq4e.log, полный лог: bench/overnight.log.
