#!/usr/bin/env python3
"""Верификационный прогон 2×2: {oQ4e-mtp, MLX-4bit} × {MTP on, off}.

Первый проход (A/B/C) дал путаницу: раунд A был первым-load (холодный кэш,
+1.5 ГБ swap) и мог занизить oQ4e MTP-on. Здесь: тёплый кэш, по 5 прогонов,
модели чередуются (V1 oQ4e-on, V2 MLX4-on, V3 oQ4e-off, V4 MLX4-off),
свежий сервер на каждый раунд, метки v_* — первые результаты не перезаписываются.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_mtp_ab import (BENCH, OQ4E, MLX4, bench, log, mem_snapshot,
                        port_pids, round_log_stats, set_mtp, start_server,
                        stop_server)

ROUNDS = [
    ("V1-oq4e-on",  OQ4E, True,  "v_oq4e_on"),
    ("V2-mlx4-on",  MLX4, True,  "v_mlx4_on"),
    ("V3-oq4e-off", OQ4E, False, "v_oq4e_off"),
    ("V4-mlx4-off", MLX4, False, "v_mlx4_off"),
]


def main():
    if port_pids():
        raise SystemExit("порт 8125 занят")
    try:
        for rnd, model, mtp, label in ROUNDS:
            if (BENCH.parent / "eval_raw" / f"mtp_ab_{label}.json").exists():
                log(f"{rnd} уже замерен — пропускаю")
                continue
            set_mtp(model, mtp)
            mem_snapshot(f"{rnd}-pre")
            start_server(rnd)
            bench(label, model, runs=5)
            round_log_stats(rnd)
            stop_server()
            mem_snapshot(f"{rnd}-post")
            time.sleep(30)  # cooldown: реклейма памяти + остывание
    finally:
        set_mtp(OQ4E, True)
        set_mtp(MLX4, True)
        log("ГOTO: mtp_enabled=true восстановлен для обеих моделей")


if __name__ == "__main__":
    main()
