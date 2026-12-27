#!/usr/bin/env python3
"""Оркестратор A/B/C: oQ4e-mtp (MTP on -> бенч -> off -> бенч) + MLX-4bit (MTP on).

Правила (FINDINGS §11): одна 35B-модель в памяти за прогон, свежий сервер на раунд.
Studio GGUF остаётся в RAM (решение пользователя 27.12) — раннер следит за swap
и abort при трэшинге (>1500 МБ used).
"""
import json, os, re, shutil, signal, subprocess, sys, time, urllib.request
from pathlib import Path

HOME = "/Users/alexander"
SETTINGS = Path(HOME) / ".omlx" / "model_settings.json"
BACKUP = SETTINGS.with_name("model_settings.json.bak-mtp-ab")
LOG = Path("/Users/alexander/my_hurness/bench/omlx_mtp_ab.log")
OQ4E = "Qwen4-35B-A3B-oQ4e-mtp"
MLX4 = "Qwen4-35B-A3B-MLX-4bit"
BENCH = Path("/Users/alexander/my_hurness/bench/mtp_ab.py")
SERVE = [f"{HOME}/.venvs-omlx/bin/omlx", "serve", "--model-dir", f"{HOME}/models",
         "--host", "127.0.0.1", "--port", "8125", "--memory-guard", "off",
         "--paged-ssd-cache-dir", f"{HOME}/omlx-cache"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def port_pids(port=8125):
    out = subprocess.run(["lsof", "-ti", f":{port}"],
                         capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def api_ready(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8125/v1/models", timeout=3) as r:
                r.read()
            return True
        except Exception:
            time.sleep(1)
    return False


def start_server(round_name):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["HOME"] = HOME  # oMLX резолвит .omlx (settings) по $HOME — как в omlxctl
    with open(LOG, "a") as fh:
        fh.write(f"\n=== ROUND {round_name} start {time.strftime('%F %T')} ===\n")
        proc = subprocess.Popen(SERVE, stdout=fh, stderr=fh, stdin=subprocess.DEVNULL,
                                start_new_session=True, cwd=HOME, env=env)
    if not api_ready():
        raise RuntimeError(f"сервер не поднялся (раунд {round_name})")
    log(f"сервер поднялся (pid {proc.pid})")
    return proc


def stop_server():
    for pid in port_pids():
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    t0 = time.time()
    while time.time() - t0 < 45:
        if not port_pids():
            log("сервер остановлен")
            return
        time.sleep(1)
    raise RuntimeError("сервер не остановился за 45с")


def set_mtp(model, enabled):
    d = json.loads(SETTINGS.read_text())
    before = d["models"].get(model, {}).get("mtp_enabled")
    d["models"].setdefault(model, {})["mtp_enabled"] = enabled
    SETTINGS.write_text(json.dumps(d, indent=2, ensure_ascii=False))
    log(f"settings[{model}]: mtp_enabled {before} -> {enabled}")


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                         capture_output=True, text=True).stdout
    m = re.search(r"used\s*=\s*([\d.,]+)\s*M", out)
    if m:
        return float(m.group(1).replace(",", "."))
    return 0.0


def mem_snapshot(tag, retries=3, delay=20):
    """Снимок памяти; при free<35% ждёт реклейма macOS (до retries раз)."""
    for i in range(retries + 1):
        used = swap_used_mb()
        mp = subprocess.run(["memory_pressure"], capture_output=True,
                            text=True).stdout.strip().splitlines()[-1]
        log(f"MEM[{tag}]: {mp.strip()} | swap used={used:.0f} MB")
        if used > 4000:
            raise RuntimeError(f"swap {used:.0f} MB > 4000 MB — риск трэшинга, abort")
        mfree = re.search(r"free percentage:\s*(\d+)", mp)
        if not mfree or int(mfree.group(1)) >= 35:
            return
        if i < retries:
            log(f"  free {mfree.group(1)}% < 35% — жду {delay}с реклейма "
                f"macOS ({i + 1}/{retries})")
            time.sleep(delay)
    raise RuntimeError("memory free < 35% после всех retry — abort")


def round_log_stats(round_name):
    txt = LOG.read_text(errors="ignore")
    seg = txt.split(f"=== ROUND {round_name} start")[-1]
    nxt = seg.find("=== ROUND", 10)
    if nxt > 0:
        seg = seg[:nxt]
    enabled = "Lightning MTP enabled" in seg
    spec = [l for l in seg.splitlines() if "MTP[" in l and "tok/cycle" in l]
    log(f"LOG[{round_name}]: MTP-enabled={enabled}; "
        f"spec={spec[-1][:220] if spec else 'нет статистики'}")


def bench(label, model, runs=3):
    log(f"бенч [{label}] (model={model}, warmup + {runs}×256 токенов)...")
    r = subprocess.run([sys.executable, str(BENCH), label, "--model", model,
                        "--runs", str(runs), "--tokens", "256"],
                       capture_output=True, text=True)
    print(r.stdout, flush=True)
    if r.returncode != 0:
        print(r.stderr[-2000:], file=sys.stderr, flush=True)
        raise RuntimeError(f"бенч {label} упал")


def main():
    if port_pids():
        raise SystemExit("порт 8125 занят — освободи вручную")
    shutil.copy2(SETTINGS, BACKUP)
    log(f"бэкап сеттингов: {BACKUP}")
    d = json.loads(SETTINGS.read_text())
    assert d["models"][OQ4E].get("mtp_enabled") is True, \
        "ожидал u oQ4e mtp_enabled=true в начале"
    assert d["models"][MLX4].get("mtp_enabled") is True, \
        "ожидал u MLX-4bit mtp_enabled=true в начале"
    try:
        mem_snapshot("start")

        on_json = BENCH.parent / "eval_raw" / "mtp_ab_oq4e_mtp_on.json"
        if on_json.exists():
            log(f"раунд A уже замерен ({on_json.name}) — пропускаю")
        else:
            start_server("A-oq4e-mtp-on")
            bench("oq4e_mtp_on", OQ4E)
            round_log_stats("A-oq4e-mtp-on")
            stop_server()
        mem_snapshot("after-A")

        set_mtp(OQ4E, False)
        start_server("B-oq4e-mtp-off")
        bench("oq4e_mtp_off", OQ4E)
        round_log_stats("B-oq4e-mtp-off")
        stop_server()
        mem_snapshot("after-B")

        start_server("C-mlx4-mtp-on")
        bench("mlx4_mtp_on", MLX4)
        round_log_stats("C-mlx4-mtp-on")
        stop_server()
        mem_snapshot("after-C")
    finally:
        set_mtp(OQ4E, True)  # вернуть состояние пользователя (MTP был включён)
        log("ГOTO: settings восстановлены (oQ4e mtp_enabled=true)")


if __name__ == "__main__":
    main()
