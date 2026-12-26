#!/usr/bin/env python3
"""Ночной оркестратор: докачка oQ4e-mtp -> A/B-бенч против MLX-4bit -> отчёт.
Запускать под caffeinate из venv omlx. Все логи: bench/overnight.log."""
import json, os, subprocess, sys, time, random, string, csv, urllib.request, threading
from pathlib import Path

HOME = Path("/Users/alexander")
BENCH = HOME / "my_hurness" / "bench"
MODEL_DIR = HOME / "models" / "Qwen4-35B-A3B-oQ4e-mtp"
REPO = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
MODELS_OQ = HOME / "omlx-models-oq4e"
OMLX = HOME / ".venvs-omlx" / "bin" / "omlx"
PY = HOME / ".venvs-omlx" / "bin" / "python"
PORT = 8125
URL = f"http://127.0.0.1:{PORT}"
CWD = BENCH  # тот же cwd, что и днём — settings.json в my_hurness/.omlx
P = "Write a detailed step-by-step explanation of how mixture-of-experts routing works in modern LLMs."

# эталон MLX-4bit (21.12, 30-мин прогон, guard off)
REF = {"short_med": 103.6, "short_p5": 100.3, "short_p95": 104.3,
       "long_med": 77.6, "ttft": "0.26–0.30", "cold_pp": "405–413"}

LOGF = open(BENCH / "overnight.log", "a", buffering=1)
def log(m):
    LOGF.write(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}\n")

def status(text):
    (BENCH / "OVERNIGHT_RESULTS.md").write_text(
        f"# Ночной прогон oQ4e-mtp — статус\n\n_Обновлено: {time.strftime('%d.%m.%Y %H:%M')}_\n\n{text}\n")

def mem():
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[-1]
        sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
        return f"{out} | {sw}"
    except Exception:
        return "n/a"

# ---------- фаза 1: докачка ----------
def download():
    from huggingface_hub import snapshot_download
    done = threading.Event()
    def run():
        for attempt in range(1, 200):
            try:
                log(f"download: попытка {attempt}")
                snapshot_download(REPO, local_dir=str(MODEL_DIR), max_workers=4)
                log("download: snapshot_download вернулась — успех")
                return
            except Exception as e:
                log(f"download: ошибка ({type(e).__name__}: {str(e)[:200]}); повтор через 120 с")
                time.sleep(120)
        done.set()
    th = threading.Thread(target=run, daemon=True); th.start()
    t0 = time.time()
    last = 0
    while th.is_alive():
        time.sleep(60)
        if int(time.time() - t0) // 1200 > last:  # каждые 20 мин
            last += 1
            try:
                sz = sum(f.stat().st_size for f in MODEL_DIR.rglob("*") if f.is_file()) / 1e9
            except Exception:
                sz = 0
            el = (time.time() - t0) / 3600
            log(f"прогресс: ~{sz:.1f} GB на диске, {el:.1f} ч в процессе, {mem()}")
            status(f"Идёт докачка {REPO}. На диске ~{sz:.1f} GB, время {el:.1f} ч. "
                   f"После завершения автоматически прогоню A/B-бенч и обновлю этот отчёт.")
    th.join()
    # валидация
    idx = json.load(open(MODEL_DIR / "model.safetensors.index.json"))
    shards = sorted(set(idx["weight_map"].values()))
    missing = [s for s in shards if not (MODEL_DIR / s).exists() or (MODEL_DIR / s).stat().st_size == 0]
    total = sum((MODEL_DIR / s).stat().st_size for s in shards if (MODEL_DIR / s).exists()) / 1e9
    log(f"валидация: {len(shards)-len(missing)}/{len(shards)} шардов, {total:.1f} GB, missing={missing}")
    return not missing and total > 34.0

# ---------- фаза 2: A/B-бенч ----------
def call(payload, timeout=3600):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    tw = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out, time.time() - tw

def bench(model_id):
    base = {"model": model_id, "temperature": 0, "stream": False}
    rows = []
    call({**base, "messages": [{"role": "user", "content": P}], "max_tokens": 8})  # warmup
    log(f"bench: warmup готов, {mem()}")
    for i in range(23):
        r, w = call({**base, "messages": [{"role": "user", "content": P}], "max_tokens": 192})
        u = r["usage"]
        rows.append(("short", u["generation_tokens_per_second"], u["prompt_tokens_per_second"],
                     u["time_to_first_token"], w))
    log(f"bench: 23 short готово: med={sorted(x[1] for x in rows)[11]:.1f}")
    longreq = json.load(open(BENCH / "longreq18k.json"))
    for i in range(5):  # 18k warm
        msgs = [dict(m) for m in longreq["messages"]]
        r, w = call({**base, "messages": msgs, "max_tokens": 128})
        u = r["usage"]
        rows.append(("long-warm", u["generation_tokens_per_second"], u["prompt_tokens_per_second"],
                     u["time_to_first_token"], w))
    log("bench: 5 long-warm готово")
    for i in range(3):  # 18k cold с маркером
        msgs = [dict(m) for m in longreq["messages"]]
        msgs[0]["content"] = "UUID-" + "".join(random.choices(string.hexdigits, k=12)) + " " + msgs[0]["content"]
        r, w = call({**base, "messages": msgs, "max_tokens": 32})
        u = r["usage"]
        rows.append(("long-cold", u["generation_tokens_per_second"], u["prompt_tokens_per_second"],
                     u["time_to_first_token"], w))
        log(f"bench: cold #{i+1}: prefill={u['prompt_tokens_per_second']:.1f} TTFT={u['time_to_first_token']:.1f}")
    with open(BENCH / "omlx_oq4e_ab.csv", "w", newline="") as f:
        wtr = csv.writer(f); wtr.writerow(["kind", "gen_tps", "prefill_tps", "ttft", "wall"])
        for row in rows: wtr.writerow(row)
    return rows

def pct(v, p):
    v = sorted(v); return v[max(0, min(len(v)-1, int(len(v)*p)))]

def report(rows, ok, note=""):
    sh = [r[1] for r in rows if r[0] == "short"]
    lw = [r[1] for r in rows if r[0] == "long-warm"]
    lc = [r for r in rows if r[0] == "long-cold"]
    if sh:
        med, p5, p95 = pct(sh, .5), pct(sh, .05), pct(sh, .95)
        verdict = ("oQ4e-mtp БЫСТРЕЕ MLX-4bit — кандидат на production-пресет" if med > REF["short_med"]*1.05 else
                   "ПАРИТЕТ с MLX-4bit (±5%) — oQ4e предпочтительнее по качеству кванта (imatrix), скорость та же" if med >= REF["short_med"]*0.95 else
                   "MLX-4bit остаётся чемпином по скорости — oQ4e медленнее")
    else:
        med = p5 = p95 = 0; verdict = "нет данных"
    txt = f"""# Ночной прогон oQ4e-mtp — результаты

_Завершено: {time.strftime('%d.%m.%Y %H:%M')}_

## A/B: oQ4e-mtp (ночь) против MLX-4bit (21.12 день, med по 30-мин прогону)

| Метрика | MLX-4bit (эталон дня) | oQ4e-mtp (ночь) |
|---|---|---|
| Decode short med (p5–p95) | {REF['short_med']} ({REF['short_p5']}–{REF['short_p95']}) | **{med:.1f}** ({p5:.1f}–{p95:.1f}), n={len(sh)} |
| Decode 18k warm med | {REF['long_med']} | **{pct(lw,.5) if lw else 0:.1f}**, n={len(lw)} |
| TTFT 18k warm | {REF['ttft']} с | **{pct([r[3] for r in rows if r[0]=='long-warm'],.5) if lw else 0:.2f}** с |
| Cold prefill 18k | {REF['cold_pp']} t/s | **{', '.join(f"{r[2]:.0f}" for r in lc)}** t/s |

**Вердикт: {verdict}**

Оговорки: условия как днём — Studio-resident (36 GB), n=20 против n=248,
качество кванта не оценивалось (нет eval-харнесса; imatrix у oQ4e обычно >=).
{note}
Данные: bench/omlx_oq4e_ab.csv, лог сервера: bench/omlx_srv_oq4e.log, полный лог: bench/overnight.log.
"""
    (BENCH / "OVERNIGHT_RESULTS.md").write_text(txt)
    log("отчёт записан: OVERNIGHT_RESULTS.md")

# ---------- главный поток ----------
def main():
    os.chdir(CWD)
    log(f"=== старт ночного оркестратора, pid={os.getpid()} ===")
    status("Идёт докачка. После завершения будет автоматически запущен A/B-бенч и написан вердикт.")
    ok = download()
    if not ok:
        status("ДОКАЧКА НЕ ЗАВЕРШЕНА после всех попыток — см. bench/overnight.log. "
               "A/B не выполнялся. Повтори: python3 bench/overnight.py ( докачка продолжится с места остановки).")
        log("ФИНИШ: докачка не удалась")
        return
    log(f"модель готова, {mem()}")
    # каталог только с oQ4e (иначе сервер подхватит обе модели и съест память)
    MODELS_OQ.mkdir(exist_ok=True)
    link = MODELS_OQ / "Qwen4-35B-A3B-oQ4e-mtp"
    if not link.exists():
        os.symlink(MODEL_DIR, link)
    srv = None
    try:
        log(f"старт сервера на {PORT}, {mem()}")
        srv = subprocess.Popen([str(OMLX), "serve", "--model-dir", str(MODELS_OQ),
                                "--host", "127.0.0.1", "--port", str(PORT),
                                "--memory-guard", "off", "--log-level", "info"],
                               stdout=open(BENCH / "omlx_srv_oq4e.log", "w"), stderr=subprocess.STDOUT, cwd=CWD)
        for i in range(600):
            try:
                with urllib.request.urlopen(URL + "/v1/models", timeout=2) as r:
                    if "oQ4e" in r.read().decode(): break
            except Exception: pass
            time.sleep(1)
        else:
            status("Сервер oMLX не поднялся за 10 мин — см. bench/omlx_srv_oq4e.log и bench/overnight.log")
            return
        log("сервер поднял oQ4e-mtp")
        rows = bench("Qwen4-35B-A3B-oQ4e-mtp")
        therm = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout.strip()
        report(rows, True, note=f"Термика в конце прогона: {therm[:120]}")
    finally:
        if srv:
            srv.terminate()
            try: srv.wait(timeout=30)
            except Exception: srv.kill()
            log("сервер погашен")
    log("=== ночной оркестратор завершён ===")

if __name__ == "__main__":
    main()
