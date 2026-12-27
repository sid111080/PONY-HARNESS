#!/usr/bin/env python3
"""A/B-бенч: скорость декода Qwen4-35B-A3B-MLX-4bit — Lightning MTP вкл/выкл.

Сервер должен быть уже запущен (SERVE_PRESET, :8125). Модель грузится лениво
на первом запросе. Методика: warmup (короткая генерация — грузит модель и
прогревает prefill), затем N замеров с фиксированным промптом, temp=0,
enable_thinking=False (условия как в eval 22.12). В usage oMLX отдаёт
generation_tokens_per_second — это и есть чистая decode-скорость.

Использование: python3 mtp_ab.py <label> [--runs 3] [--tokens 256]
Результат: консоль + bench/eval_raw/mtp_ab_<label>.json
"""
import argparse, json, statistics, time, urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8125/v1/chat/completions"
MODEL = "Qwen4-35B-A3B-MLX-4bit"
P = ("Write a detailed step-by-step explanation of how mixture-of-experts "
     "routing works in modern LLMs. Cover expert selection, load balancing, "
     "and capacity factors.")


def call(max_tokens, model=MODEL):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": P}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        resp = json.loads(r.read())
    wall = time.time() - t0
    u = resp.get("usage") or {}
    det = u.get("prompt_tokens_details") or {}
    comp = u.get("completion_tokens")
    gen_tps = u.get("generation_tokens_per_second")
    gen_dur = u.get("generation_duration")
    if gen_tps is None and gen_dur and comp:
        gen_tps = comp / gen_dur
    if gen_tps is None and comp:
        ttft = u.get("time_to_first_token") or 0.0
        gen_tps = comp / max(wall - ttft, 0.05)
    return {"wall": round(wall, 2), "comp": comp, "gen_tps": gen_tps,
            "prefill_tps": u.get("prompt_tokens_per_second"),
            "ttft": u.get("time_to_first_token"),
            "cached": det.get("cached_tokens", u.get("cached_tokens")),
            "load_s": u.get("model_load_duration")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()

    print(f"[{a.label}] warmup (загрузка модели + прогрев prefill)...")
    w = call(24, a.model)
    print(f"  warmup: wall={w['wall']}s load={w['load_s']} comp={w['comp']}")

    rows = []
    for i in range(1, a.runs + 1):
        r = call(a.tokens, a.model)
        rows.append(r)
        g = f"{r['gen_tps']:.1f}" if r["gen_tps"] else "?"
        p = f"{r['prefill_tps']:.0f}" if r["prefill_tps"] else "?"
        c = r["cached"] if r["cached"] is not None else "?"
        print(f"  run {i}: comp={r['comp']} gen={g} t/s prefill={p} t/s "
              f"ttft={r['ttft']} cached={c} wall={r['wall']}s")

    tps = [r["gen_tps"] for r in rows if r["gen_tps"]]
    med = statistics.median(tps) if tps else float("nan")
    print(f"[{a.label}] MEDIAN gen: {med:.1f} t/s  (runs: {[round(t, 1) for t in tps]})")

    out = Path(__file__).parent / "eval_raw" / f"mtp_ab_{a.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"label": a.label, "model": a.model, "tokens": a.tokens,
                               "temp": 0.0, "runs": rows, "median_gen_tps": med},
                              indent=1, ensure_ascii=False))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
