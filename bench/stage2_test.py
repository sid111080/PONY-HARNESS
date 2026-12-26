#!/usr/bin/env python3
"""Приёмка этапа 2 + хвосты этапа 3.

Этап 2: SSD-префикс-кэш переживает перезапуск сервера (TTFT < 1 с на повторном префиксе).
Этап 3 хвосты: aggregate 4 потока (цель >= 100 t/s) + битовая идентичность жадного вывода MTP.

Запускается на изолированном экземпляре (порт 8126, свой base-path и кэш),
чтобы не трогать основной сервер пользователя на 8125.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

PORT = 8126
BASE = f"http://127.0.0.1:{PORT}/v1"
OMLX = "/Users/alexander/.venvs-omlx/bin/omlx"
MODELDIR = "/Users/alexander/omlx-models"
BASE_PATH = "/tmp/omlx_s2_base"
CACHE_DIR = "/tmp/omlx_s2_cache"
MODEL = "Qwen4-35B-A3B-MLX-4bit"
LOG = "/Users/alexander/my_hurness/bench/stage2_test.log"
NO_THINK = {"enable_thinking": False}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def start_server(tag):
    lf = open(f"/tmp/omlx_s2_{tag}.log", "w")
    p = subprocess.Popen(
        [OMLX, "serve", "--model-dir", MODELDIR, "--host", "127.0.0.1", "--port", str(PORT),
         "--memory-guard", "off", "--base-path", BASE_PATH,
         "--paged-ssd-cache-dir", CACHE_DIR],
        stdout=lf, stderr=subprocess.STDOUT)
    for i in range(150):
        try:
            with urllib.request.urlopen(f"{BASE}/models", timeout=2) as r:
                if b"Qwen4" in r.read():
                    log(f"сервер [{tag}] поднялся за {i}с (pid {p.pid})")
                    return p
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError(f"сервер [{tag}] не поднялся")


def stop_server(p):
    p.terminate()
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
    time.sleep(3)
    log(f"сервер [{p.pid}] остановлен")


def _post(payload, timeout=600):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(f"{BASE}/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def chat_stream(prompt, max_tokens=64):
    """-> (ttft, cached_tokens, gen_tps, content, prompt_tokens)."""
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": max_tokens, "stream": True,
               "stream_options": {"include_usage": True},
               "chat_template_kwargs": NO_THINK}
    t0 = time.time()
    ttft = cached = 0
    gen = 0.0
    content = []
    prompt_tokens = 0
    with _post(payload) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                break
            try:
                out = json.loads(d)
            except Exception:
                continue
            ch = (out.get("choices") or [{}])[0].get("delta", {})
            # TTFT = первый токен контента/reasoning (oMLX шлёт стартовый чанк до prefill — его не считаем)
            if ttft == 0 and (ch.get("content") or ch.get("reasoning_content")):
                ttft = time.time() - t0
            u = out.get("usage")
            if u:
                det = u.get("prompt_tokens_details") or {}
                cached = det.get("cached_tokens", cached)
                gen = u.get("generation_tokens_per_second", gen)
                prompt_tokens = u.get("prompt_tokens", prompt_tokens)
            if ch.get("content"):
                content.append(ch["content"])
    return ttft, cached, gen, "".join(content), prompt_tokens


def chat_once(prompt, max_tokens=128):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": max_tokens, "stream": False,
               "chat_template_kwargs": NO_THINK}
    with _post(payload) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"].get("content") or "", out.get("usage", {})


PARA = ("Prefix caching stores key value pairs so that repeated context windows "
        "skip the prefill phase entirely and the first token arrives much faster. ")


def make_prompt(target_tokens=12000):
    n = (target_tokens * 4) // len(PARA)
    return PARA * n + "\nReply with exactly one word: READY"


def main():
    open(LOG, "w").close()
    log("=== старт теста этапа 2 + хвостов этапа 3 ===")
    results = {}
    long_prompt = make_prompt()

    # --- 1. SSD-кэш: холодный прогон ---
    p = start_server("A")
    try:
        _, _, _, _, _ = chat_stream("hi", max_tokens=8)  # прогрев загрузки модели
        t_cold, c_cold, _, _, pt = chat_stream(long_prompt)
        log(f"1) холодный 12k-префикс: TTFT={t_cold:.2f}s cached={c_cold} prompt_tokens={pt}")
        results["cold"] = (t_cold, c_cold, pt)
    finally:
        stop_server(p)

    # --- 2. Перезапуск с тем же каталогом кэша: тот же префикс ---
    p = start_server("B")
    try:
        chat_stream("hi", max_tokens=8)  # прогрев загрузки модели (кэш к prefill не относится)
        t_warm, c_warm, _, _, _ = chat_stream(long_prompt)
        log(f"2) после перезапуска, тот же префикс: TTFT={t_warm:.2f}s cached={c_warm}")
        results["after_restart"] = (t_warm, c_warm)
        ssd_ok = t_warm < 1.0  # TTFT — главный сигнал; cached_tokens — запасной (oMLX может не репортить в стриме)
        log(f"   => приёмка этапа 2 (TTFT<1с после рестарта): {'PASS' if ssd_ok else 'FAIL'}")
        results["ssd_ok"] = ssd_ok

        # --- 3. Внутри сессии: повторный запрос ---
        t1, c1, _, _, _ = chat_stream(long_prompt)
        log(f"3) повтор в той же сессии: TTFT={t1:.2f}s cached={c1}")
        results["same_session"] = (t1, c1)

        # --- 4. Aggregate: 4 параллельных потока ---
        gens = []
        lock = threading.Lock()

        def worker():
            _, _, g, _, _ = chat_stream("Explain in detail how KV cache works.", max_tokens=192)
            with lock:
                gens.append(g)

        ts = [threading.Thread(target=worker) for _ in range(4)]
        t0 = time.time()
        [t.start() for t in ts]
        [t.join() for t in ts]
        agg = sum(gens)
        log(f"4) aggregate 4 потока: по потокам {[f'{g:.1f}' for g in gens]} => сумма {agg:.1f} t/s "
            f"(стена {time.time()-t0:.1f}с)")
        log(f"   => приёмка этапа 3 (>=100 t/s aggregate): {'PASS' if agg >= 100 else 'FAIL'}")
        results["aggregate"] = (gens, agg)

        # --- 5. Битовая идентичность жадного вывода MTP ---
        a, _ = chat_once("Write a detailed explanation of speculative decoding.")
        b, _ = chat_once("Write a detailed explanation of speculative decoding.")
        identical = a == b and len(a) > 0
        log(f"5) битовая идентичность (temperature=0, 2 запроса): "
            f"{'PASS' if identical else 'FAIL'} (len={len(a)}/{len(b)}, совпало={a == b})")
        results["bit_identical"] = identical
    finally:
        stop_server(p)

    log("=== итог ===")
    log(json.dumps({k: str(v) for k, v in results.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
