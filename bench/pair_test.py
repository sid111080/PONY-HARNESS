# -*- coding: utf-8 -*-
"""Test 35B+9B and 35B+2B pairs: baseline vs contention t/s, fresh server per pair."""
import subprocess, time, json, urllib.request, threading

OMLX = "/Users/alexander/.venvs-omlx/bin/omlx"
BASE = "http://127.0.0.1:8125"
FLAGS = ["serve", "--model-dir", "/Users/alexander/models", "--host", "127.0.0.1",
         "--port", "8125", "--memory-guard", "off",
         "--paged-ssd-cache-dir", "/Users/alexander/omlx-cache"]

MAIN = "Qwen4-35B-A3B-MLX-4bit"
P_MAIN = "Напиши развёрнутый ответ на 200-300 слов: как устроено квантование нейронных сетей?"
P_SMALL = "Опиши подробно (200-300 слов), как устроено квантование нейронных сетей и зачем оно нужно."

def wait_ready(proc, timeout=420):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(BASE + "/v1/models", timeout=2)
            return True
        except Exception:
            time.sleep(2)
    return False

def stream_chat(model, prompt, max_tokens, delay=0.0, extra=None, timeout=1200):
    if delay:
        time.sleep(delay)
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True}}
    if extra:
        payload.update(extra)
    req = urllib.request.Request(BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; ct = 0; err = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data: "):
                    continue
                d = line[6:].strip()
                if not d.startswith("{"):
                    continue
                obj = json.loads(d)
                if obj.get("usage"):
                    ct = obj["usage"].get("completion_tokens", ct)
                for ch in obj.get("choices", []):
                    dl = ch.get("delta") or {}
                    if dl.get("content") or dl.get("reasoning_content"):
                        if ttft is None:
                            ttft = time.time() - t0
    except Exception as e:
        err = str(e)[:120]
    dt = time.time() - t0
    dec = dt - (ttft or 0)
    return {"ttft": round(ttft, 2) if ttft else None, "ct": ct, "dt": round(dt, 2),
            "t/s": round((ct - 1) / dec, 1) if dec > 0.1 and ct > 1 else None, "err": err}

def run_pair(name, small_model, small_extra):
    print(f"\n===== PAIR {name}: {MAIN} + {small_model} =====", flush=True)
    logf = open(f"/tmp/omlx_pair_{name}.log", "w")
    proc = subprocess.Popen([OMLX] + FLAGS, stdout=logf, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(proc):
            print("SERVER FAILED TO START", flush=True)
            return
        t0 = time.time()
        w = stream_chat(MAIN, "hi", 8)
        print(f"35B load+warmup: {time.time()-t0:.1f}s  {json.dumps(w, ensure_ascii=False)}", flush=True)
        b = stream_chat(MAIN, P_MAIN, 256)
        print(f"35B baseline (alone): {json.dumps(b, ensure_ascii=False)}", flush=True)
        res = {}
        def t_main():
            res["main"] = stream_chat(MAIN, P_MAIN, 512)
        def t_small():
            res["small"] = stream_chat(small_model, P_SMALL, 600, delay=1.5, extra=small_extra)
        th1 = threading.Thread(target=t_main); th2 = threading.Thread(target=t_small)
        th1.start(); th2.start(); th1.join(); th2.join()
        print(f"35B CONTENDED:      {json.dumps(res.get('main'), ensure_ascii=False)}", flush=True)
        print(f"{small_model} CONTENDED: {json.dumps(res.get('small'), ensure_ascii=False)}", flush=True)
        s = stream_chat(small_model, P_SMALL, 600, extra=small_extra)
        print(f"{small_model} alone:     {json.dumps(s, ensure_ascii=False)}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        time.sleep(3)
        logf.close()

run_pair("A_9B", "Qwen3.5-9B-MLX-4bit", {"chat_template_kwargs": {"enable_thinking": False}})
run_pair("B_2B", "Qwen3.5-2B-MLX-4bit", None)
print("\nALL DONE", flush=True)
