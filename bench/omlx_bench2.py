import json, time, urllib.request

URL = "http://127.0.0.1:8125/v1/chat/completions"
P = "Write a detailed step-by-step explanation of how mixture-of-experts routing works in modern LLMs."

def call(max_tokens, temp=0):
    body = json.dumps({"model": "Qwen4-35B-A3B-MLX-4bit",
                       "messages": [{"role": "user", "content": P}],
                       "max_tokens": max_tokens, "temperature": temp, "stream": False}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.loads(r.read())
    dt = time.time() - t0
    u = resp.get("usage", {})
    msg = resp["choices"][0]["message"]
    print(f"wall={dt:.2f}s  keys(msg)={sorted(msg.keys())}")
    for k in ("prompt_tokens_per_second","generation_tokens_per_second","time_to_first_token",
              "prompt_eval_duration","generation_duration","model_load_duration","cached_tokens"):
        v = u.get(k, u.get("prompt_tokens_details", {}).get(k) if k=="cached_tokens" else None)
        if v is not None: print(f"  {k}: {v}")
    return msg

for i in (1, 2, 3):
    print(f"== замер {i} (192 токена) ==")
    m = call(192)
    txt = m.get("content") or m.get("reasoning_content") or ""
    if i == 1: print("  preview:", repr(txt[:150]))
