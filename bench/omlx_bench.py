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
    pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    print(f"wall={dt:.2f}s prompt={pt} completion={ct} -> {ct/dt:.2f} tok/s (end-to-end)")
    # печатаем все ключи верхнего уровня и usage — ищем встроенный timing
    if max_tokens == 8:
        print("keys:", sorted(resp.keys()), "usage:", u)
    return resp

print("== warmup (загрузка модели) ==")
call(8)
for i in (1, 2):
    print(f"== замер {i} ==")
    r = call(192)
    if i == 2:
        print("first 200 chars:", r["choices"][0]["message"]["content"][:200].replace("\n", " "))
