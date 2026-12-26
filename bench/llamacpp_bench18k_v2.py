import json, time, urllib.request, random, string

URL = "http://127.0.0.1:8126"
P = "Write a detailed step-by-step explanation of how mixture-of-experts routing works in modern LLMs."

def call(messages, max_tokens, label):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens,
                       "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    t = out.get("timings", {})
    pn, pms = t.get("prompt_n", 0), t.get("prompt_ms", 0)
    dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0)
    print(f"[{label}] prompt={pn} (cache {t.get('cache_n',0)}) prefill={pn/(pms/1000):.1f} t/s | "
          f"gen={dn} decode={dn/(dms/1000):.1f} t/s | wall={time.time()-t0:.1f}s")

for i in range(300):
    try:
        with urllib.request.urlopen(URL + "/health", timeout=2) as r:
            if r.status == 200: print(f"health ok after {i}s"); break
    except Exception: pass
    time.sleep(1)

# 1. контроль round4: 43 tok / 192 gen, ожидаем ~60 t/s
call([{"role": "user", "content": P}], 192, "short sanity #1")
call([{"role": "user", "content": P}], 192, "short sanity #2")
# 2. 18k cold (уникальный маркер -> cache miss)
req = json.load(open("/tmp/longreq18k.json"))
req["messages"][0]["content"] = "UUID-" + "".join(random.choices(string.hexdigits, k=12)) + " " + req["messages"][0]["content"]
call(req["messages"], 32, "18k cold")
# 3. 18k warm
call(req["messages"], 32, "18k warm")
