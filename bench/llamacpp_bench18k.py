import json, time, urllib.request

URL = "http://127.0.0.1:8126"
P = "Write a detailed step-by-step explanation of how mixture-of-experts routing works in modern LLMs."

def call(messages, max_tokens, temp=0):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens,
                       "temperature": temp, "stream": False}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    t = out.get("timings", {})
    pn, pms = t.get("prompt_n", 0), t.get("prompt_ms", 0)
    dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0)
    cn = t.get("cache_n", 0)
    print(f"  prompt={pn} (cache hit {cn}) prefill={pn/(pms/1000):.1f} t/s | "
          f"gen={dn} decode={dn/(dms/1000):.1f} t/s | wall={time.time()-t0:.1f}s")

# ждём health
for i in range(300):
    try:
        with urllib.request.urlopen(URL + "/health", timeout=2) as r:
            if r.status == 200: print(f"health ok after {i}s"); break
    except Exception: pass
    time.sleep(1)

print("== 18k cold ==")
req = json.load(open("/tmp/longreq18k.json"))
call(req["messages"], 32)
print("== 18k warm (prefix cache) ==")
call(req["messages"], 32)
print("== short sanity (43 tok / 192 gen) ==")
call([{"role": "user", "content": P}], 192)
