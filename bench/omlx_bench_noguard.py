import json, time, urllib.request

P = "Write a detailed step-by-step explanation of how mixture-of-experts routing works in modern LLMs."
URL = "http://127.0.0.1:8125/v1/chat/completions"

def call(payload, timeout=3600):
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0

base = {"model": "Qwen4-35B-A3B-MLX-4bit", "temperature": 0, "stream": False}
print("== warmup ==")
_, w = call({**base, "messages": [{"role": "user", "content": P}], "max_tokens": 8})
print(f"  warmup wall={w:.1f}s")
for i in (1, 2, 3):
    r, dt = call({**base, "messages": [{"role": "user", "content": P}], "max_tokens": 192})
    u = r["usage"]
    print(f"== 192tok #{i}: gen={u['generation_tokens_per_second']:.1f} t/s  "
          f"prefill={u['prompt_tokens_per_second']:.1f} t/s  TTFT={u['time_to_first_token']:.2f}s  wall={dt:.2f}s")
req = json.load(open("/tmp/longreq18k.json"))
req.update({**base, "max_tokens": 32})
r, dt = call(req)
u = r["usage"]
print(f"== 18k: prefill={u['prompt_tokens_per_second']:.1f} t/s ({u['prompt_tokens']} tok)  "
      f"TTFT={u['time_to_first_token']:.1f}s  wall={dt:.1f}s")
