import json, time, urllib.request, random, string
req = json.load(open("/tmp/longreq18k.json"))
marker = "UUID-" + "".join(random.choices(string.hexdigits, k=12)) + " "
req["messages"][0]["content"] = marker + req["messages"][0]["content"]
req.update({"model": "Qwen4-35B-A3B-MLX-4bit", "temperature": 0, "max_tokens": 32, "stream": False})
r = urllib.request.Request("http://127.0.0.1:8125/v1/chat/completions",
                           data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(r, timeout=3600) as resp:
    out = json.loads(resp.read())
u = out["usage"]
print(f"wall={time.time()-t0:.1f}s cached={u['prompt_tokens_details']['cached_tokens']}/{u['prompt_tokens']} "
      f"prefill={u['prompt_tokens_per_second']:.1f} t/s TTFT={u['time_to_first_token']:.1f}s")
