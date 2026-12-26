import json, time, urllib.request
req = json.load(open("/tmp/longreq18k.json"))
req["model"] = "Qwen4-35B-A3B-MLX-4bit"
req["max_tokens"] = 32
req["temperature"] = 0
body = json.dumps(req).encode()
r = urllib.request.Request("http://127.0.0.1:8125/v1/chat/completions", data=body,
                           headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(r, timeout=3600) as resp:
    out = json.loads(resp.read())
dt = time.time() - t0
u = out["usage"]
print(f"wall={dt:.1f}s")
for k in ("prompt_tokens","completion_tokens","prompt_tokens_per_second",
          "time_to_first_token","prompt_eval_duration","cached_tokens"):
    v = u.get(k, u.get("prompt_tokens_details", {}).get(k, "n/a") if k == "cached_tokens" else u.get(k))
    print(f"  {k}: {v}")
