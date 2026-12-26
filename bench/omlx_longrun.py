import json, time, urllib.request, random, string, csv, sys

DUR = int(sys.argv[1]) if len(sys.argv) > 1 else 1800
P = "Write a detailed step-by-step explanation of how mixture-of-experts routing works in modern LLMs."
URL = "http://127.0.0.1:8125/v1/chat/completions"
OUT = "/Users/alexander/my_hurness/bench/omlx_longrun.csv"

long_req = json.load(open("/tmp/longreq18k.json"))
f = open(OUT, "w", newline="")
w = csv.writer(f)
w.writerow(["t_rel","kind","iter","prompt","cached","prefill_tps","gen","gen_tps","ttft","wall"])

t0 = time.time()
i = 0
while time.time() - t0 < DUR:
    i += 1
    kind = "long" if i % 5 == 0 else "short"
    if kind == "long":
        msgs = [dict(m) for m in long_req["messages"]]
        if (i // 5) % 5 == 0:
            msgs[0]["content"] = "UUID-" + "".join(random.choices(string.hexdigits, k=12)) + " " + msgs[0]["content"]
            kind = "long-cold"
        payload = {"messages": msgs, "max_tokens": 128}
    else:
        payload = {"messages": [{"role": "user", "content": P}], "max_tokens": 192}
    payload.update({"model": "Qwen4-35B-A3B-MLX-4bit", "temperature": 0, "stream": False})
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        tw = time.time()
        with urllib.request.urlopen(req, timeout=3600) as r:
            out = json.loads(r.read())
        wall = time.time() - tw
        u = out["usage"]
        det = u.get("prompt_tokens_details", {})
        row = [round(time.time()-t0,1), kind, i, u["prompt_tokens"], det.get("cached_tokens",0),
               u.get("prompt_tokens_per_second",0), u["completion_tokens"],
               u.get("generation_tokens_per_second",0), u.get("time_to_first_token",0), round(wall,2)]
        w.writerow(row); f.flush()
        if i % 10 == 0 or kind != "short":
            print(f"t={row[0]}s {kind} #{i}: gen={row[7]:.1f} prefill={row[5]:.1f} TTFT={row[8]:.2f} wall={row[9]:.1f}", flush=True)
    except Exception as e:
        print(f"t={time.time()-t0:.0f}s ERROR: {e}", flush=True)
    time.sleep(2)
f.close()
print(f"DONE: {i} iterations in {time.time()-t0:.0f}s", flush=True)
