#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bench_runner.py — эталонные замеры этапа 0 (my_hurness.md §3.1; методология — §3.1, правила 1–5).

Клиентский раннер бенчмарков для OpenAI-совместимых серверов инференса
(llama-server, Magnitude, наш сервер — всё, что умеет /v1/chat/completions,
SSE-стриминг и usage). Только stdlib (Python >= 3.11). Результаты: JSON +
строка Markdown-таблицы в reports/.

Примеры:
  # самотест (локальный mock-сервер, сеть не трогает):
  python3 bench_runner.py --self-test

  # эталонный замер:
  python3 bench_runner.py --url http://127.0.0.1:51733 --model <id> \
      --engine-label unsloth --profile-label clean --ctx-label 32K \
      --out-dir reports --notes "llama-server, studio flags, spec off"

Коды выхода: 0 — успех, 1 — все запросы упали, 2 — ошибка аргументов.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import uuid
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCHEMA_VERSION = "1.0"

# ---------------------------------------------------------------------------
# HTTP-клиент
# ---------------------------------------------------------------------------

def _headers(api_key):
    h = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        h["Authorization"] = "Bearer " + api_key
    return h


def http_get_json(url, api_key=None, timeout=30):
    req = urllib.request.Request(url, headers=_headers(api_key))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def make_payload(model, prompt, max_tokens, temperature, seed, stream=True):
    p = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        p["stream_options"] = {"include_usage": True}
    if seed is not None:
        p["seed"] = seed
    return p


def stream_chat(base_url, payload, api_key=None, timeout=3600):
    """Один SSE-запрос. Возвращает метрики прогона."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers=_headers(api_key))
    t0 = time.perf_counter()
    first = last = None
    chunks = 0
    usage = None
    text_parts = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                # Фиксируем ЛЮБОЙ дельта-текст: и content, и reasoning_content.
                # Модели с режимом размышлений могут потратить весь max_tokens на
                # reasoning — иначе first/last не выставляются и метрики ломаются.
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    chunks += 1
                    text_parts.append(piece)
    t_end = time.perf_counter()
    tokens = int(usage["completion_tokens"]) if usage and usage.get("completion_tokens") else chunks
    ttft = (first - t0) if first is not None else (t_end - t0)
    gen = (last - first) if (first is not None and last is not None and last > first) else 0.0
    return {
        "ttft_s": round(ttft, 4),
        "gen_s": round(gen, 4),
        "total_s": round(t_end - t0, 4),
        "tokens": tokens,
        "tps_decode": round((tokens - 1) / gen, 2) if gen > 0 and tokens > 1 else None,
        "tps_total": round(tokens / (t_end - t0), 2) if tokens and t_end > t0 else None,
        "text": "".join(text_parts),
        "error": None,
    }


def post_chat(base_url, payload, api_key=None, timeout=3600):
    """Нестриминговый запрос (для needle-теста)."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers=_headers(api_key))
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode("utf-8"))
    t1 = time.perf_counter()
    usage = obj.get("usage") or {}
    tokens = usage.get("completion_tokens")
    choices = obj.get("choices") or [{}]
    text = (choices[0].get("message") or {}).get("content") or ""
    return {
        "ttft_s": round(t1 - t0, 4),
        "gen_s": round(t1 - t0, 4),
        "total_s": round(t1 - t0, 4),
        "tokens": int(tokens) if tokens else None,
        "tps_decode": None,
        "tps_total": round(tokens / (t1 - t0), 2) if tokens and t1 > t0 else None,
        "text": text,
        "error": None,
    }


def chat_once(args, prompt, stream=True, max_tokens=None, temperature=None):
    payload = make_payload(args.model, prompt,
                           max_tokens if max_tokens is not None else args.max_tokens,
                           args.temperature if temperature is None else temperature,
                           args.seed, stream)
    try:
        if stream:
            return stream_chat(args.url, payload, args.api_key, args.timeout)
        return post_chat(args.url, payload, args.api_key, args.timeout)
    except Exception as e:  # noqa: BLE001
        return {"ttft_s": None, "gen_s": None, "total_s": None, "tokens": None,
                "tps_decode": None, "tps_total": None, "text": None, "error": repr(e)}


# ---------------------------------------------------------------------------
# Промпты
# ---------------------------------------------------------------------------

def make_prompt(no_think=False):
    """Фиксированный промпт с уникальным nonce: prefix cache гарантированно
    холодный (правило 4), объём вывода стабилен за счёт temperature=0 + max_tokens.
    no_think: префикс /no_think для чистого профиля (без режима размышлений)."""
    nonce = uuid.uuid4().hex[:8]
    prefix = "/no_think " if no_think else ""
    return (prefix + "[nonce " + nonce + "] Напиши связный технический текст (не более 200 слов) "
            "на тему: как MoE-архитектуры achieve ускорение инференса за счёт разреженной "
            "активации экспертов. Без заголовков и списков.")


def make_needle_prompt(haystack_tokens):
    """Иголка в стоге сена: факт спрятан на ~60% контекста. Возвращает (prompt, код)."""
    fact_code = "ZULU-" + uuid.uuid4().hex[:4].upper()
    filler = ("The quick brown fox jumps over the lazy dog. System logs record routine "
              "telemetry events from distributed inference nodes. ")
    approx_chars = max(200, haystack_tokens * 4)
    reps = max(2, approx_chars // len(filler))
    half = reps // 2
    prompt = (filler * half
              + "Важная инструкция: секретный код доступа этой сессии — " + fact_code + ". "
              + filler * (reps - half)
              + "\nВопрос: какой секретный код доступа этой сессии? Ответь только кодом.")
    return prompt, fact_code


# ---------------------------------------------------------------------------
# Замеры
# ---------------------------------------------------------------------------

def bench_single(args, results):
    for _ in range(args.warmup):
        chat_once(args, make_prompt(args.no_think))
    metrics_list = []
    for _ in range(args.runs):
        metrics_list.append(chat_once(args, make_prompt(args.no_think)))
        if args.cooldown:
            time.sleep(args.cooldown)
    ok = [m for m in metrics_list if not m.get("error")]
    errs = [m.get("error") for m in metrics_list if m.get("error")]
    if not ok:
        results["single"] = {"runs": args.runs, "ok": 0, "errors": len(errs),
                             "first_error": errs[0] if errs else None}
        return False

    def med(key):
        vals = [m[key] for m in ok if m.get(key) is not None]
        return round(statistics.median(vals), 2) if vals else None

    ttfts = sorted(m["ttft_s"] for m in ok if m.get("ttft_s") is not None)
    results["single"] = {
        "runs": args.runs, "ok": len(ok), "errors": len(errs),
        "ttft_p50_s": med("ttft_s"),
        "ttft_min_s": round(ttfts[0], 3) if ttfts else None,
        "ttft_max_s": round(ttfts[-1], 3) if ttfts else None,
        "tps_decode_med": med("tps_decode"),
        "tps_total_med": med("tps_total"),
        "tokens_med": med("tokens"),
        "total_s_med": med("total_s"),
        "first_error": errs[0] if errs else None,
    }
    return True


def _pct(sorted_vals, p):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


def bench_batches(args, results):
    out = {}
    single = results.get("single") or {}
    for b in args.batches_list:
        if b == 1:
            out["1"] = {"note": "одиночный запрос — см. раздел single",
                        "agg_tps": single.get("tps_total_med"),
                        "ttft_p50_s": single.get("ttft_p50_s")}
            continue
        collected = []
        lock = threading.Lock()

        def worker():
            m = chat_once(args, make_prompt(args.no_think))
            with lock:
                collected.append(m)

        threads = [threading.Thread(target=worker) for _ in range(b)]
        t_start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t_start
        ok = [m for m in collected if not m.get("error")]
        errs = [m.get("error") for m in collected if m.get("error")]
        if not ok:
            out[str(b)] = {"requests": b, "ok": 0, "errors": len(errs),
                           "first_error": errs[0] if errs else None}
        else:
            total_tokens = sum(m.get("tokens") or 0 for m in ok)
            ttfts = sorted(m["ttft_s"] for m in ok if m.get("ttft_s") is not None)
            out[str(b)] = {
                "requests": b, "ok": len(ok), "errors": len(errs),
                "agg_tps": round(total_tokens / wall, 2) if wall > 0 else None,
                "total_tokens": total_tokens, "wall_s": round(wall, 2),
                "ttft_p50_s": _pct(ttfts, 0.5), "ttft_p95_s": _pct(ttfts, 0.95),
                "first_error": errs[0] if errs else None,
            }
        if args.cooldown:
            time.sleep(args.cooldown)
    results["batches"] = out


def bench_needle(args, results):
    if args.needle_tokens <= 0:
        return
    prompt, fact = make_needle_prompt(args.needle_tokens)
    m = chat_once(args, prompt, stream=False, max_tokens=16, temperature=0.0)
    text = m.get("text") or ""
    results["needle"] = {
        "haystack_tokens": args.needle_tokens,
        "pass": bool(fact in text),
        "ttft_s": m.get("ttft_s"),
        "answer_snippet": text[:80],
        "error": m.get("error"),
    }


# ---------------------------------------------------------------------------
# Состояние машины (best effort, для протокола прогона)
# ---------------------------------------------------------------------------

def machine_snapshot():
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return None

    return {
        "cpu": sh("sysctl -n machdep.cpu.brand_string 2>/dev/null"),
        "mem_bytes": sh("sysctl -n hw.memsize 2>/dev/null"),
        "power": sh("pmset -g batt 2>/dev/null | sed -n 2p"),
        "uptime": sh("uptime"),
        "python": sys.version.split()[0],
    }


# ---------------------------------------------------------------------------
# Вывод: JSON + Markdown
# ---------------------------------------------------------------------------

MD_HEADER = ("| Дата (UTC) | Движок | Профиль | Модель | ctx | max_tok | runs "
             "| TTFT p50, s | decode t/s | total t/s | b1 t/s | b4 t/s | b8 t/s "
             "| b16 t/s | Needle | Ошибки | Заметки |\n"
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")


def md_row(results, args):
    s = results.get("single") or {}
    b = results.get("batches") or {}
    n = results.get("needle")

    def bg(k):
        v = (b.get(k) or {}).get("agg_tps")
        return v if v is not None else "—"

    needle = "—" if n is None else ("pass" if n.get("pass") else "fail")
    return "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n".format(
        results["started_utc"][:16].replace("T", " "),
        args.engine_label, args.profile_label, args.model, args.ctx_label,
        args.max_tokens, s.get("runs", "—"),
        s.get("ttft_p50_s", "—"), s.get("tps_decode_med", "—"), s.get("tps_total_med", "—"),
        bg("1"), bg("4"), bg("8"), bg("16"),
        needle, s.get("errors", 0),
        (args.notes or "").replace("|", "/"))


def write_outputs(results, args, jpath, tpath):
    os.makedirs(args.out_dir, exist_ok=True)
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    if not os.path.exists(tpath):
        with open(tpath, "w", encoding="utf-8") as f:
            f.write("# Этап 0 — эталонные бенчмарки (my_hurness.md §3.1)\n\n" + MD_HEADER)
    with open(tpath, "a", encoding="utf-8") as f:
        f.write(md_row(results, args))


# ---------------------------------------------------------------------------
# Само-тест с mock-сервером
# ---------------------------------------------------------------------------

class _MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ok"})
        elif self.path == "/v1/models":
            self._send_json({"object": "list", "data": [{"id": "mock-model", "object": "model"}]})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            payload = {}
        if not self.path.endswith("/v1/chat/completions"):
            self._send_json({"error": "not found"}, 404)
            return
        n = int(payload.get("max_tokens") or 32)
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for _ in range(n):
                chunk = {"id": "mock", "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": {"content": "token "},
                                      "finish_reason": None}]}
                self.wfile.write(b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\n")
                self.wfile.flush()
                time.sleep(0.005)
            final = {"id": "mock", "object": "chat.completion.chunk", "choices": [],
                     "usage": {"prompt_tokens": 10, "completion_tokens": n,
                               "total_tokens": 10 + n}}
            self.wfile.write(b"data: " + json.dumps(final).encode("utf-8") + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
        else:
            self._send_json({
                "id": "mock", "object": "chat.completion",
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": "x " * n},
                             "finish_reason": "length"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": n,
                          "total_tokens": 10 + n},
            })


def self_test(args):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    args.url = "http://127.0.0.1:%d" % port
    args.model = "mock-model"
    args.runs, args.warmup, args.cooldown = 2, 1, 0.0
    args.batches_list = [1, 4]
    args.max_tokens = 32
    args.needle_tokens = 0
    results = {"schema": SCHEMA_VERSION, "started_utc":
               datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "engine_label": "mock", "profile_label": "self-test",
               "url": args.url, "model": args.model}
    ok_single = bench_single(args, results)
    bench_batches(args, results)
    srv.shutdown()
    s = results.get("single") or {}
    b4 = (results.get("batches") or {}).get("4") or {}
    checks = [
        ("single.ok == runs", s.get("ok") == args.runs),
        ("tokens == max_tokens", s.get("tokens_med") == args.max_tokens),
        ("tps_decode > 0", (s.get("tps_decode_med") or 0) > 0),
        ("ttft sane", s.get("ttft_p50_s") is not None and s["ttft_p50_s"] < 5),
        ("batch4.ok == 4", b4.get("ok") == 4),
        ("batch4.agg_tps > 0", (b4.get("agg_tps") or 0) > 0),
        ("batch4.ttft p50 <= p95", (b4.get("ttft_p50_s") or 1e9) <= (b4.get("ttft_p95_s") or 1e9)),
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    if failed or not ok_single:
        print("SELF-TEST FAILED:", failed)
        return 1
    print("SELF-TEST PASSED")
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="базовый URL сервера")
    ap.add_argument("--model", default=None, help="имя модели (id из /v1/models)")
    ap.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY"),
                    help="Bearer-токен (или env BENCH_API_KEY)")
    ap.add_argument("--engine-label", default="engine")
    ap.add_argument("--profile-label", default="clean")
    ap.add_argument("--ctx-label", default="32K", help="справочно: контекст прогона")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-think", action="store_true",
                    help="префикс /no_think в промптах — чистый профиль без размышлений")
    ap.add_argument("--runs", type=int, default=5, help="основных прогонов (медиана)")
    ap.add_argument("--warmup", type=int, default=1, help="прогревочных прогонов (в таблицу не идут)")
    ap.add_argument("--cooldown", type=float, default=2.0, help="пауза между прогонами, s")
    ap.add_argument("--batches", default="1,4,8,16")
    ap.add_argument("--needle-tokens", type=int, default=0,
                    help="0 — выключен; например 8192 или 32768")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--notes", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    args.batches_list = sorted({int(x) for x in args.batches.split(",") if x.strip()})
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        return self_test(args)
    if not args.model:
        print("error: --model обязателен (или --self-test)", file=sys.stderr)
        return 2

    try:
        http_get_json(args.url.rstrip("/") + "/v1/models", args.api_key, timeout=10)
        print("[info] %s /v1/models — OK" % args.url, file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print("[warn] проверка /v1/models не прошла: %r — продолжаю" % (e,), file=sys.stderr)

    results = {
        "schema": SCHEMA_VERSION,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine_label": args.engine_label,
        "profile_label": args.profile_label,
        "url": args.url,
        "model": args.model,
        "params": {
            "max_tokens": args.max_tokens, "temperature": args.temperature,
            "seed": args.seed, "runs": args.runs, "warmup": args.warmup,
            "cooldown": args.cooldown, "batches": args.batches_list,
            "ctx_label": args.ctx_label, "needle_tokens": args.needle_tokens,
        },
        "notes": args.notes,
        "machine": machine_snapshot(),
    }
    ok_single = bench_single(args, results)
    bench_batches(args, results)
    bench_needle(args, results)
    results["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = "stage0_bench_%s_%s_%s" % (args.engine_label, args.profile_label, ts)
    jpath = os.path.join(args.out_dir, base + ".json")
    tpath = os.path.join(args.out_dir, "stage0_bench_table.md")
    write_outputs(results, args, jpath, tpath)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("[out] %s\n[out] %s" % (jpath, tpath), file=sys.stderr)
    return 0 if ok_single else 1


if __name__ == "__main__":
    sys.exit(main())
