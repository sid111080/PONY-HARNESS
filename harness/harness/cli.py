"""CLI: harness models | ask | chat | bench.

Примеры:
    python3 -m harness.cli models
    python3 -m harness.cli ask "Привет!" --backend omlx
    python3 -m harness.cli ask "Сколько будет 17*23?" --tools --verbose
    python3 -m harness.cli chat --backend omlx
    python3 -m harness.cli bench -n 5 --max-tokens 192
"""
import argparse
import statistics as st
import sys
import time

from .agent.loop import Agent
from .agent.session import SessionStore
from .agent.tools import Toolset
from .config import Config
from .mcp import MCPClient
from .route import classify
from .router import Router

BENCH_PROMPT = ("Write a detailed step-by-step explanation of how mixture-of-experts "
                "routing works in modern LLMs.")
SYSTEM = ("Ты — точный ассистент для локального инференса и агентных задач. "
          "Если нужны данные — используй инструменты; иначе отвечай кратко и по делу.")


def _router(args):
    cfg = Config.load(getattr(args, "config", None))
    return Router(cfg), cfg


def _toolset(cfg, approver=None):
    """Toolset с правами и MCP-серверами из конфига (этап 4)."""
    ts = Toolset(cfg.agent.get("sandbox_root", "/tmp/harness-sandbox"),
                 permissions=cfg.data.get("permissions"), approver=approver)
    for srv in cfg.data.get("mcp_servers", []):
        try:
            client = MCPClient(srv["name"], srv["command"], srv.get("args", [])).start()
            ts.register_mcp(client)
        except Exception as e:
            print(f"MCP '{srv.get('name', '?')}': не запущен: {e}", file=sys.stderr)
    return ts


def _apply_role(args, cfg, default_max):
    """--role: пресет model/max_tokens/temperature из config.json→roles.

    Явные флаги CLI приоритетнее значений роли. Возвращает финальные
    (model, temperature, max_tokens) с дефолтами вызывающей команды.
    """
    role = getattr(args, "role", None)
    model, mt, tp = args.model, args.max_tokens, args.temperature
    if role:
        roles = cfg.roles
        if role not in roles:
            raise SystemExit(f"Неизвестная роль '{role}'; доступны: {', '.join(roles) if roles else '(нет)'}")
        rc = roles[role]
        if rc.get("no_think"):
            args.no_think = True
        model = model or rc.get("model")
        if mt is None:
            mt = rc.get("max_tokens", default_max)
        if tp is None:
            tp = rc.get("temperature", 0.0)
    return model, (tp if tp is not None else 0.0), (mt if mt is not None else default_max)


def _auto_active(args, cfg):
    """Автороутинг включён и не перебит явными --model/--role/--backend/--no-auto-route."""
    if args.no_auto_route or args.backend or args.model or getattr(args, "role", None):
        return False
    return bool(args.auto_route or cfg.auto_route.get("enabled"))


def _auto_route(args, cfg, router, prompt, tools_on=False):
    """Классифицирует задачу и возвращает модель для вызова (None → дефолт/тяжёлая).

    Приоритет: tools и явные --model/--role/--backend > --auto-route/--no-auto-route >
    config auto_route.enabled. Ошибка классификатора → None (fail-safe, дефолтная модель).
    """
    if tools_on or not _auto_active(args, cfg):
        return None
    verdict, meta = classify(router, prompt, cfg)
    secs = meta.get("secs") if meta else None
    if verdict == "light":
        model = cfg.auto_route.get("light_model")
        print(f"[auto-route: LIGHT → {model}" + (f", {secs}с]" if secs else "]"), file=sys.stderr)
        return model
    print("[auto-route: HEAVY → дефолтная модель]" + (f" ({secs}с)" if secs else ""),
          file=sys.stderr)
    return None


# --- команды ---
def cmd_models(args):
    router, _ = _router(args)
    for name, ok, models in router.status():
        mark = "OK " if ok else "-- "
        print(f"{mark}{name}: {', '.join(models) if models else '(нет моделей / недоступен)'}")


def cmd_ask(args):
    router, cfg = _router(args)
    ts = _toolset(cfg)
    agent = Agent(router, cfg, toolset=ts, system=SYSTEM)
    on_chunk = None if args.no_stream else (lambda s: sys.stdout.write(s), )
    if not args.no_stream:
        buf = []

        def on_chunk(s):
            buf.append(s)
            sys.stdout.write(s)
            sys.stdout.flush()
    model, tp, mt = _apply_role(args, cfg, 1024)
    model = _auto_route(args, cfg, router, args.prompt, tools_on=bool(args.tools)) or model
    res = agent.run(args.prompt, backend=args.backend, model=model,
                    tools=args.tools, temperature=tp,
                    max_tokens=mt, stream=not args.no_stream,
                    on_chunk=on_chunk if not args.no_stream else None, verbose=args.verbose,
                    reasoning=not args.no_think)
    if not args.no_stream:
        print()
    elif res.content:
        print(res.content)
    if res.metrics and args.verbose:
        print(f"metrics: {res.metrics}", file=sys.stderr)
    if res.tool_calls and not args.tools:
        print(f"(модель запросила инструменты, но tools выключены: {[t.name for t in res.tool_calls]})",
              file=sys.stderr)


def cmd_chat(args):
    router, cfg = _router(args)
    def approver(name, args_json):
        if args.yes:
            return True
        try:
            ans = input(f"  [право] Запустить инструмент {name}({args_json[:80]})? [y/N] ")
        except (EOFError, KeyboardInterrupt):
            return False
        return ans.strip().lower() in ("y", "yes", "да", "д")

    ts = _toolset(cfg, approver=approver)
    agent = Agent(router, cfg, toolset=ts, system=SYSTEM)
    store = SessionStore(cfg.agent.get("sessions_dir", "/tmp/harness-sessions"))
    if args.session:
        agent.messages = store.load(args.session) or []
        print(f"Сессия '{args.session}': загружено {len(agent.messages)} сообщений")
    model, tp, mt = _apply_role(args, cfg, 1024)
    ar_note = (f", авто-роутинг: вкл (light → {cfg.auto_route.get('light_model', '?')})"
               if _auto_active(args, cfg) else "")
    print(f"Интерактивный режим. Бэкенд: {args.backend or 'auto'}, модель: {model or 'auto'}{ar_note}. "
          "'/exit' — выход, '/tools on|off' — инструменты.")
    tools = not args.no_tools
    while True:
        try:
            user = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/exit":
            break
        if user == "/tools on":
            tools = True; continue
        if user == "/tools off":
            tools = False; continue
        m = _auto_route(args, cfg, router, user, tools_on=tools) or model
        agent.run(user, backend=args.backend, model=m, tools=tools,
                  temperature=tp, max_tokens=mt,
                  stream=True, on_chunk=lambda s: (sys.stdout.write(s), sys.stdout.flush())[0],
                  verbose=args.verbose, reasoning=not args.no_think)
        if args.session:
            store.save(args.session, agent.messages)
        print()


def cmd_tools(args):
    cfg = Config.load(args.config)
    ts = _toolset(cfg)
    print("Доступные инструменты (built-in + MCP):")
    for s in ts.schemas():
        fn = s.get("function", {})
        print(f"  {fn.get('name')}: {fn.get('description', '')[:70]}")


def cmd_sessions(args):
    cfg = Config.load(args.config)
    store = SessionStore(cfg.agent.get("sessions_dir", "/tmp/harness-sessions"))
    rows = store.list()
    if not rows:
        print("(сессий нет)")
        return
    for name, upd, n in rows:
        print(f"{name}: {n} сообщений — {time.strftime('%d.%m %H:%M', time.localtime(upd))}")


def cmd_bench(args):
    """Встроенный бенчмарк (ТЗ §3.4): n запросов, gen t/s из метрик или wall-clock."""
    router, cfg = _router(args)
    model, tp, mt = _apply_role(args, cfg, 192)
    b, mid = router.resolve(backend=args.backend, model=model)
    msgs = [{"role": "user", "content": args.prompt}]
    rows = []
    for i in range(args.n):
        t0 = time.time()
        ctk = {"enable_thinking": False} if getattr(args, "no_think", False) else None
        res = b.chat(msgs, model=mid, temperature=tp, max_tokens=mt, chat_template_kwargs=ctk)
        wall = time.time() - t0
        comp = res.usage.get("completion_tokens", 0)
        gen = res.metrics.get("gen_tps") or (comp / wall if wall else 0)
        rows.append((gen, res.metrics.get("ttft_s", 0), wall, comp))
        print(f"  #{i + 1}: gen={gen:.1f} t/s ttft={rows[-1][1]:.2f}s wall={wall:.2f}s comp={comp}")
    gens = [r[0] for r in rows]
    print(f"\nИтог [{b.name}/{mid}]: med={st.median(gens):.1f} t/s  min={min(gens):.1f}  max={max(gens):.1f}  n={args.n}")


def cmd_doctor(args):
    """Диагностика окружения: конфиг, бэкенды, процесс oMLX, SSD-кэш, память, диск.

    Логика проверок — в harness/doctor.py (общая с UI: GET /api/doctor).
    """
    from .doctor import run_doctor
    router, cfg = _router(args)
    rows = run_doctor(cfg)
    # хвост проверок, специфичный для CLI, добавляет сам run_doctor; печатаем структурно
    bad = 0
    for r in rows:
        if r["status"] != "OK":
            bad += 1
        print(f"[{r['status']}] {r['msg']}" + (f" — {r['hint']}" if r["hint"] else ""))
    print(f"\nИтого: {'всё в порядке' if bad == 0 else f'{bad} пункт(ов) требуют внимания'}")




def cmd_eval(args):
    """Eval качества квантов: автоматизируемые задачи, детерминированная проверка."""
    import csv
    from .eval import TASKS, render_md, run_eval, scorecard
    router, cfg = _router(args)
    ev = cfg.data.get("eval", {})
    models = (args.models.split(",") if args.models
              else ev.get("models", ["Qwen4-35B-A3B-MLX-4bit"]))
    tasks = [t for t in TASKS if not args.category or t["cat"] == args.category]
    if not tasks:
        print(f"Нет задач для категории '{args.category}'")
        return
    print(f"Eval: {len(tasks)} задач × {len(models)} моделей (temperature=0, без reasoning)")
    results = run_eval(router, models, tasks,
                       raw_dir="/Users/alexander/my_hurness/bench/eval_raw")
    m_list, cats, table = scorecard(results)
    md = render_md(results, m_list, cats, table)
    out_md = args.out or "/Users/alexander/my_hurness/bench/EVAL_QUANT.md"
    with open(out_md, "w") as f:
        f.write(md)
    out_csv = out_md.rsplit(".md", 1)[0] + ".csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(md)
    print(f"Отчёты: {out_md} и {out_csv}")


def cmd_serve(args):
    """Веб-интерфейс PONY HARNESS (PLAN фаза 1, M1): FastAPI + SSE-стриминг.

    oMLX должен быть запущен отдельно (RUNBOOK: только явная команда).
    """
    import uvicorn
    from .config import Config
    from .server.app import create_app
    cfg = Config.load(args.config)
    srv = cfg.data.get("server", {}) or {}
    host = args.host or srv.get("host", "127.0.0.1")
    port = args.port or srv.get("port", 8300)
    app = create_app(cfg)
    print(f"PONY HARNESS: http://{host}:{port}  (oMLX: {srv.get('omlx_hint', 'omlx-serve')})", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")


# --- argparse ---
def main(argv=None):
    ap = argparse.ArgumentParser(prog="harness", description="My Harness — этапы 1–4 (агентный цикл, роутер, инструменты, сессии, компрессия, MCP)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("models", help="статус бэкендов и моделей")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_models)

    p = sub.add_parser("ask", help="один запрос (агентский цикл)" )
    p.add_argument("prompt")
    p.add_argument("--backend"); p.add_argument("--model")
    p.add_argument("--tools", action="store_true", help="включить function calling")
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--role", help="пресет из config.json→roles (например, router)")
    p.add_argument("--max-tokens", type=int, help="по умолчанию 1024 (или из --role)")
    p.add_argument("--temperature", type=float, help="по умолчанию 0.0 (или из --role)")
    p.add_argument("--no-think", action="store_true",
                   help="выключить reasoning (enable_thinking=false) — быстрый прямой ответ")
    p.add_argument("--auto-route", action="store_true",
                   help="авто-роутинг: лёгкая задача → 2B, тяжёлая → дефолтная модель")
    p.add_argument("--no-auto-route", action="store_true",
                   help="выключить авто-роутинг, даже если включён в конфиге")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("chat", help="интерактивный REPL")
    p.add_argument("--backend"); p.add_argument("--model")
    p.add_argument("--no-tools", action="store_true")
    p.add_argument("--no-think", action="store_true",
                   help="выключить reasoning (enable_thinking=false)")
    p.add_argument("--session", help="имя сессии (загрузка/сохранение истории в sessions/)")
    p.add_argument("--yes", action="store_true", help="авто-подтверждать инструменты с confirm")
    p.add_argument("--role", help="пресет из config.json→roles (например, router)")
    p.add_argument("--max-tokens", type=int, help="по умолчанию 1024 (или из --role)")
    p.add_argument("--temperature", type=float, help="по умолчанию 0.0 (или из --role)")
    p.add_argument("--auto-route", action="store_true",
                   help="авто-роутинг каждого сообщения: лёгкое → 2B, тяжёлое → дефолт")
    p.add_argument("--no-auto-route", action="store_true",
                   help="выключить авто-роутинг, даже если включён в конфиге")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_chat)

    p = sub.add_parser("bench", help="встроенный бенчмарк (ТЗ §3.4)")
    p.add_argument("--backend"); p.add_argument("--model")
    p.add_argument("-n", type=int, default=3)
    p.add_argument("--role", help="пресет из config.json→roles (например, router)")
    p.add_argument("--max-tokens", type=int, help="по умолчанию 192 (или из --role)")
    p.add_argument("--prompt", default=BENCH_PROMPT)
    p.add_argument("--config")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("doctor", help="диагностика окружения (конфиг, бэкенды, кэш, память, диск)")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("tools", help="список инструментов (built-in + MCP)")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_tools)

    p = sub.add_parser("sessions", help="список сохранённых сессий")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_sessions)

    p = sub.add_parser("eval", help="eval качества модели (31 задача)")
    p.add_argument("--models", help="модели через запятую (по умолчанию из config eval.models)")
    p.add_argument("--category", help="arithmetic|code|logic|format|russian|needle")
    p.add_argument("--out", help="путь для md-отчёта (по умолчанию bench/EVAL_QUANT.md)")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("serve", help="веб-интерфейс PONY HARNESS (чат со стримингом, http://127.0.0.1:8300)")
    p.add_argument("--host", help="по умолчанию 127.0.0.1 (config server.host)")
    p.add_argument("--port", type=int, help="по умолчанию 8300 (config server.port)")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_serve)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
