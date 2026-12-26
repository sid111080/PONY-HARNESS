"""Приёмка этапа 1: роутер -> бэкенд -> модель -> инструменты -> стриминг."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.agent.loop import Agent
from harness.agent.tools import Toolset
from harness.config import Config
from harness.router import Router

PASS, FAIL = [], []


def check(name, fn):
    try:
        fn()
        PASS.append(name)
        print(f"PASS  {name}")
    except Exception as e:
        FAIL.append(name)
        print(f"FAIL  {name}: {type(e).__name__}: {e}")


def t_config():
    cfg = Config.load()
    assert cfg.router["default"] == "omlx"
    assert "omlx" in cfg.backends and "llamacpp" in cfg.backends


def t_sandbox():
    ts = Toolset("/tmp/harness-sandbox-test")
    ts.write_file("a.txt", "hello")
    assert ts.read_file("a.txt") == "hello"
    try:
        ts.read_file("../../etc/passwd")
        raise AssertionError("песочница не заблокировала выход")
    except PermissionError:
        pass
    assert ts.calculator("2+2*10") == "22"
    assert "exit 0" in ts.run_shell("echo ok")


def t_router():
    b, mid = Router(Config.load()).resolve()
    assert b.type_name == "omlx" and mid


def t_omlx_up():
    b, mid = Router(Config.load()).resolve(backend="omlx")
    assert b.health() and mid


def t_ask():
    cfg = Config.load()
    agent = Agent(Router(cfg), cfg)
    # Qwen4 — reasoning-модель: reasoning_content ест токены, нужен запас
    res = agent.run("Reply with exactly one word: SMOKE-OK", stream=False, tools=False,
                    max_tokens=256)
    assert "SMOKE-OK" in res.content.upper(), repr(res.content[:100])


def t_stream():
    cfg = Config.load()
    agent = Agent(Router(cfg), cfg)
    n = [0]
    # reasoning=False: чистый поток контента (reasoning не считается контент-чанками)
    res = agent.run("Write a short story (150+ words) about a robot learning to cook.",
                    stream=True, tools=False, max_tokens=512, reasoning=False,
                    on_chunk=lambda s: n.__setitem__(0, n[0] + 1))
    assert n[0] >= 3, f"всего чанков: {n[0]}"
    assert res.content.strip()


def t_nothink():
    cfg = Config.load()
    agent = Agent(Router(cfg), cfg)
    res = agent.run("What is 2+2? Answer with the number only.", stream=False, tools=False,
                    max_tokens=64, reasoning=False)
    assert "4" in res.content, repr(res.content[:100])
    assert not res.reasoning, "reasoning должен быть пуст при enable_thinking=false"


def t_tools():
    cfg = Config.load()
    ts = Toolset(cfg.agent.get("sandbox_root", "/tmp/harness-sandbox"))
    agent = Agent(Router(cfg), cfg, toolset=ts)
    res = agent.run("Use the calculator tool to compute 17*23. Reply with the number only.",
                    tools=True, stream=False, max_tokens=256)
    assert "391" in res.content, f"в ответе нет 391: {res.content[:200]!r}"


def t_route_parse():
    from harness.route import parse_verdict
    assert parse_verdict("LIGHT") == "light"
    assert parse_verdict("light") == "light"
    assert parse_verdict("HEAVY") == "heavy"
    assert parse_verdict("") == "heavy"            # пусто → fail-safe
    assert parse_verdict("both light and heavy") == "heavy"  # неоднозначно → heavy


def t_route_live():
    from harness.route import classify
    cfg = Config.load()
    r = Router(cfg)
    v1, m1 = classify(r, "Переведи фразу 'good morning' на русский", cfg)
    assert v1 == "light", (v1, m1)
    v2, m2 = classify(r, "Напиши на Python функцию бинарного поиска с юнит-тестами", cfg)
    assert v2 == "heavy", (v2, m2)
    # кодовые маркеры ловит rule-префильтр (без вызова модели) — детерминированно
    v3, m3 = classify(r, "Напиши функцию быстрой сортировки на Python", cfg)
    assert v3 == "heavy" and m3 and m3.get("rule") == "code-hint", (v3, m3)


def main():
    tests = [("config", t_config), ("песочница+tools", t_sandbox), ("роутер", t_router),
             ("auto-route parse", t_route_parse)]
    try:
        Router(Config.load()).resolve(backend="omlx")
        up = True
    except Exception:
        up = False
    if up:
        tests += [("omlx health", t_omlx_up), ("ask", t_ask),
                  ("стриминг", t_stream), ("no-think", t_nothink), ("tools e2e", t_tools),
                  ("auto-route live", t_route_live)]
    else:
        print("SKIP  omlx-тесты (сервер не поднят: см. harness models)")
    for name, fn in tests:
        check(name, fn)
    print(f"\nИтог: {len(PASS)} passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
