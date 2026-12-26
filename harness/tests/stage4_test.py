"""Приёмка этапа 4: инструменты+права, сессии, компрессия, MCP, агентный сценарий."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.agent.compress import compress, estimate_tokens
from harness.agent.loop import Agent
from harness.agent.session import SessionStore
from harness.agent.tools import Toolset
from harness.config import Config
from harness.mcp import MCPClient
from harness.router import Router

PASS, FAIL = [], []
SANDBOX = "/tmp/harness-stage4-sandbox"
MOCK = str(Path(__file__).parent / "mcp_mock.py")
SYSTEM_TASK = ("Ты — ассистент с файловыми инструментами. Выполняй задачу через инструменты. "
               "В конце кратко доложи результат.")


def check(name, fn):
    try:
        fn()
        PASS.append(name)
        print(f"PASS  {name}")
    except Exception as e:
        FAIL.append(name)
        print(f"FAIL  {name}: {type(e).__name__}: {e}")


def t_tools_edit_search():
    shutil.rmtree(SANDBOX, ignore_errors=True)
    ts = Toolset(SANDBOX)
    ts.write_file("code.py", "def add(a, b):\n    return a + b\n\nprint(add(1, 2))\n")
    r = ts.edit_file("code.py", "return a + b", "return a - b")
    assert "OK" in r, r
    assert "a - b" in ts.read_file("code.py"), "edit_file не применился"
    assert "ERROR" in ts.edit_file("code.py", "no such string", "x"), "правка без якоря должна давать ERROR"
    r = ts.search("def add")
    assert "code.py:1" in r, r
    assert "совпадений нет" in ts.search("zzz_qqq_999"), "поиск без совпадений должен это сообщать"


def t_permissions():
    ts = Toolset(SANDBOX, permissions={"deny": ["run_shell"], "confirm": ["write_file"]})
    assert "запрещён" in ts.dispatch("run_shell", '{"command":"echo hi"}')
    ts.approver = lambda n, a: False
    assert "отклонил" in ts.dispatch("write_file", '{"path":"x","content":"y"}')
    ts.approver = lambda n, a: True
    assert "OK" in ts.dispatch("write_file", '{"path":"x.txt","content":"y"}')


def t_session():
    store = SessionStore("/tmp/harness-stage4-sessions")
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    store.save("t1", msgs)
    assert store.load("t1") == msgs
    assert any(name == "t1" for name, _, _, _ in store.list())  # list() -> (name, ts, count, title)


def t_compress():
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(20):
        msgs.append({"role": "user", "content": "x" * 4000})
        msgs.append({"role": "assistant", "content": "y" * 4000})
    assert estimate_tokens(msgs) > 20000
    new, did = compress(msgs, 8000, lambda t: "SAMMARI: факты задачи", keep_recent=6)
    assert did
    assert new[0]["role"] == "system"
    assert any("Сжатый контекст" in str(m.get("content")) for m in new)


def t_compress_orphan():
    msgs = [
        {"role": "user", "content": "x" * 4000},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "calculator", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "42"},
    ]
    new, did = compress(msgs, 100, lambda t: "S", keep_recent=1)
    assert did
    assert new[-1]["role"] == "tool"
    assert new[-2].get("tool_calls")


def t_mcp():
    client = MCPClient("mock", sys.executable, [MOCK]).start()
    try:
        tools = client.list_tools()
        assert tools and tools[0]["name"] == "add"
        assert client.call_tool("add", {"a": 2, "b": 3}).strip() == "5"
    finally:
        client.stop()
    ts = Toolset(SANDBOX)
    client2 = MCPClient("mock2", sys.executable, [MOCK]).start()
    try:
        assert ts.register_mcp(client2) == 1
        names = [s["function"]["name"] for s in ts.schemas()]
        assert "mcp__mock2__add" in names
        assert ts.dispatch("mcp__mock2__add", '{"a": 10, "b": 5}').strip() == "15"
    finally:
        client2.stop()


def t_scenario():
    """Приёмка ТЗ этапа 4: правка файла + запуск тестов через агента."""
    shutil.rmtree(SANDBOX, ignore_errors=True)
    cfg = Config.load()
    ts = Toolset(SANDBOX)
    agent = Agent(Router(cfg), cfg, toolset=ts, system=SYSTEM_TASK, max_steps=10)
    res = agent.run(
        "Создай файл data.txt с содержимым 'hello world'. "
        "Затем создай файл check.py, который читает data.txt и печатает PASS, если там есть "
        "'hello', иначе FAIL. Запусти check.py через run_shell и доложи результат в финальном ответе.",
        tools=True, stream=False, max_tokens=512)
    data = Path(SANDBOX) / "data.txt"
    checkpy = Path(SANDBOX) / "check.py"
    assert data.exists(), "агент не создал data.txt"
    assert checkpy.exists(), "агент не создал check.py"
    assert "hello" in data.read_text()
    src = checkpy.read_text()
    assert "PASS" in src and "data.txt" in src, "check.py не проверяет 'hello'"
    assert res.content.strip(), "агент не доложил результат"
    print(f"      ответ сценария: {res.content.strip()[:150]!r}")


def main():
    tests = [("tools: edit+search", t_tools_edit_search),
             ("права: deny+confirm", t_permissions),
             ("сессии: save/load", t_session),
             ("компрессия: бюджет", t_compress),
             ("компрессия: tool-сироты", t_compress_orphan),
             ("MCP: клиент+toolset", t_mcp)]
    try:
        Router(Config.load()).resolve(backend="omlx")
        tests.append(("сценарий: правка+тесты (приёмка ТЗ)", t_scenario))
    except Exception:
        print("SKIP  сценарный тест (oMLX не поднят)")
    for name, fn in tests:
        check(name, fn)
    print(f"\nИтог: {len(PASS)} passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
