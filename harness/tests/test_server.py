"""Тесты PONY HARNESS server (PLAN M1): без сети и oMLX — фейковый бэкенд.

Запуск: cd harness && python3 -m pytest tests/test_server.py -q
"""
import json
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.backends.base import Backend, BackendUnavailable, ChatResult, StreamChunk, ToolCall
from harness.config import Config
from harness.server.app import create_app
from harness.server.reasoning import available_levels, budget_for, build_ctk


# --- фейковый бэкенд ---

class FakeBackend(Backend):
    type_name = "fake"

    def __init__(self, cfg=None):
        super().__init__(cfg or {"base_url": "http://fake"})
        self.calls = []          # записи kwargs каждого chat()
        self.reply = "Привет! Я пони."
        self.think = ""
        self.fail = None
        self.route_reply = "HEAVY"   # ответ на промпт классификатора auto-route
        self.tool_calls = None   # [{"name", "arguments"}] — запрос инструментов на шаге 1
        self.step = 0

    def _is_classifier(self, messages):
        try:
            return "task router" in str(messages[0].get("content", "")).lower()
        except Exception:
            return False

    def health(self):
        return self.fail != "health"

    def models(self):
        return ["Fake-7B", "Fake-2B"]

    def chat(self, messages, *, model=None, tools=None, temperature=0.0,
             max_tokens=1024, top_p=None, stream=False, chat_template_kwargs=None,
             thinking_budget=None, **kwargs):
        self.calls.append({"model": model, "temperature": temperature,
                           "max_tokens": max_tokens, "top_p": top_p, "stream": stream,
                           "ctk": chat_template_kwargs, "budget": thinking_budget,
                           "messages": messages})
        if self.fail:
            raise BackendUnavailable(self.fail)
        if self._is_classifier(messages):
            return ChatResult(content=self.route_reply, finish_reason="stop")
        if self.tool_calls and self.step == 0 and tools:
            # агентский тест: шаг 1 — модель запрашивает инструменты (tool_delta)
            self.step += 1
            def tool_gen():
                yield StreamChunk(content="Сейчас выполню. ")
                for i, tc in enumerate(self.tool_calls):
                    yield StreamChunk(tool_delta={"index": i, "id": f"call_{i}",
                                                  "name": tc["name"],
                                                  "arguments": tc["arguments"]})
                yield StreamChunk(finish_reason="tool_calls")
            return tool_gen()
        if not stream:
            return ChatResult(content=self.reply, finish_reason="stop")
        def gen():
            if self._is_classifier(messages):
                yield StreamChunk(content=self.route_reply, finish_reason="stop")
                return
            if self.think:
                yield StreamChunk(reasoning=self.think)
            for tok in self.reply.split(" "):
                yield StreamChunk(content=tok + " ")
            yield StreamChunk(finish_reason="stop",
                              usage={"generation_tokens_per_second": 80.0,
                                     "time_to_first_token": 0.3})
        return gen()

    def extract_metrics(self, usage):
        m = {}
        if "generation_tokens_per_second" in usage:
            m["gen_tps"] = usage["generation_tokens_per_second"]
        if "time_to_first_token" in usage:
            m["ttft_s"] = usage["time_to_first_token"]
        return m


class FakeCtl:
    """Инъекция для /api/server/* — без реальных процессов в тестах."""

    def __init__(self, base_url="http://127.0.0.1:8125/v1", api_key=""):
        self.actions = []
        self.base_url = base_url
        self.api_key = api_key

    def start(self):
        self.actions.append("start")
        return {"ok": True, "msg": "started (fake)"}

    def stop(self):
        self.actions.append("stop")
        return {"ok": True, "msg": "stopped (fake)"}

    def status(self):
        return {"running": True, "pids": [42],
                "models": [{"id": "Fake-7B", "loaded": True, "size_gb": 7.0}]}


class FakeRouter:
    def __init__(self, backend):
        self.backend = backend

    def resolve(self, backend=None, model=None):
        if self.backend.fail == "resolve":
            raise BackendUnavailable("oMLX не запущен")
        return self.backend, model or "Fake-7B"

    def status(self):
        if self.backend.fail == "health":
            return [("fake", False, "недоступен")]
        return [("fake", True, self.backend.models())]


@pytest.fixture
def env(tmp_path):
    fb = FakeBackend()
    cfg_data = {
        "backends": {"fake": {"type": "fake", "base_url": "http://fake",
                              "default_model": "Fake-7B"}},
        "router": {"default": "fake", "models": {"Fake-7B": "fake", "Fake-2B": "fake"}},
        "agent": {"sessions_dir": str(tmp_path / "sessions")},
        "server": {"sessions_dir": str(tmp_path / "web-sessions"),
                   "reasoning": {"budgets": {"low": 256, "medium": 1024, "high": 4096}}},
    }
    cfg = Config(cfg_data)
    app = create_app(cfg, router=FakeRouter(fb), omlx_ctl=FakeCtl())
    return TestClient(app), fb, cfg


# --- reasoning.py ---

def test_build_ctk_off():
    assert build_ctk("Fake-7B", "off") == {"enable_thinking": False}

def test_build_ctk_levels():
    # ctk теперь только enable_thinking; бюджет — отдельное top-level поле
    assert build_ctk("Fake-7B", "low") == {"enable_thinking": True}
    assert build_ctk("Fake-7B", "high") == {"enable_thinking": True}

def test_budget_for_levels():
    budgets = {"low": 256, "medium": 1024, "high": 4096}
    assert budget_for("Fake-7B", "off", budgets=budgets) is None
    assert budget_for("Fake-7B", "low", budgets=budgets) == 256
    assert budget_for("Fake-7B", "high", budgets=budgets) == 4096
    # caps: бюджет не поддерживается моделью
    caps = {"Fake-2B": {"thinking_budget": False}}
    assert budget_for("Fake-2B", "high", budgets=budgets, cfg_caps=caps) is None

def test_build_ctk_none_and_invalid():
    assert build_ctk("Fake-7B", None) is None
    with pytest.raises(ValueError):
        build_ctk("Fake-7B", "ultra")

def test_caps_override_no_thinking():
    caps = {"Fake-2B": {"enable_thinking": False}}
    assert available_levels("Fake-2B", caps) == ["off"]
    assert build_ctk("Fake-2B", "high", cfg_caps=caps) == {"enable_thinking": False}
    assert available_levels("Fake-7B", caps) == ["off", "low", "medium", "high"]
    # модель без thinking → бюджета тоже нет
    assert budget_for("Fake-2B", "high", cfg_caps=caps) is None



# --- API ---

def test_models_endpoint(env):
    client, fb, cfg = env
    r = client.get("/api/models").json()
    assert r["default"] == "Fake-7B"
    ids = [m["id"] for m in r["models"]]
    assert ids == ["Fake-7B", "Fake-2B"]
    assert r["models"][0]["levels"] == ["off", "low", "medium", "high"]

def test_chat_streams_tokens_and_done(env):
    client, fb, cfg = env
    with client.stream("POST", "/api/chat",
                       json={"message": "привет", "model": "Fake-7B", "reasoning": "off"}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = r.read().decode()
    events = [l for l in body.splitlines() if l.startswith("event:")]
    assert "event: start" in body
    assert "event: token" in body
    assert "event: done" in body
    # склеиваем только token-событы
    toks = []
    for chunk in body.split("event: "):
        if chunk.startswith("token"):
            data = [l for l in chunk.splitlines() if l.startswith("data: ")][0]
            toks.append(json.loads(data[6:])["text"])
    assert "".join(toks).strip() == fb.reply.strip()
    assert "gen_tps" in body

def test_chat_reasoning_off_passed_to_backend(env):
    client, fb, cfg = env
    client.post("/api/chat", json={"message": "hi", "model": "Fake-7B", "reasoning": "off"})
    assert fb.calls[-1]["ctk"] == {"enable_thinking": False}

def test_chat_reasoning_high_sends_budget(env):
    client, fb, cfg = env
    client.post("/api/chat", json={"message": "hi", "model": "Fake-7B", "reasoning": "high"})
    call = fb.calls[-1]
    # budget — отдельным top-level аргументом (oMLX игнорирует его в ctk, FINDINGS §6.1)
    assert call["ctk"] == {"enable_thinking": True}
    assert call["budget"] == 4096

def test_reasoning_budget_raises_max_tokens(env):
    """Бюджет reasoning больше max_tokens → лимит поднимается (FINDINGS §6).

    Иначе модель обрывается внутри thinking и ответ не приходит
    (поймано живьём 26.12: змейка на C++, high, бюджет 4096 > лимит 512)."""
    client, fb, cfg = env
    client.post("/api/chat", json={"message": "hi", "model": "Fake-7B",
                                   "reasoning": "high", "max_tokens": 512})
    call = fb.calls[-1]
    assert call["budget"] == 4096
    # бюджет + запас на ответ (половина бюджета, но ≥ 1024)
    assert call["max_tokens"] >= 4096 + 2048
    # reasoning off → бюджет нет, лимит пользователя не трогаем
    client.post("/api/chat", json={"message": "hi", "model": "Fake-7B",
                                   "reasoning": "off", "max_tokens": 512})
    assert fb.calls[-1]["max_tokens"] == 512


def test_chat_reasoning_stream_events(env):
    client, fb, cfg = env
    fb.think = "Думаю долго... "
    with client.stream("POST", "/api/chat",
                       json={"message": "hi", "model": "Fake-7B", "reasoning": "medium"}) as r:
        body = r.read().decode()
    assert "event: reasoning" in body
    assert "Думаю долго" in body

def test_chat_backend_down_sse_error(env):
    client, fb, cfg = env
    fb.fail = "resolve"
    with client.stream("POST", "/api/chat", json={"message": "hi"}) as r:
        body = r.read().decode()
    assert "event: error" in body
    assert "oMLX не запущен" in body

def test_session_saved_append_only(env):
    client, fb, cfg = env
    client.post("/api/chat", json={"message": "первое", "session": "t1"})
    client.post("/api/chat", json={"message": "второе", "session": "t1",
                                   "history": [{"role": "user", "content": "первое"},
                                               {"role": "assistant", "content": fb.reply}]})
    s = client.get("/api/sessions/t1").json()
    msgs = s["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[-1]["content"].strip() == fb.reply.strip()

def test_sessions_crud(env):
    client, fb, cfg = env
    client.post("/api/chat", json={"message": "hi", "session": "s1"})
    rows = {s["name"]: s for s in client.get("/api/sessions").json()}
    assert "s1" in rows
    assert rows["s1"]["title"] == "hi"       # заголовок = первое сообщение пользователя
    assert rows["s1"]["messages"] == 2
    assert client.delete("/api/sessions/s1").json()["ok"] is True
    assert client.get("/api/sessions/s1").status_code == 404

def test_empty_message_400(env):
    client, fb, cfg = env
    assert client.post("/api/chat", json={"message": "  "}).status_code == 400

def test_index_served(env):
    client, fb, cfg = env
    r = client.get("/")
    assert r.status_code == 200
    assert "PONY HARNESS" in r.text


# --- M2: параметры (round-trip с config.json) ---

def test_params_get_defaults(env):
    client, fb, cfg = env
    p = client.get("/api/params").json()
    assert p["temperature"] == 0.6
    assert p["max_tokens"] == 2048
    assert p["top_p"] == 1.0
    assert p["auto_route"] is False

def test_params_put_roundtrip(env):
    client, fb, cfg = env
    r = client.put("/api/params", json={"temperature": 0.3, "max_tokens": 4096, "top_p": 0.9})
    assert r.status_code == 200
    assert r.json()["ok"] is True
    p = client.get("/api/params").json()
    assert (p["temperature"], p["max_tokens"], p["top_p"]) == (0.3, 4096, 0.9)

def test_params_validation(env):
    client, fb, cfg = env
    r = client.put("/api/params", json={"temperature": 5.0})
    assert r.status_code == 400
    assert r.json()["errors"]
    r = client.put("/api/params", json={"top_p": 1.5})
    assert r.status_code == 400

def test_params_saved_to_file(tmp_path):
    # round-trip через реальный файл: Config.load(path) → PUT → файл изменён
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps({
        "backends": {"fake": {"type": "fake", "base_url": "http://fake"}},
        "router": {"default": "fake"},
        "agent": {"sessions_dir": str(tmp_path / "s")},
        "server": {"sessions_dir": str(tmp_path / "w"), "params": {"temperature": 0.6}},
    }))
    cfg = Config.load(str(cfg_file))
    app = create_app(cfg, router=FakeRouter(FakeBackend()), omlx_ctl=FakeCtl())
    client = TestClient(app)
    r = client.put("/api/params", json={"temperature": 0.1})
    assert r.json()["saved"] is True
    on_disk = json.loads(cfg_file.read_text())
    assert on_disk["server"]["params"]["temperature"] == 0.1

def test_chat_uses_config_params(env):
    client, fb, cfg = env
    client.put("/api/params", json={"temperature": 0.25, "top_p": 0.8})
    client.post("/api/chat", json={"message": "hi"})
    call = fb.calls[-1]
    assert call["temperature"] == 0.25
    assert call["top_p"] == 0.8


# --- M2: auto-route ---

def test_auto_route_light_goes_to_2b(env):
    client, fb, cfg = env
    cfg.data["auto_route"] = {"enabled": True, "light_model": "Fake-2B",
                              "max_tokens": 8, "temperature": 0.0}
    fb.route_reply = "LIGHT"
    with client.stream("POST", "/api/chat",
                       json={"message": "переведи hello на русский", "session": "ar1"}) as r:
        body = r.read().decode()
    assert "Fake-2B" in body          # start-событ: модель = light
    assert '"auto": "light"' in body
    assert fb.calls[-1]["model"] == "Fake-2B"

def test_auto_route_code_hint_heavy(env):
    client, fb, cfg = env
    cfg.data["auto_route"] = {"enabled": True, "light_model": "Fake-2B",
                              "max_tokens": 8, "temperature": 0.0}
    fb.route_reply = "LIGHT"   # не должен сработать: rule-префильтр кода
    n_before = len(fb.calls)
    with client.stream("POST", "/api/chat",
                       json={"message": "напиши функцию быстрой сортировки", "session": "ar2"}) as r:
        body = r.read().decode()
    assert '"auto": "heavy"' in body
    assert fb.calls[-1]["model"] == "Fake-7B"   # дефолтная модель
    # классификатор не дёргался — только rule-префильтр
    assert len(fb.calls) == n_before + 1

def test_auto_route_off_uses_selected_model(env):
    client, fb, cfg = env
    client.post("/api/chat", json={"message": "переведи hello", "model": "Fake-7B",
                                   "session": "ar3"})
    assert fb.calls[-1]["model"] == "Fake-7B"


# --- M2: кнопки сервера и доктор ---

def test_server_endpoints_with_fake_ctl(env):
    client, fb, cfg = env
    s = client.get("/api/server/status").json()
    assert s["running"] is True and s["pids"] == [42]
    assert client.post("/api/server/start").json()["ok"] is True
    assert client.post("/api/server/stop").json()["ok"] is True

def test_doctor_endpoint(env):
    client, fb, cfg = env
    d = client.get("/api/doctor").json()
    assert "checks" in d and "bad" in d
    assert d["checks"], "доктор ничего не проверил"
    for c in d["checks"]:
        assert c["status"] in ("OK", "WARN", "FAIL")
        assert c["msg"]


# --- M3: model manager через oMLX admin API (без ключа) ---
# oMLX работает в локальном режиме: skip_api_key_verification=true,
# loopback only — admin API и /v1 открыты, ключ не нужен. Старая схема
# .omlx_admin_key удалена 26.12 (см. harness/config.py, server/hf.py).

def test_router_omlx_backend_keyless(tmp_path):
    """omlx-бэкенд не инжектит ключ: запросы идут без Authorization."""
    from harness.router import Router

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({
        "backends": {"omlx": {"type": "omlx", "base_url": "http://x/v1",
                              "default_model": "m"}},
        "router": {"default": "omlx"},
    }))
    cfg = Config.load(str(cfg_file))
    assert Router(cfg)._make("omlx").api_key == ""


def test_hf_request_401_hint(monkeypatch):
    """401 от oMLX (флаг skip выключен) → понятная подсказка, что делать."""
    import io
    import urllib.error
    from harness.server import hf

    def fake_urlopen(req, timeout=60):
        raise urllib.error.HTTPError(
            req.full_url, 401, "Unauthorized", {},
            io.BytesIO(b'{"detail":"Admin authentication required"}'))

    monkeypatch.setattr(hf.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(hf.AdminError) as ei:
        hf.admin_get("http://omlx.test", "/admin/api/models")
    assert "skip_api_key_verification" in str(ei.value)


def test_admin_error_passthrough(env, monkeypatch):
    """Ошибка admin API проксируется как 502 с текстом oMLX."""
    from harness.server import hf

    client, fb, cfg = env

    def fake_post(base, path, **kw):
        raise hf.AdminError("HTTP 500: internal")

    monkeypatch.setattr(hf, "admin_post", fake_post)
    r = client.post("/api/models/m/load")
    assert r.status_code == 502
    assert "HTTP 500" in r.json()["error"]


def test_model_load_unload_proxy(env, monkeypatch):
    """Прокси явной загрузки/выгрузки модели в oMLX admin API."""
    from harness.server import hf

    client, fb, cfg = env
    calls = []

    def fake_post(base, path, **kw):
        calls.append(path)
        return {"status": "ok"}

    monkeypatch.setattr(hf, "admin_post", fake_post)
    r = client.post("/api/models/Qwen3.5-2B-MLX-4bit/load")
    assert r.status_code == 200
    assert calls[-1] == "/admin/api/models/Qwen3.5-2B-MLX-4bit/load"
    r = client.post("/api/models/Qwen3.5-2B-MLX-4bit/unload")
    assert r.status_code == 200
    assert calls[-1].endswith("/unload")


def test_hf_search_empty_q_returns_trending(env, monkeypatch):
    """Пустой q: oMLX отдаёт 400, поэтому прокси возвращает тренды (recommended)."""
    from harness.server import hf

    client, fb, cfg = env
    calls = []

    def fake_get(base, path, params=None, **kw):
        calls.append(path)
        if "recommended" in path:
            return {"trending": [{"repo_id": "a/b"}, {"repo_id": "c/d"}]}
        return {"models": []}

    monkeypatch.setattr(hf, "admin_get", fake_get)
    r = client.get("/api/hf/search?q=")
    assert r.status_code == 200
    d = r.json()
    assert d["source"] == "recommended" and len(d["models"]) == 2
    assert calls[-1] == "/admin/api/hf/recommended"
    # непустой запрос → обычный search
    r = client.get("/api/hf/search?q=qwen")
    assert r.status_code == 200 and calls[-1] == "/admin/api/hf/search"


def test_model_dirs_proxy(env, monkeypatch):
    """GET/POST /api/model-dirs → прокси oMLX global-settings."""
    from harness.server import hf

    client, fb, cfg = env
    calls = []
    monkeypatch.setattr(
        hf, "admin_get",
        lambda base, path, **kw: calls.append(path)
        or {"model": {"model_dirs": ["/a"], "effective_model_dirs": ["/a", "/a2"]}})
    r = client.get("/api/model-dirs")
    assert r.status_code == 200
    d = r.json()
    assert d["model_dirs"] == ["/a"] and d["effective"] == ["/a", "/a2"]

    monkeypatch.setattr(
        hf, "admin_post",
        lambda base, path, body=None, **kw: calls.append((path, body))
        or {"success": True})
    r = client.post("/api/model-dirs", json={"model_dirs": ["/a", "/b"]})
    assert r.status_code == 200
    assert calls[-1][1] == {"model_dirs": ["/a", "/b"]}
    # пустой список → 400 (oMLX не оставит без каталогов)
    r = client.post("/api/model-dirs", json={"model_dirs": []})
    assert r.status_code == 400


# --- агентский режим (фаза 2): политика доверия, ApprovalGate, Agent.stream ---

def test_toolset_confirm_policy_defaults(tmp_path):
    from harness.agent.tools import Toolset
    ts = Toolset(str(tmp_path))
    # запись/исполнение — подтверждение по умолчанию (Unsloth-style)
    assert ts.needs_confirmation("write_file")
    assert ts.needs_confirmation("edit_file")
    assert ts.needs_confirmation("run_shell")
    # read-only — автоматом
    assert not ts.needs_confirmation("read_file")
    assert not ts.needs_confirmation("list_dir")
    assert not ts.needs_confirmation("search")
    assert not ts.needs_confirmation("calculator")


def test_toolset_confirm_policy_overrides(tmp_path):
    from harness.agent.tools import Toolset
    ts = Toolset(str(tmp_path))
    # permissions.allow («Всегда» per-session) — без подтверждения
    ts.permissions = {"allow": ["run_shell"]}
    assert not ts.needs_confirmation("run_shell")
    assert ts.needs_confirmation("write_file")  # остальные — по-прежнему дефолт
    # явный permissions.confirm в конфиге переопределяет дефолт целиком
    ts.permissions = {"confirm": ["read_file"]}
    assert ts.needs_confirmation("read_file")
    assert not ts.needs_confirmation("run_shell")
    # deny > confirm: запрещённый не спрашиваем (вызов и так заблокирован)
    ts.permissions = {"deny": ["run_shell"], "confirm": ["run_shell"]}
    assert not ts.needs_confirmation("run_shell")


def test_dispatch_allow_skips_approver(tmp_path):
    from harness.agent.tools import Toolset
    ts = Toolset(str(tmp_path), permissions={"confirm": ["calculator"],
                                             "allow": ["calculator"]})
    asked = []
    ts.approver = lambda n, a: asked.append(n) or False
    out = ts.dispatch("calculator", '{"expression": "6*7"}')
    assert "42" in out
    assert not asked  # allow важнее confirm


def test_approval_gate_roundtrip():
    import threading
    from harness.agent.tools import ApprovalGate
    g = ApprovalGate(timeout=2)
    aid = g.request("run_shell", '{"command":"ls"}', session="chat-1")
    info = g.info(aid)
    assert info["name"] == "run_shell" and info["session"] == "chat-1"
    result = {}
    t = threading.Timer(0.05, lambda: result.update(d=g.decide(aid, "once")))
    t.start()
    assert g.wait(aid) == "once"
    assert result.get("d") is True
    assert g.wait(aid) == "deny"   # one-shot: запрос удалён после wait
    assert g.info(aid) is None


def test_approval_gate_timeout():
    from harness.agent.tools import ApprovalGate
    g = ApprovalGate(timeout=0.1)
    aid = g.request("write_file", "{}")
    assert g.wait(aid) == "timeout"


def test_session_meta_roundtrip(tmp_path):
    from harness.agent.session import SessionStore
    ss = SessionStore(str(tmp_path))
    ss.save("s1", [{"role": "user", "content": "hi"}], meta={"model": "M"})
    assert ss.load_meta("s1") == {"model": "M"}
    ss.update_meta("s1", always_allow=["run_shell"])
    meta = ss.load_meta("s1")
    assert meta["model"] == "M" and meta["always_allow"] == ["run_shell"]
    # messages не тронуты
    assert ss.load("s1") == [{"role": "user", "content": "hi"}]
    assert ss.load_meta("nope") is None


def test_agent_stream_tool_flow(tmp_path):
    """calculator (подтверждение не нужен): tool_call → tool_result → финальный текст."""
    from harness.agent.loop import Agent
    from harness.agent.tools import Toolset
    fb = FakeBackend()
    fb.tool_calls = [{"name": "calculator", "arguments": '{"expression": "6*7"}'}]
    fb.reply = "Ответ: 42."
    ts = Toolset(str(tmp_path))
    agent = Agent(FakeRouter(fb), None, toolset=ts, system=None)
    events = list(agent.stream("посчитай", history=[], gate=None))
    types = [e["type"] for e in events]
    assert types.count("tool_call") == 1 and types.count("tool_result") == 1
    tr = next(e for e in events if e["type"] == "tool_result")
    assert tr["ok"] and "42" in tr["output"]
    assert not any(e["type"] == "approval" for e in events)  # read-only — автоматом
    done = events[-1]
    assert done["type"] == "done" and "42" in done["result"].content
    roles = [m["role"] for m in done["messages"]]
    assert roles == ["user", "assistant", "tool", "assistant"]


def _approval_scenario(tmp_path, decision, subdir):
    """write_file (confirm по умолчанию): решение через ApprovalGate в другом потоке."""
    import threading
    import time
    from harness.agent.loop import Agent
    from harness.agent.tools import ApprovalGate, Toolset
    root = tmp_path / subdir
    fb = FakeBackend()
    fb.tool_calls = [{"name": "write_file",
                      "arguments": '{"path": "t.txt", "content": "привет"}'}]
    fb.reply = "Готово."
    ts = Toolset(str(root))
    gate = ApprovalGate(timeout=5)
    agent = Agent(FakeRouter(fb), None, toolset=ts, system=None)

    def watcher(dec):
        for _ in range(300):
            if gate._pending:
                aid = next(iter(gate._pending))
                gate.decide(aid, dec)
                return
            time.sleep(0.01)

    threading.Thread(target=watcher, args=(decision,), daemon=True).start()
    events = list(agent.stream("напиши файл", history=[], gate=gate, session="s1"))
    ap = next(e for e in events if e["type"] == "approval")
    assert ap["name"] == "write_file"
    tr = next(e for e in events if e["type"] == "tool_result")
    if decision == "once":
        assert tr["ok"], tr["output"]
        assert (root / "t.txt").exists()
    else:
        assert not tr["ok"] and "запретил" in tr["output"]
        assert not (root / "t.txt").exists()
    done = events[-1]
    assert any(m["role"] == "tool" for m in done["messages"])


def test_agent_stream_approval_once(tmp_path):
    _approval_scenario(tmp_path, "once", "once")


def test_agent_stream_approval_deny(tmp_path):
    _approval_scenario(tmp_path, "deny", "deny")


def test_approval_endpoint_validation(env):
    client, fb, cfg = env
    r = client.post("/api/approval", json={"id": "nope", "decision": "once"})
    assert r.status_code == 404
    r = client.post("/api/approval", json={"id": "x", "decision": "maybe"})
    assert r.status_code == 400


def test_run_shell_real_home(tmp_path):
    """run_shell использует реальный HOME (pwd), а не окружение сервера.

    Регрессия 26.12: подменённый HOME → bash разворачивал ~ в project-директорию,
    Android SDK/emulator искали $HOME/.android не там и давали «Unknown AVD name»
    при существующем AVD."""
    import os
    import pwd
    from harness.agent.tools import Toolset
    ts = Toolset(str(tmp_path))
    out = ts.run_shell("echo $HOME")
    assert pwd.getpwuid(os.getuid()).pw_dir in out
    assert "my_hurness" not in out  # подменённый HOME окружения не протекает


def test_cancel_endpoint(env):
    client, fb, cfg = env
    r = client.post("/api/cancel", json={"session": "s-x"})
    assert r.status_code == 200 and r.json()["ok"] is True
    r = client.post("/api/cancel", json={})  # session по умолчанию «web» — не падаем
    assert r.status_code == 200


# --- вложения: извлечение документов + upload + chat ---

def _app_with_shots(tmp_path, fb=None):
    """App с изолированным screenshots_dir (иначе upload писал бы в project-каталог)."""
    fb = fb or FakeBackend()
    cfg_data = {
        "backends": {"fake": {"type": "fake", "base_url": "http://fake",
                              "default_model": "Fake-7B"}},
        "router": {"default": "fake", "models": {"Fake-7B": "fake"}},
        "agent": {"sessions_dir": str(tmp_path / "sessions")},
        "server": {"sessions_dir": str(tmp_path / "web-sessions"),
                   "screenshots_dir": str(tmp_path / "shots")},
    }
    app = create_app(Config(cfg_data), router=FakeRouter(fb), omlx_ctl=FakeCtl())
    return TestClient(app), fb


def test_extract_text_file(tmp_path):
    from harness.server.extract import extract_text
    p = tmp_path / "a.txt"
    p.write_text("привет\nвторая строка", encoding="utf-8")
    assert "вторая строка" in extract_text(p)


def test_extract_xlsx(tmp_path):
    from harness.server.extract import extract_xlsx
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Данные"
    ws.append(["name", "value"])
    ws.append(["poney", 42])
    path = tmp_path / "t.xlsx"
    wb.save(path)
    out = extract_xlsx(path)
    assert "Данные" in out and "poney" in out and "42" in out


def test_extract_docx(tmp_path):
    from harness.server.extract import extract_docx
    import docx
    d = docx.Document()
    d.add_paragraph("Отчёт по пони")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text = "колонка"
    path = tmp_path / "t.docx"
    d.save(path)
    out = extract_docx(path)
    assert "Отчёт по пони" in out and "колонка" in out


def test_extract_pptx(tmp_path):
    from harness.server.extract import extract_pptx
    from pptx import Presentation
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Слайд о пони"
    path = tmp_path / "t.pptx"
    prs.save(path)
    assert "Слайд о пони" in extract_pptx(path)


def test_extract_pdf_text_and_scan(tmp_path):
    from harness.server.extract import extract_pdf
    import fitz
    # текстовый PDF → текст, без картинок
    doc = fitz.open()
    page = doc.new_page()
    # ASCII: insert_text с base14-шрифтом не рисует кириллицу (артефакт синтетики,
    # реальные PDF с внедрёнными шрифтами — в порядке)
    page.insert_text((72, 72), "Text document with sufficient content for extraction test")
    p1 = tmp_path / "t.pdf"
    doc.save(p1)
    doc.close()
    text, imgs = extract_pdf(p1, tmp_path)
    assert "Text document" in text and imgs == []
    # скан (только графика) → рендер страниц в PNG
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(fitz.Rect(50, 50, 300, 300), color=(1, 0, 0), fill=(1, 0, 0))
    p2 = tmp_path / "scan.pdf"
    doc.save(p2)
    doc.close()
    note, imgs2 = extract_pdf(p2, tmp_path)
    assert "Скан" in note and len(imgs2) == 1
    assert Path(imgs2[0]).exists() and Path(imgs2[0]).stat().st_size > 0


def test_upload_endpoint_formats(tmp_path):
    client, _ = _app_with_shots(tmp_path)
    import io
    # txt → text-часть с emoji-меткой
    r = client.post("/api/upload", files={"file": ("notes.txt", "содержимое".encode(), "text/plain")})
    assert r.status_code == 200
    j = r.json()
    assert j["kind"] == "text" and j["parts"][0]["text"].startswith("📄 notes.txt")
    assert "содержимое" in j["parts"][0]["text"]
    # xlsx → text-часть
    import openpyxl
    wb = openpyxl.Workbook()
    wb.active.append(["a", 1])
    buf = io.BytesIO()
    wb.save(buf)
    r = client.post("/api/upload", files={"file": ("t.xlsx", buf.getvalue(), "application/octet-stream")})
    assert r.status_code == 200 and r.json()["kind"] == "xlsx"
    assert "a" in r.json()["parts"][0]["text"]
    # картинка → image_path-часть (файл сохранён)
    r = client.post("/api/upload", files={"file": ("img.png", b"\x89PNG" + b"x" * 16, "image/png")})
    assert r.status_code == 200 and r.json()["kind"] == "image"
    part = r.json()["parts"][0]
    assert part["type"] == "image_path" and Path(part["path"]).exists()
    # неподдерживаемый формат → 400 с понятным сообщением
    r = client.post("/api/upload", files={"file": ("archive.zip", b"PK", "application/zip")})
    assert r.status_code == 400 and "не поддерживается" in r.json()["error"]


def test_chat_with_attachments(env):
    """Вложения попадают в user-сообщение как контент-части (text + текст сообщения)."""
    client, fb, _cfg = env
    client.post("/api/chat", json={
        "message": "что в документе?",
        "attachments": [
            {"name": "doc.txt", "kind": "text",
             "parts": [{"type": "text", "text": "📄 doc.txt:\nсекрет пони"}]},
        ],
        "session": "att1",
    })
    call = fb.calls[-1]
    user = [m for m in call["messages"] if m["role"] == "user"][-1]
    assert isinstance(user["content"], list)  # сообщение + документ = части
    texts = [p["text"] for p in user["content"] if p["type"] == "text"]
    assert any("секрет пони" in t for t in texts)
    assert any("что в документе?" in t for t in texts)


def test_parse_text_tool_calls():
    """Парсер псевдовызовов: точный формат из живого кейса (пробелы внутри <>)."""
    from harness.agent.loop import parse_text_tool_calls
    text = ("< tool_call>\n< function=list_dir>\n< parameter=path>\n"
            "/Users/alexander/GTA\n< /parameter>\n< /function>\n< /tool_call>")
    out = parse_text_tool_calls(text)
    assert out == [("list_dir", '{"path": "/Users/alexander/GTA"}')]
    # несколько вызовов; числовой параметр → json.loads, выражение → строка
    text2 = ("<tool_call><function=calculator><parameter=expression>17*23</parameter></function>"
             "<tool_call><function=read_file><parameter=path>a.txt</parameter><parameter=limit>10</parameter>"
             "</function></tool_call>")
    out2 = parse_text_tool_calls(text2)
    assert out2[0] == ("calculator", '{"expression": "17*23"}')
    assert out2[1] == ("read_file", '{"path": "a.txt", "limit": 10}')
    # обычный текст — не псевдовызов
    assert parse_text_tool_calls("просто ответ модели") == []
    assert parse_text_tool_calls("") == []


def test_history_sanitized_without_tools(env):
    """tools=false → модель НЕ видит tool_calls/tool-сообщения из истории.

    Корень бага 26.12: после агентского хода клиент шлёт полную d.messages
    (app.js:678); в неагентском режиме модель видела тулз-механику и имитировала
    вызовы текстом («< tool_call>< function=list_dir>…» вместо ответа)."""
    client, fb, cfg = env
    history = [
        {"role": "user", "content": "глянь каталог"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "list_dir", "arguments": '{"path": "/x"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "file1.txt"},
        {"role": "assistant", "content": "там файл"},
    ]
    client.post("/api/chat", json={"message": "а теперь ответь", "model": "Fake-7B",
                                   "reasoning": "off", "history": history})
    msgs = fb.calls[-1]["messages"]
    roles = [m["role"] for m in msgs]
    assert "tool" not in roles                          # tool-сообщения вычищены
    assert not any(m.get("tool_calls") for m in msgs)   # assistant без tool_calls
    # обычные сообщения сохранены (текстовая часть ассистента осталась)
    assert any(m.get("content") == "там файл" for m in msgs)


def test_agent_rescues_text_tool_call(tmp_path):
    """Агентский режим: псевдовызов текстом → парсится, исполняется, петля продолжается."""
    from harness.agent.loop import Agent
    from harness.agent.tools import Toolset
    calls = {"n": 0}

    class PseudoFB(Backend):
        type_name = "pseudo"

        def __init__(self):
            super().__init__({"base_url": "http://fake"})
            self.fail = None  # FakeRouter.resolve читает этот атрибут

        def chat(self, messages, *, stream=False, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                text = ("< tool_call>\n< function=list_dir>\n< parameter=path>\n"
                        + str(tmp_path) + "\n< /parameter>\n< /function>\n< /tool_call>")
            else:
                text = "Каталог посмотрел, там пусто."
            if stream:  # петля Agent.stream итерирует поток StreamChunk
                return [StreamChunk(content=text, finish_reason="stop")]
            return ChatResult(content=text, finish_reason="stop")

    ts = Toolset(str(tmp_path))
    agent = Agent(FakeRouter(PseudoFB()), None, toolset=ts, system=None)
    events = list(agent.stream("гляни", history=[], gate=None))
    types = [e["type"] for e in events]
    assert "tool_call" in types and "tool_result" in types
    res = next(e for e in events if e["type"] == "tool_result")
    assert res["ok"] and res["name"] == "list_dir"
    assert events[-1]["result"].content.startswith("Каталог посмотрел")
    # псевдовызов ушёл в историю как assistant c tool_calls (структура как у нативных)
    asst = [m for m in events[-1]["messages"]
            if m.get("role") == "assistant" and m.get("tool_calls")]
    assert asst and asst[0]["tool_calls"][0]["function"]["name"] == "list_dir"


def test_screenshot_tool_screen(tmp_path, monkeypatch):
    from harness.agent.tools import Toolset
    ts = Toolset(str(tmp_path), shots_dir=str(tmp_path / "shots"))

    def fake_screen(out):
        out.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
        return ""

    monkeypatch.setattr(ts, "_capture_screen", fake_screen)
    out = ts.screenshot(source="screen", path="test shot.png")
    assert out.startswith("OK:")
    assert (tmp_path / "shots" / "test_shot.png").exists()  # пробелы → _
    assert ts.last_screenshot["name"] == "test_shot.png"


def test_screenshot_emulator_no_adb(tmp_path, monkeypatch):
    from harness.agent.tools import Toolset
    ts = Toolset(str(tmp_path), shots_dir=str(tmp_path / "shots"))
    monkeypatch.setattr(ts, "_adb_path", lambda: None)
    out = ts.screenshot(source="emulator")
    assert out.startswith("ERROR") and "adb" in out


def test_agent_stream_screenshot_image_event(tmp_path, monkeypatch):
    """screenshot → SSE-событие image + user-сообщение с image_path (не base64)."""
    from harness.agent.loop import Agent
    from harness.agent.tools import Toolset
    fb = FakeBackend()
    fb.tool_calls = [{"name": "screenshot",
                      "arguments": '{"source": "screen", "path": "shot.png"}'}]
    fb.reply = "На скриншоте всё видно."
    ts = Toolset(str(tmp_path), shots_dir=str(tmp_path / "shots"))
    monkeypatch.setattr(ts, "_capture_screen",
                        lambda out: (out.write_bytes(b"\x89PNG" + b"x" * 32), "")[1])
    agent = Agent(FakeRouter(fb), None, toolset=ts, system=None)
    events = list(agent.stream("сделай скрин", history=[], gate=None))
    types = [e["type"] for e in events]
    assert "image" in types and "tool_result" in types
    im = next(e for e in events if e["type"] == "image")
    assert im["name"] == "shot.png"
    done = events[-1]
    img_msgs = [m for m in done["messages"] if isinstance(m.get("content"), list)
                and any(p.get("type") == "image_path" for p in m["content"])]
    assert img_msgs, "в истории должна быть картинка путём (image_path)"
    # base64 в истории нет — сессия не раздувается
    assert "base64" not in json.dumps(done["messages"])


def test_inflate_images(tmp_path):
    from harness.backends.openai_compat import OpenAICompat
    png = tmp_path / "x.png"
    png.write_bytes(b"\x89PNG" + b"y" * 16)
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "вот скрин"},
        {"type": "image_path", "path": str(png)}]}]
    out = OpenAICompat._inflate_images(msgs)
    part = out[0]["content"][1]
    assert part["type"] == "image_url"
    assert part["image_url"]["url"].startswith("data:image/png;base64,")
    # оригинал не мутирован — сессия остаётся с путём
    assert msgs[0]["content"][1]["type"] == "image_path"
    # недоступный путь → текстовая заглушка, без падения
    msgs2 = [{"role": "user", "content": [{"type": "image_path", "path": "/nope/x.png"}]}]
    out2 = OpenAICompat._inflate_images(msgs2)
    assert out2[0]["content"][0]["type"] == "text"


def test_chat_tools_mode_smoke(env):
    """tools=true: событие start содержит tools, сессия сохранена (без вызовов тулзов)."""
    client, fb, cfg = env
    with client.stream("POST", "/api/chat",
                       json={"message": "привет", "model": "Fake-7B", "tools": True,
                             "session": "agent1"}) as r:
        body = r.read().decode()
    assert "event: start" in body and '"tools": true' in body
    assert "event: done" in body
    saved = json.loads((Path(cfg.data["server"]["sessions_dir"]) / "agent1.json").read_text())
    roles = [m["role"] for m in saved["messages"]]
    assert roles == ["user", "assistant"]
    assert "always_allow" in saved["meta"]  # per-session разрешения в meta


# --- Компакция (фаза 2: rolling context window, PLAN §3.1/§4) ---

def _agent_cfg(**over):
    from harness.config import Config
    a = {"max_steps": 5, "context_budget_tokens": 24000,
         "compress_keep_recent": 4, "compress_threshold_frac": 0.8}
    a.update(over)
    return Config({"agent": a})


def test_compress_threshold_window_and_fallback():
    """§4.2: порог = доля окна модели; окно неизвестно — откат к ctx_budget."""
    from harness.agent.loop import Agent
    a1 = Agent(FakeRouter(FakeBackend()), _agent_cfg(), ctx_window_fn=lambda mid: 128000)
    assert a1._compress_threshold("Fake-7B") == int(128000 * 0.8)  # 102400
    a2 = Agent(FakeRouter(FakeBackend()), _agent_cfg(), ctx_window_fn=lambda mid: 0)
    assert a2._compress_threshold("Fake-7B") == 24000  # окно неизвестно -> бюджет
    a3 = Agent(FakeRouter(FakeBackend()), _agent_cfg())  # ctx_window_fn вовсе нет
    assert a3._compress_threshold("Fake-7B") == 24000


def test_maybe_compress_fires_and_summarizes():
    from harness.agent.loop import Agent
    agent = Agent(FakeRouter(FakeBackend()), _agent_cfg(compress_threshold_frac=0.01),
                  ctx_window_fn=lambda mid: 2000,
                  summarizer=lambda text: "SUMMARY: old turns")
    big = "x" * 8000  # ~2000 токенов на сообщение
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(6):
        msgs.append({"role": "user", "content": f"q{i} " + big})
        msgs.append({"role": "assistant", "content": f"a{i} " + big})
    msgs.append({"role": "user", "content": "последний вопрос"})
    new, did, info = agent._maybe_compress(msgs, "Fake-7B")
    assert did, "компакция должна сработать (est > порога)"
    assert info["before"] > info["after"]
    assert info["threshold"] == 1024  # max(1024, 2000*0.01=20) — пол защиты
    joined = " ".join(str(m.get("content")) for m in new)
    assert "SUMMARY" in joined
    assert any("последний вопрос" in str(m.get("content", "")) for m in new)  # keep_recent


def test_maybe_compress_noop_when_small():
    from harness.agent.loop import Agent
    agent = Agent(FakeRouter(FakeBackend()), _agent_cfg(),
                  ctx_window_fn=lambda mid: 128000, summarizer=lambda t: "S")
    msgs = [{"role": "user", "content": "hi"}]
    new, did, info = agent._maybe_compress(msgs, "Fake-7B")
    assert not did and info is None and new is msgs


def test_summarize_fallback_chain():
    """summarizer (2B) -> текущая модель -> обрезка. Не бросает исключений."""
    from harness.agent.loop import Agent

    def boom(text):
        raise RuntimeError("2B недоступна")

    fb = FakeBackend()
    fb.reply = "FROM_MODEL"
    a1 = Agent(FakeRouter(FakeBackend()), _agent_cfg(), summarizer=lambda t: "FROM_SUMMARIZER")
    assert a1._summarize("text") == "FROM_SUMMARIZER"
    a2 = Agent(FakeRouter(fb), _agent_cfg(), summarizer=boom)  # саммаризатор падает
    assert a2._summarize("text", b=fb, mid="Fake-7B") == "FROM_MODEL"
    a3 = Agent(FakeRouter(FakeBackend()), _agent_cfg(), summarizer=None)  # ничего нет
    out = a3._summarize("y" * 5000, b=None, mid=None)
    assert "обрезано" in out and len(out) < 5000


def test_stream_emits_compaction_and_completes():
    """Приёмка (§3.1): сессия проходит точку компакции и доживает до done."""
    from harness.agent.loop import Agent
    fb = FakeBackend()
    fb.reply = "финальный ответ."
    agent = Agent(FakeRouter(fb), _agent_cfg(compress_threshold_frac=0.01),
                  toolset=None, system=None,
                  ctx_window_fn=lambda mid: 2000,
                  summarizer=lambda text: "SUMMARY")
    history = []
    for i in range(5):
        history.append({"role": "user", "content": "q " + "x" * 3000})
        history.append({"role": "assistant", "content": "a " + "x" * 3000})
    events = list(agent.stream("продолжи", history=history, gate=None))
    types = [e["type"] for e in events]
    assert "compaction" in types, "должно появиться событие compaction"
    assert types[-1] == "done", "сессия должна дожить до done (не оборваться)"
    comp = next(e for e in events if e["type"] == "compaction")
    assert comp["before"] > comp["after"] and comp["threshold"] >= 1024
    joined = " ".join(str(m.get("content")) for m in events[-1]["messages"])
    assert "SUMMARY" in joined  # старые turn'ы заменены саммари


def test_max_tokens_clamped_not_one():
    """Инвариант §4.4: max_tokens клампится окном, но никогда не в 1 (урок dsh §19)."""
    from harness.agent.loop import Agent
    fb = FakeBackend()
    fb.reply = "ok"
    agent = Agent(FakeRouter(fb), _agent_cfg(compress_threshold_frac=0.99),
                  toolset=None, system=None,
                  ctx_window_fn=lambda mid: 3000,
                  summarizer=lambda t: "S")
    history = [{"role": "user", "content": "q " + "x" * 4000},
               {"role": "assistant", "content": "a " + "x" * 2000}]
    list(agent.stream("go", history=history, gate=None, max_tokens=99999))
    calls = [c for c in fb.calls if c.get("stream")]
    assert calls, "модель должна быть вызвана"
    mt = calls[0]["max_tokens"]
    assert mt > 1, "max_tokens не должен клампиться в 1 (dsh §19)"
    assert mt <= 3000, "max_tokens не должен превышать окно"


def test_make_summarizer_uses_configured_model():
    """summarizer_model из конфига важнее auto_route.light_model."""
    from harness.server.app import make_summarizer
    fb = FakeBackend()
    cfg = Config({"agent": {"summarizer_model": "Fake-2B"},
                  "auto_route": {"light_model": "Fake-7B"}})
    make_summarizer(FakeRouter(fb), cfg)("text")
    assert fb.calls[-1]["model"] == "Fake-2B"
