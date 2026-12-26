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
                           "ctk": chat_template_kwargs, "budget": thinking_budget})
        if self.fail:
            raise BackendUnavailable(self.fail)
        if self._is_classifier(messages):
            return ChatResult(content=self.route_reply, finish_reason="stop")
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
