"""PONY HARNESS server (PLAN фаза 1, M1): чат со стримингом, селектор моделей
и reasoning-уровней. Тонкий слой поверх существующего ядра: Router.resolve()
даёт бэкенд+модель, b.chat(stream=True) — итератор StreamChunk; здесь только
релейStreamChunk -> SSE + сессии + UI.

Запуск: `harness serve` (или `python -m harness.server.app` для отладки).
oMLX при этом должен быть запущен отдельно (RUNBOOK: только явная команда).
"""
import json
import logging
import threading
import time
from pathlib import Path

logger = logging.getLogger("harness.chat")
if not logger.handlers:  # uvicorn не роутит app-логгеры — свой handler в stdout
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[chat] %(message)s"))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import os
import pwd
from pathlib import Path

from ..agent.loop import Agent
from ..agent.session import SessionStore
from ..agent.tools import ApprovalGate, Toolset
from ..backends.base import BackendError, BackendUnavailable
from ..config import Config
from ..doctor import run_doctor
from ..route import classify as route_classify
from ..router import Router
from . import hf, omlxctl
from .reasoning import DEFAULT_BUDGETS, LEVELS, available_levels, budget_for, build_ctk, caps_for

STATIC = Path(__file__).resolve().parent / "static"


class ServerCtl:
    """Обёртка над omlxctl с фиксированным base_url (инъектируется в тесты)."""

    def __init__(self, base_url: str):
        self.base_url = base_url

    def start(self):
        return omlxctl.start(self.base_url)

    def stop(self):
        return omlxctl.stop(self.base_url)

    def status(self):
        return omlxctl.status(self.base_url)

SYSTEM_PROMPT = (
    "Ты — PONY HARNESS, локальный ассистент на Apple Silicon (oMLX/MLX). "
    "Отвечай по-русски, если пользователь не попросил иначе. Кратко и по делу. "
    "При анализе изображений опирайся ТОЛЬКО на то, что реально видно на картинке: "
    "не переноси на неё детали из истории переписки (предыдущие скриншоты и их "
    "описания) — это типичная ошибка VLM (confabulation). Нечитаемый текст — так "
    "и отметь, не угадывай его по контексту. "
    "Если инструменты недоступны в текущем режиме — НИКОГДА не имитируй их вызовы "
    "текстом (< tool_call>, function=…, tool_calls JSON и т.п.) и НЕ начинай "
    "«давай посмотрю / сейчас проанализирую» — это действие недоступно. "
    "Сразу либо ответь по имеющимся данным, либо попроси включить агентский режим (🛠)."
)

# Агентский режим: модель должна ЗНАТЬ про инструменты и вызывать их, а не
# narrate. Без этой инструкции слабая модель писала «я посмотрю» и стоп
# (поймано 26.12 в живом тесте: steps=1, ни одного tool_call).
AGENT_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    " У тебя есть инструменты: list_dir (каталог), read_file (файл), write_file, "
    "edit_file, search (поиск), run_shell (команды), calculator, screenshot. "
    "Чтобы посмотреть содержимое каталога — сразу вызови list_dir; "
    "чтобы прочитать файл — read_file. "
    "Чтобы сделать скриншот Android-эмулятора — screenshot(source='emulator'); "
    "экрана Mac — screenshot(source='screen'). Скриншот сразу увидишь ты сам "
    "(картинка придёт следующим сообщением) и сможешь его проанализировать — "
    "ничего скачивать и устанавливать не нужно. "
    "НИКОГДА не пиши команды текстом и не проси пользователя выполнить их сам — "
    "вызывай нужный инструмент сразу. Действуй, а не рассказывай. "
    "Скорость (замер 27.12: тулзы ≈ 2/3 времени сессии): независимые команды "
    "вызывай ПАРТИЕЙ за один ответ — несколько tool-вызовов исполнятся параллельно, "
    "это во много раз быстрее, чем по одной. Сложную программу пиши сразу целиком "
    "одним write_file и запускай одним run_shell, а не двадцатью мелкими шагами. "
    "У run_shell лимит 120 секунд: для долгих сборок/установок используй "
    "nohup <cmd> > /tmp/task.log 2>&1 & и читай лог следующим шагом."
)


def make_summarizer(router, cfg):
    """Саммаризатор для компакции (PLAN §3.1): лёгкая модель (2B, resident в памяти —
    FINDINGS §20), а не основная. В конфиге нет — auto_route.light_model, дальше —
    Qwen3.5-2B. Исключения тут не ловятся: у Agent._summarize есть цепочка откатов
    (текущая модель -> обрезка), сбой саммари не должен ронять агентскую петлю."""
    a = (cfg.agent if cfg else {}) or {}
    smodel = (a.get("summarizer_model")
              or ((cfg.auto_route if cfg else {}) or {}).get("light_model")
              or "Qwen3.5-2B-MLX-4bit")

    def summarize(text):
        b, mid = router.resolve(model=smodel)
        r = b.chat([{"role": "user", "content": text}], model=mid,
                   temperature=0.0, max_tokens=1024,
                   chat_template_kwargs={"enable_thinking": False})
        return r.content or ""

    return summarize


def create_app(cfg=None, router=None, omlx_ctl=None) -> FastAPI:
    cfg = cfg or Config.load()
    srv = cfg.data.get("server", {}) or {}
    router = router or Router(cfg)
    sessions = SessionStore(srv.get("sessions_dir")
                            or str(Path(cfg.agent.get("sessions_dir", ".")) / "web"))
    budgets = (srv.get("reasoning") or {}).get("budgets") or DEFAULT_BUDGETS
    cfg_caps = srv.get("model_caps") or {}
    params = srv.get("params") or {}
    ctl = omlx_ctl or ServerCtl((cfg.backends.get("omlx") or {}).get(
        "base_url", "http://127.0.0.1:8125/v1"))
    # base_url для admin API (без /v1): needed for HF endpoints
    omlx_base = ctl.base_url.replace("/v1", "") if ctl.base_url.endswith("/v1") else ctl.base_url

    # контекстные окна моделей из admin API oMLX (для строки «контекст» в UI);
    # кэш per-model: размер окна у модели статичен, обновляем только при промахе
    ctx_windows: dict = {}

    def ctx_window(mid: str) -> int:
        if mid not in ctx_windows:
            try:
                d = hf.admin_get(omlx_base, "/admin/api/models", timeout=5)
                for m in d.get("models") or []:
                    if m.get("id") and m.get("model_context_length"):
                        ctx_windows[m["id"]] = m["model_context_length"]
            except Exception:
                pass  # oMLX недоступен — просто не покажем контекст
        return ctx_windows.get(mid) or 0

    # реестр подтверждений инструментов (агентский режим): SSE-стрим ждёт решения,
    # POST /api/approval его устанавливает
    approvals = ApprovalGate()
    # «Всегда» per-session: живые множества (общие для SSE-стрима и POST) —
    # решение видно следующим needs_confirmation в том же запросе; при рестарте
    # восстанавливаются из meta сессии (always_allow)
    session_allows = {}
    # отмена генерации/действий (кнопка ■ в UI): session → Event.
    # POST /api/cancel ставит флаг; gen() проверяет между чанками/событиями.
    cancels = {}

    system_prompt = srv.get("system_prompt") or SYSTEM_PROMPT
    default_model = srv.get("default_model")
    if not default_model:
        # фолбэк: default-бэкенд роутера → его default_model (наш случай: oMLX)
        default_backend = cfg.router.get("default")
        if default_backend:
            try:
                default_model = cfg.backend_cfg(default_backend).get("default_model")
            except KeyError:
                pass

    app = FastAPI(title="PONY HARNESS", version="0.1.0")
    @app.middleware("http")
    async def no_store_cache(request, call_next):
        """Static без кеша: старый index.html + новый app.js = мёртвый UI
        (wire-up падает на отсутствующем элементе до инициализации)."""
        response = await call_next(request)
        p = request.url.path
        if p == "/" or p.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    # скриншоты агента (тулз screenshot): смонтированный каталог + путь для Toolset
    shots_dir = srv.get("screenshots_dir") or str(
        Path(__file__).resolve().parents[2] / "screenshots")
    Path(shots_dir).mkdir(parents=True, exist_ok=True)
    app.mount("/screenshots", StaticFiles(directory=shots_dir), name="screenshots")

    # --- вложения в чат: изображения + документы (текст/xlsx/pdf/pptx/docx) ---

    def _unique_path(dirpath, name):
        out = Path(dirpath) / name
        if out.exists():
            out = Path(dirpath) / f"{Path(name).stem}_{int(time.time())}{Path(name).suffix}"
        return out

    @app.post("/api/upload")
    async def upload_attachment(file: UploadFile = File(...)):
        """Приём вложения. Возвращает {name, kind, parts}:
        parts — готовые контент-части для сообщения модели:
        image → image_path; текст/таблицы/док → text; скан-PDF → image_path страниц."""
        from . import extract as ex
        name = file.filename or "upload"
        name = "".join(c if c.isalnum() or c in ".-_" else "_" for c in Path(name).name)
        kind = ex.kind_for(name)
        if not kind:
            return JSONResponse(
                {"error": f"формат не поддерживается: {name}. "
                          "Поддерживаются: изображения, txt/md/csv/код, xlsx, pdf, pptx, docx"},
                status_code=400)
        content = await file.read()
        if len(content) > 50 * 1024 * 1024:
            return JSONResponse({"error": "файл больше 50 МБ"}, status_code=413)
        src = _unique_path(shots_dir, name)
        try:
            src.write_bytes(content)
        except OSError as e:
            return JSONResponse({"error": f"не удалось сохранить: {e}"}, status_code=500)
        try:
            if kind == "image":
                parts = [{"type": "image_path", "path": str(src)}]
            elif kind == "text":
                parts = [{"type": "text", "text": f"📄 {name}:\n" + ex.extract_text(src)}]
            elif kind == "xlsx":
                parts = [{"type": "text", "text": f"📊 {name}:\n" + ex.extract_xlsx(src)}]
            elif kind == "docx":
                parts = [{"type": "text", "text": f"📄 {name}:\n" + ex.extract_docx(src)}]
            elif kind == "pptx":
                parts = [{"type": "text", "text": f"📑 {name}:\n" + ex.extract_pptx(src)}]
            elif kind == "pdf":
                text, imgs = ex.extract_pdf(src, Path(shots_dir), prefix=f"{src.stem}_")
                parts = ([{"type": "text", "text": f"📄 {name}:\n" + text}] if text else []) \
                    + [{"type": "image_path", "path": p} for p in imgs]
            else:  # noqa: unreachable — kind_for уже отфильтровал
                return JSONResponse({"error": "неизвестный формат"}, status_code=400)
        except Exception as e:  # noqa: BLE001 — битый файл/формат — не роняем сервер
            return JSONResponse(
                {"error": f"не удалось разобрать {name}: {type(e).__name__}: {e}"},
                status_code=422)
        return {"ok": True, "name": src.name, "kind": kind, "parts": parts}

    # --- страницы и статус ---

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(str(STATIC / "index.html"))

    @app.get("/api/status")
    def status():
        rows = []
        for name, ok, models_or_err in router.status():
            rows.append({"backend": name, "ok": ok,
                         "models": models_or_err if ok else None,
                         "error": None if ok else str(models_or_err)})
        return {"ok": any(r["ok"] for r in rows), "backends": rows}

    @app.get("/api/models")
    def models():
        """Список моделей + доступные reasoning-уровни (для селектора UI)."""
        out = []
        seen = set()
        for name, ok, models_or_err in router.status():
            if not ok or not isinstance(models_or_err, list):
                continue
            for mid in models_or_err:
                if mid in seen:
                    continue
                seen.add(mid)
                out.append({"id": mid,
                            "levels": available_levels(mid, cfg_caps),
                            "caps": caps_for(mid, cfg_caps),
                            "backend": name})
        return {"default": default_model, "levels": list(LEVELS), "models": out}

    # --- параметры (round-trip с config.json, PLAN M2) ---

    def current_params():
        ar = cfg.auto_route
        return {"temperature": params.get("temperature", 0.6),
                "max_tokens": params.get("max_tokens", 2048),
                "top_p": params.get("top_p", 1.0),
                "auto_route": bool(ar.get("enabled")),
                "light_model": ar.get("light_model"),
                "budgets": budgets}

    @app.get("/api/params")
    def get_params():
        return current_params()

    @app.put("/api/params")
    async def put_params(request: Request):
        body = await request.json()
        p = dict(params)
        errors = []
        if "temperature" in body:
            try:
                v = float(body["temperature"])
                if not 0.0 <= v <= 2.0:
                    raise ValueError
                p["temperature"] = v
            except (TypeError, ValueError):
                errors.append("temperature: число в [0, 2]")
        if "max_tokens" in body:
            try:
                v = int(body["max_tokens"])
                if not 1 <= v <= 131072:
                    raise ValueError
                p["max_tokens"] = v
            except (TypeError, ValueError):
                errors.append("max_tokens: целое в [1, 131072]")
        if "top_p" in body:
            try:
                v = float(body["top_p"])
                if not 0.0 < v <= 1.0:
                    raise ValueError
                p["top_p"] = v
            except (TypeError, ValueError):
                errors.append("top_p: число в (0, 1]")
        if errors:
            return JSONResponse({"errors": errors}, status_code=400)
        if "auto_route" in body:
            cfg.data.setdefault("auto_route", {})["enabled"] = bool(body["auto_route"])
        srv = cfg.data.setdefault("server", {})
        srv["params"] = p
        params.clear()
        params.update(p)
        saved = cfg.save()
        out = current_params()
        out["ok"] = True
        out["saved"] = saved
        return out

    # --- сервер oMLX: кнопки = явные команды (RUNBOOK) ---

    @app.get("/api/server/status")
    def server_status():
        return ctl.status()

    @app.post("/api/server/start")
    def server_start():
        return ctl.start()

    @app.post("/api/server/stop")
    def server_stop():
        return ctl.stop()

    # --- model manager: HF через admin API oMLX (PLAN фаза 2, M3) ---
    # без ключа: oMLX работает с skip_api_key_verification (loopback only).
    # 401 → hf.AdminError с подсказкой включить флаг (см. server/hf.py).

    @app.get("/api/hf/search")
    def hf_search(q: str = "", limit: int = 20, mlx_only: bool = True):
        # oMLX требует непустой q (400 иначе, даже пробел — замерено 26.12);
        # пустой запрос → тренды/recommended (полезный дефолт для «Найти»)
        if not q.strip():
            try:
                d = hf.admin_get(omlx_base, "/admin/api/hf/recommended",
                                 params={"mlx_only": str(mlx_only).lower()})
            except hf.AdminError as e:
                return JSONResponse({"error": str(e)}, status_code=502)
            items = d.get("trending") or d.get("recommended") or d.get("models") or []
            return {"models": items[:limit], "source": "recommended"}
        try:
            return hf.admin_get(omlx_base, "/admin/api/hf/search",
                                params={"q": q, "limit": limit,
                                        "mlx_only": str(mlx_only).lower()})
        except hf.AdminError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    @app.get("/api/hf/recommended")
    def hf_recommended(mlx_only: bool = True):
        try:
            return hf.admin_get(omlx_base, "/admin/api/hf/recommended",
                                params={"mlx_only": str(mlx_only).lower()})
        except hf.AdminError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    @app.get("/api/hf/model-info")
    def hf_model_info(repo_id: str):
        try:
            return hf.admin_get(omlx_base, "/admin/api/hf/model-info",
                                params={"repo_id": repo_id})
        except hf.AdminError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    @app.post("/api/hf/download")
    async def hf_download(request: Request):
        body = await request.json()
        repo_id = (body.get("repo_id") or "").strip()
        if not repo_id:
            return JSONResponse({"error": "нужен repo_id"}, status_code=400)
        try:
            return hf.admin_post(omlx_base, "/admin/api/hf/download",
                                 {"repo_id": repo_id, "files": body.get("files")})
        except hf.AdminError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    @app.get("/api/hf/tasks")
    def hf_tasks():
        try:
            return hf.admin_get(omlx_base, "/admin/api/hf/tasks")
        except hf.AdminError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    # --- локальные модели: явная загрузка/выгрузка в память (oMLX admin API) ---
    # load блокирует до завершения (~12 с для 35B), идемпотентен, 409 если уже
    # грузится. Выгрузка — ручной контроль правила «одна 35B в памяти» (FINDINGS §11).

    @app.post("/api/models/{model_id}/load")
    def model_load(model_id: str):
        try:
            return hf.admin_post(omlx_base,
                                 f"/admin/api/models/{model_id}/load", timeout=300)
        except hf.AdminError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    @app.post("/api/models/{model_id}/unload")
    def model_unload(model_id: str):
        try:
            return hf.admin_post(omlx_base,
                                 f"/admin/api/models/{model_id}/unload")
        except hf.AdminError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    # --- каталоги моделей на компьютере (oMLX model_dirs) ---
    # GET/POST через /admin/api/global-settings (model_dirs применяется на лету,
    # oMLX пересканирует каталоги — новые модели сразу в списке)

    @app.get("/api/model-dirs")
    def model_dirs_get():
        try:
            d = hf.admin_get(omlx_base, "/admin/api/global-settings")
            # в ответе model_dirs вложены в ключ "model" (замерено 26.12);
            # в запросе (POST) — плоское поле верхнего уровня
            m = d.get("model") or {}
            return {"model_dirs": m.get("model_dirs") or [],
                    "effective": m.get("effective_model_dirs") or []}
        except hf.AdminError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    @app.post("/api/model-dirs")
    async def model_dirs_set(request: Request):
        body = await request.json()
        dirs = [str(x).strip() for x in (body.get("model_dirs") or [])
                if str(x).strip()]
        if not dirs:
            return JSONResponse({"error": "нужен хотя бы один каталог"},
                                status_code=400)
        try:
            return hf.admin_post(omlx_base, "/admin/api/global-settings",
                                 {"model_dirs": dirs})
        except hf.AdminError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    # --- диагностика (общая с `harness doctor`) ---

    @app.get("/api/doctor")
    def doctor():
        rows = run_doctor(cfg)
        return {"checks": rows, "bad": sum(1 for r in rows if r["status"] != "OK")}

    # --- сессии ---

    @app.get("/api/sessions")
    def list_sessions():
        return [{"name": n, "updated": u, "messages": c, "title": t}
                for n, u, c, t in sessions.list()]

    @app.get("/api/sessions/{name}")
    def get_session(name: str):
        msgs = sessions.load(name)
        if msgs is None:
            return JSONResponse({"error": "сессия не найдена"}, status_code=404)
        # FIX: отдавать meta (включая model) — чтобы UI мог восстановить выбор модели
        meta = sessions.load_meta(name) or {}
        return {"name": name, "messages": msgs, "meta": meta}

    @app.delete("/api/sessions/{name}")
    def del_session(name: str):
        p = sessions._path(name)
        if p.exists():
            p.unlink()
            return {"ok": True}
        return JSONResponse({"error": "сессия не найдена"}, status_code=404)

    # --- подтверждения инструментов (агентский режим, фаза 2) ---

    @app.post("/api/approval")
    async def approval(request: Request):
        body = await request.json()
        aid = body.get("id") or ""
        decision = body.get("decision") or ""
        if decision not in ("once", "always", "deny"):
            return JSONResponse({"error": "decision: once|always|deny"},
                                status_code=400)
        info = approvals.info(aid)
        if info is None:
            return JSONResponse({"error": "запрос не найден или истёк"},
                                status_code=404)
        if decision == "always":
            # персистентное разрешение per-session: живое множество + meta сессии
            sess = info.get("session")
            if sess:
                live = session_allows.setdefault(sess, set())
                live.add(info["name"])
                try:
                    sessions.update_meta(sess, always_allow=sorted(live))
                except Exception:
                    pass  # персист best effort — живой сет уже обновлён
        approvals.decide(aid, decision)
        return {"ok": True}

    @app.post("/api/cancel")
    async def cancel(request: Request):
        """Останов генерации/агентских действий для сессии (кнопка ■)."""
        body = await request.json()
        sess = body.get("session") or "web"
        cancels.setdefault(sess, threading.Event()).set()
        return {"ok": True}

    # --- чат со стримингом (SSE) ---

    @app.post("/api/chat")
    async def chat(request: Request):
        body = await request.json()
        message = (body.get("message") or "").strip()
        # вложения: [{name, kind, parts}] (новый API) + shim для старого images[]
        attachments = body.get("attachments") or [
            {"name": i.get("name", ""), "kind": "image",
             "parts": [{"type": "image_path", "path": i.get("path", "")}]}
            for i in (body.get("images") or []) if i.get("path")]
        if not message and not attachments:
            return JSONResponse({"error": "пустое сообщение"}, status_code=400)
        history = body.get("history") or []
        # FIX: не подставлять default_model — уважать выбор пользователя из UI.
        # default_model подставляется только если UI явно отправил null (auto-route
        # или селектор пуст). Иначе пользователь выбрал MLX-4bit, а сервер молча
        # заменял на oQ4e-mtp из config.json.
        model = body.get("model")  # None если auto-route или пустой селектор
        level = body.get("reasoning") or "off"
        temperature = float(body.get("temperature", params.get("temperature", 0.6)))
        max_tokens = int(body.get("max_tokens", params.get("max_tokens", 2048)))
        top_p = body.get("top_p", params.get("top_p"))
        session_name = body.get("session") or "web"
        tools_mode = bool(body.get("tools"))  # агентский режим: тулзы + подтверждения
        if not tools_mode:
            # Тулзов нет — не показываем модели тулз-механику из истории: assistant
            # c tool_calls и tool-сообщения провоцируют имитацию вызовов текстом
            # (живой кейс 26.12: в истории сессии 46 tool_calls, запрос tools=False
            # → 35B написал «< tool_call>< function=list_dir>…» текстом вместо ответа).
            # Корень: после агентского хода клиент шлёт полную d.messages (app.js:678).
            clean = []
            for m in history:
                if m.get("role") == "tool":
                    continue
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    if m.get("content"):  # текстовая часть (если была) — оставляем
                        clean.append({"role": "assistant", "content": m["content"]})
                    continue
                clean.append(m)
            history = clean

        try:
            ctk = build_ctk(model, level, cfg_caps=cfg_caps)
            budget = budget_for(model, level, budgets=budgets, cfg_caps=cfg_caps)
            # FINDINGS §6: размышление съедает max_tokens — если бюджет больше
            # лимита, модель обрывается внутри thinking и ответ не приходит
            # (поймано живьём 26.12: «змейка на C++», high → бюджет 8192 >
            # max_tokens 2048; в сессии пустой ответ ассистента). Гарантируем:
            # лимит ≥ бюджет + запас на ответ (половина бюджета, но ≥ 1024).
            if budget:
                max_tokens = max(max_tokens, budget + max(1024, budget // 2))
            if tools_mode:
                # Агентский ход = thinking + вызов тулзов; 2048 из поля UI не
                # хватает — каждый ход обрывался finish_reason=length и петля
                # «прекращала работу», заставляя переспрашивать (10 обрывов по
                # 2048 токенам в логах oMLX за 26-27.12). Пол агентского режима:
                # 16k (у oMLX default max 32k, окно модели ~1M — запас огромный).
                max_tokens = max(max_tokens, 16384)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        def event(name, data):
            return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        def gen():
            nonlocal model
            # auto-route (тумблер в UI → config.json): лёгкие задачи → light-модель
            auto = None
            ar = cfg.auto_route
            # Агентский режим не понижаем до light: лёгкие модели ненадёжны с
            # тулзами (озвучивают намерение вместо вызова). resolve(model=None)
            # → default_model бэкенда (Qwen4-35B-A3B).
            if ar.get("enabled") and ar.get("light_model") and not tools_mode:
                verdict, _meta = route_classify(router, message, cfg)
                auto = verdict
                if verdict == "light":
                    model = ar["light_model"]
            # FIX: если model=None (auto-route или пустой селектор) — подставить default.
            # Иначе (пользователь явно выбрал) — не трогать.
            if not model:
                model = default_model
            try:
                b, mid = router.resolve(model=model)
            except (BackendUnavailable, BackendError, KeyError) as e:
                yield event("error", {"message": str(e)})
                return
            # диагностика: что реально пришло от клиента (модель/агент/сессия)
            logger.info("chat: model=%s tools=%s session=%s auto=%s",
                        mid, tools_mode, session_name, auto)
            yield event("start", {"model": mid, "backend": b.name,
                                  "reasoning": level, "auto": auto,
                                  "tools": tools_mode})
            # FINDINGS §11 guard: не более одной 35B в памяти. Если целевая модель
            # большая (35B-класс) и ещё не загружена, а в памяти уже висит другая
            # большая — выгружаем её: иначе oMLX молча грузит вторую 35B (~70 ГБ →
            # своп-трэшинг и перегрев MacBook, поймано 27.12 в живом UI).
            # 2B (роутер/суммаризатор) не трогаем — она маленькая и нужная.
            if b.name == "omlx":
                try:
                    adm = hf.admin_get(omlx_base, "/admin/api/models",
                                       timeout=5).get("models", [])
                    big = {m["id"] for m in adm
                           if (m.get("estimated_size") or 0) > 10 * 2**30}
                    loaded_big = {m["id"] for m in adm
                                  if m.get("loaded") and m["id"] in big}
                    if mid in big and mid not in loaded_big:
                        for other in sorted(loaded_big):
                            hf.admin_post(omlx_base,
                                          f"/admin/api/models/{other}/unload",
                                          timeout=60)
                            logger.info("§11 guard: unloaded %s to free memory for %s",
                                        other, mid)
                except Exception as e:  # guard best-effort: чат из-за него не роняем
                    logger.warning("§11 guard skipped: %s", e)
            answer_parts, think_parts = [], []
            finish = ""
            usage = {}
            metrics = {}
            steps = 0
            new_history = None
            t0 = time.time()
            # отмена (■): свежий Event на запрос; clear — старт без следов прошлого
            cancel_ev = cancels.setdefault(session_name, threading.Event())
            cancel_ev.clear()
            cancelled = False
            try:
                # пользовательское сообщение с вложениями: части text + image_path.
                # Строится ДО ветки tools_mode — агентский режим раньше передавал
                # только text (agent.stream(message, ...)), отбрасывая attachments:
                # документ «не доходил» до модели (живой кейс: GigaScope.pdf → «не вижу вложения»).
                user_content = []
                if message:
                    user_content.append({"type": "text", "text": message})
                for att in attachments:
                    for p in (att.get("parts") or []):
                        if p.get("type") == "image_path" and p.get("path"):
                            user_content.append({"type": "image_path", "path": p["path"]})
                        elif p.get("type") == "text":
                            user_content.append({"type": "text", "text": p["text"]})

                if tools_mode:
                    # Агентский режим (фаза 2): Agent.stream + гейт подтверждений.
                    # Полный доступ (выбор пользователя: подтверждения вместо
                    # песочницы): корень — реальный домашний каталог; запись/исполнение
                    # (write_file/edit_file/run_shell) идут через гейт.
                    # pwd, а не Path.home(): HOME может быть подменён окружением запуска
                    # (поймано 26.12: сервер из терминала → sandbox стал project-директорией,
                    # и list_dir('/Users/alexander/GTA') отвалился с PermissionError).
                    # «Всегда» — per-session: живой сет + восстановление из meta.
                    live_allow = session_allows.setdefault(session_name, set())
                    if not live_allow:
                        try:
                            meta = sessions.load_meta(session_name) or {}
                            live_allow.update(meta.get("always_allow") or [])
                        except Exception:
                            pass
                    perms = {**(cfg.data.get("permissions") or {}), "allow": live_allow}
                    toolset = Toolset(pwd.getpwuid(os.getuid()).pw_dir,
                                      permissions=perms, shots_dir=shots_dir,
                                      shell_timeout=(cfg.agent.get("shell_timeout") or 120))
                    agent = Agent(router, cfg, toolset=toolset,
                                  system=AGENT_SYSTEM_PROMPT,
                                  summarizer=make_summarizer(router, cfg),
                                  ctx_window_fn=ctx_window)
                    # user_content (текст + вложения) вместо голого message — иначе
                    # attachments теряются в агентском режиме
                    agent_user = user_content[0]["text"] if (len(user_content) == 1
                                and user_content[0]["type"] == "text") else (
                                user_content if user_content else message)
                    for sev in agent.stream(agent_user, model=model,
                                            temperature=temperature,
                                            max_tokens=max_tokens, top_p=top_p,
                                            ctk=ctk, thinking_budget=budget,
                                            history=history, gate=approvals,
                                            session=session_name):
                        if cancel_ev.is_set():
                            cancelled = True
                            break
                        t = sev["type"]
                        if t == "text":
                            answer_parts.append(sev["text"])
                            yield event("token", {"text": sev["text"]})
                        elif t == "reasoning":
                            think_parts.append(sev["text"])
                            yield event("reasoning", {"text": sev["text"]})
                        elif t == "tool_call":
                            yield event("tool_call", {"id": sev["id"], "name": sev["name"],
                                                      "arguments": sev["arguments"]})
                        elif t == "approval":
                            yield event("approval", {"id": sev["id"], "name": sev["name"],
                                                     "arguments": sev["arguments"]})
                        elif t == "tool_result":
                            yield event("tool_result", {"id": sev["id"], "name": sev["name"],
                                                        "ok": sev["ok"],
                                                        "output": sev["output"]})
                        elif t == "image":
                            # скриншот агента: картинка в чат (src=/screenshots/<name>)
                            yield event("image", {"name": sev["name"], "path": sev["path"]})
                        elif t == "compaction":
                            # rolling context (PLAN §3.1): старые turn'ы заменены саммари 2B
                            yield event("compaction", {"before": sev["before"],
                                                       "after": sev["after"],
                                                       "threshold": sev["threshold"]})
                        elif t == "done":
                            finish = sev["result"].finish_reason or ""
                            usage = sev["result"].usage or {}
                            metrics = sev["result"].metrics or {}
                            steps = sev["steps"]
                            new_history = sev["messages"]
                else:
                    if not user_content:
                        user_msg = {"role": "user", "content": message}
                    elif len(user_content) == 1 and user_content[0]["type"] == "text":
                        user_msg = {"role": "user", "content": user_content[0]["text"]}
                    else:
                        user_msg = {"role": "user", "content": user_content}
                    messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) \
                        + list(history) + [user_msg]
                    chunks = b.chat(messages, model=mid, temperature=temperature,
                                    max_tokens=max_tokens, top_p=top_p, stream=True,
                                    chat_template_kwargs=ctk, thinking_budget=budget)
                    for ch in chunks:
                        if cancel_ev.is_set():
                            cancelled = True
                            break
                        if ch.reasoning:
                            think_parts.append(ch.reasoning)
                            yield event("reasoning", {"text": ch.reasoning})
                        if ch.content:
                            answer_parts.append(ch.content)
                            yield event("token", {"text": ch.content})
                        if ch.finish_reason:
                            finish = ch.finish_reason
                        if ch.usage:
                            usage = ch.usage
                    metrics = b.extract_metrics(usage) if hasattr(b, "extract_metrics") else {}
                    # append-only: полная история + новый ответ, сессия перезаписывается атомарно
                    # user_msg уже содержит вложения (image_path) — сохраняем как есть
                    new_history = list(history) + [
                        user_msg,
                        {"role": "assistant", "content": "".join(answer_parts)},
                    ]
            except (BackendError, BackendUnavailable) as e:
                yield event("error", {"message": str(e)})
                return
            except Exception as e:  # noqa: BLE001 — в SSE всё наружу событием
                yield event("error", {"message": f"{type(e).__name__}: {e}"})
                return
            if cancelled:
                finish = "cancelled"
            if new_history is None:
                # отмена в агентском режиме (done не пришёл): сохраняем частичную историю
                new_history = list(history) + [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": "".join(answer_parts)},
                ]
            # заполнение контекстного окна: prompt (вся история) + completion
            used = (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
            win = ctx_window(mid)
            if used and win:
                metrics["ctx_used"] = used
                metrics["ctx_total"] = win
            try:
                sessions.save(session_name, new_history,
                              meta={"model": mid, "reasoning": level, "updated_iso":
                                    time.strftime("%Y-%m-%dT%H:%M:%S"),
                                    "always_allow": sorted(session_allows.get(session_name, ()))})
            except Exception:
                pass  # сессия — best effort, чат не роняем
            yield event("done", {"finish_reason": finish, "metrics": metrics,
                                 "steps": steps,
                                 "elapsed_s": round(time.time() - t0, 2),
                                 "messages": new_history})

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    # --- eval в UI (FINDINGS §11: строго одна модель за прогон) ---
    # Пргон — фоновый поток; прогресс в eval_state, фронт поллит /api/eval/status.
    # Итог каждого прогона сохраняется в bench/EVAL_UI/<ts>_<model>.json;
    # сравнение моделей строится по истории прогонов (не по двум моделям сразу).
    eval_state = {"running": False, "cancel": False, "model": None, "total": 0,
                  "done": 0, "passed": 0, "current": None, "results": [],
                  "started": None, "error": None, "saved": None}
    REPO = Path(__file__).resolve().parents[3]
    EVAL_DIR = REPO / "bench" / "EVAL_UI"

    def _eval_bg(model, tasks):
        from ..eval import run_eval, scorecard
        try:
            def on_result(row):
                eval_state["done"] += 1
                eval_state["passed"] += int(row["passed"])
                eval_state["current"] = row["id"]
                eval_state["results"].append(row)

            results = run_eval(router, [model], tasks,
                               raw_dir=str(EVAL_DIR / "raw"), verbose=False,
                               on_result=on_result,
                               cancel=lambda: eval_state["cancel"])
            ts = time.strftime("%Y%m%d_%H%M%S")
            EVAL_DIR.mkdir(parents=True, exist_ok=True)
            _, cats, table = scorecard(results)
            tps = [r["gen_tps"] for r in results if r.get("gen_tps")]
            run = {"ts": ts, "model": model, "total": len(results),
                   "passed": sum(r["passed"] for r in results),
                   "cats": {c: [table[(model, c)][0], table[(model, c)][1]] for c in cats},
                   "avg_tps": round(sum(tps) / len(tps), 1) if tps else None,
                   "partial": eval_state["cancel"], "results": results}
            name = f"{ts}_{model.replace('/', '_')}.json"
            (EVAL_DIR / name).write_text(json.dumps(run, ensure_ascii=False, indent=1))
            eval_state["saved"] = name
        except Exception as e:
            logger.exception("eval failed")
            eval_state["error"] = str(e)
        finally:
            eval_state["running"] = False
            eval_state["current"] = None

    @app.post("/api/eval/start")
    async def eval_start(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        if eval_state["running"]:
            return JSONResponse({"error": "eval уже выполняется"}, status_code=409)
        model = body.get("model")
        cats = body.get("cats") or None
        # §11-гард: если в oMLX загружена другая модель — отказ (две 35B рядом
        # дают своп-трэшинг и деградацию ответов)
        try:
            st = ctl.status()
            loaded = [m for m in (st.get("models") or []) if m.get("loaded")]
        except Exception:
            return JSONResponse(
                {"error": "oMLX недоступен — запустите сервер (RUNBOOK: omlx-serve)"},
                status_code=503)
        if not model:
            model = loaded[0]["id"] if loaded else None
        if not model:
            return JSONResponse({"error": "сначала загрузите модель (oMLX пуст)"},
                                status_code=400)
        if loaded and loaded[0]["id"] != model:
            return JSONResponse(
                {"error": f"§11: загружена {loaded[0]['id']} — сначала выгрузите её, "
                          f"затем запускайте eval {model}"}, status_code=409)
        from ..eval import TASKS
        tasks = [t for t in TASKS if not cats or t["cat"] in cats]
        if not tasks:
            return JSONResponse({"error": "нет задач для выбранных категорий"},
                                status_code=400)
        eval_state.update(running=True, cancel=False, model=model, total=len(tasks),
                          done=0, passed=0, current=None, results=[],
                          started=time.time(), error=None, saved=None)
        threading.Thread(target=_eval_bg, args=(model, tasks), daemon=True).start()
        return {"ok": True, "model": model, "total": len(tasks)}

    @app.get("/api/eval/status")
    def eval_status():
        s = dict(eval_state)
        s["elapsed"] = round(time.time() - s["started"], 1) if s["started"] else None
        return s

    @app.post("/api/eval/cancel")
    def eval_cancel():
        if eval_state["running"]:
            eval_state["cancel"] = True
            return {"ok": True, "note": "остановка после текущей задачи"}
        return {"ok": False}

    @app.get("/api/eval/tasks")
    def eval_tasks():
        from ..eval import TASKS
        cats = {}
        for t in TASKS:
            cats[t["cat"]] = cats.get(t["cat"], 0) + 1
        return {"cats": cats, "total": len(TASKS)}

    @app.get("/api/eval/history")
    def eval_history():
        out = []
        if EVAL_DIR.exists():
            for f in sorted(EVAL_DIR.glob("*.json"), reverse=True)[:30]:
                try:
                    r = json.loads(f.read_text())
                    out.append({k: r.get(k) for k in
                                ("ts", "model", "total", "passed", "cats",
                                 "avg_tps", "partial")})
                except Exception:
                    continue
        return out

    return app


if __name__ == "__main__":  # отладка: python -m harness.server.app
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=8300)
