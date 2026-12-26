"""Управление процессом oMLX из UI (PLAN M2): пуск/стоп по явной команде.

Правило RUNBOOK: oMLX запускается ТОЛЬКО по явной команде — кнопка «Пуск» в UI
и есть такая команда (автоматического запуска здесь нет и быть не должно).
Пресет запуска — единый источник: backends.omlx.OMLXBackend.SERVE_PRESET.
"""
import os
import pwd
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from ..backends.omlx import OMLXBackend


def _home() -> Path:
    """Реальный домашний каталог из системы, а не из $HOME.

    $HOME может указывать в другое место (контейнеры, обёртки запуска) —
    тогда пресет с ~ разваливается (замерено 26.12: HOME=каталог проекта →
    FileNotFoundError на .venvs-omlx). pwd.getpwuid даёт системный home.
    """
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except Exception:
        return Path.home()


def _port_of(base_url: str) -> int:
    try:
        return int(base_url.rsplit(":", 1)[-1].rstrip("/"))
    except Exception:
        return 8125


def _pids_on_port(port: int) -> list:
    try:
        out = subprocess.run(["lsof", "-ti", f":{port}"],
                             capture_output=True, text=True, timeout=5).stdout
        return [int(p) for p in out.split()]
    except Exception:
        return []


def is_running(base_url: str, api_key: str = "") -> bool:
    """Жив ли oMLX: канонически /v1/models (после setup-api-key требует ключ),
    фолбэк — публичный /health (жив, даже если ключ не подставлен)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        req = urllib.request.Request(root + "/v1/models")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status == 200
    except Exception:
        pass
    try:
        with urllib.request.urlopen(root + "/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def start(base_url: str, log_path: str | None = None, api_key: str = "") -> dict:
    """Запуск oMLX по RUNBOOK-пресету. Идемпотентно: если жив — просто сообщаем."""
    if is_running(base_url, api_key):
        return {"ok": True, "already_running": True,
                "msg": "oMLX уже запущен"}
    home = _home()
    cmd = shlex.split(OMLXBackend({"base_url": base_url}).serve_preset())
    cmd = [c.replace("~", str(home)) if c.startswith("~") else c for c in cmd]
    log = Path(log_path) if log_path else home / ".omlx" / "logs" / "omlx_serve_ui.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    # Чистое окружение для ребёнка:
    # - PYTHONPATH с "."/относительными путями может затенить пакет omlx
    #   каталогом-репозиторием (namespace package → ImportError __version__;
    #   замерено 26.12);
    # - HOME фиксируем системным: oMLX резолвит .omlx (settings, model_settings,
    #   stats) по $HOME — без фикса инстанс с кнопки и ручной запуск из терминала
    #   читали бы РАЗНЫЕ конфиги (замерено 26.12).
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env["HOME"] = str(home)
    with open(log, "a") as fh:
        fh.write(f"\n=== PONY HARNESS UI start {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=fh, stdin=subprocess.DEVNULL,
                                start_new_session=True, cwd=str(home), env=env)
    # ждём поднятия до 20 с
    for _ in range(40):
        time.sleep(0.5)
        if is_running(base_url, api_key):
            return {"ok": True, "pid": proc.pid, "log": str(log),
                    "msg": f"oMLX запущен (pid {proc.pid}), лог: {log}"}
    return {"ok": False, "pid": proc.pid,
            "msg": f"процесс запущен (pid {proc.pid}), но API не ответил за 20 с — смотрите {log}"}


def stop(base_url: str) -> dict:
    """Мягкая остановка: SIGTERM процессу на порту; ждём до 10 с."""
    port = _port_of(base_url)
    pids = _pids_on_port(port)
    if not pids:
        return {"ok": True, "msg": "oMLX не запущен — останавливать нечего"}
    for pid in pids:
        try:
            import os
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(20):
        time.sleep(0.5)
        if not _pids_on_port(port):
            return {"ok": True, "msg": f"oMLX остановлен (pids: {', '.join(map(str, pids))})"}
    return {"ok": False, "msg": "процесс не завершился за 10 с — возможно, нужен SIGKILL"}


def status(base_url: str, api_key: str = "") -> dict:
    """Короткая сводка для UI: жив ли, pid, загруженные модели.

    api_key: после setup-api-key oMLX требует ключ и на /v1 (замерено 26.12)."""
    port = _port_of(base_url)
    pids = _pids_on_port(port)
    out = {"running": bool(pids), "pids": pids}
    if is_running(base_url, api_key):
        try:
            req = urllib.request.Request(base_url.rstrip("/") + "/models/status")
            if api_key:
                req.add_header("Authorization", f"Bearer {api_key}")
            with urllib.request.urlopen(req, timeout=3) as r:
                import json as _json
                ms = _json.loads(r.read()).get("models", [])
            out["models"] = [{"id": m.get("id"),
                              "loaded": m.get("loaded"),
                              "size_gb": round((m.get("actual_size") or 0) / 2**30, 1)}
                             for m in ms]
            # размеры всех моделей из admin API: /v1/models/status отдаёт
            # actual_size=0 для незагруженных, admin /models — полный размер
            # файла на диске (замерено 26.12)
            if api_key and out.get("models"):
                try:
                    root = base_url.rstrip("/")
                    root = root[:-3] if root.endswith("/v1") else root
                    req2 = urllib.request.Request(root + "/admin/api/models")
                    req2.add_header("Authorization", f"Bearer {api_key}")
                    with urllib.request.urlopen(req2, timeout=3) as r2:
                        adm = _json.loads(r2.read()).get("models", [])
                    sizes = {m.get("id"): m.get("actual_size") or 0 for m in adm}
                    for entry in out["models"]:
                        sz = sizes.get(entry["id"])
                        if sz:
                            entry["size_gb"] = round(sz / 2**30, 1)
                except Exception:
                    pass
        except Exception:
            pass
    return out
