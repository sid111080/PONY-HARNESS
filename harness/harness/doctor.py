"""Диагностика окружения (ТЗ §3.5): конфиг, бэкенды, oMLX, кэш, память, диск.

Единый источник для CLI (`harness doctor`) и UI (`GET /api/doctor`).
run_doctor(cfg) -> [{"status": "OK"|"WARN"|"FAIL", "msg": str, "hint": str}]
"""
import json as _json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from .config import load_admin_key


def _headers_for(cfg, name, bc) -> dict:
    """oMLX после setup-api-key требует ключ и на /v1 (FINDINGS §20.7) —
    без него doctor даёт ложное «бэкенд недоступен» (поймано 26.12)."""
    key = bc.get("api_key") or (load_admin_key(cfg) if name == "omlx" else "")
    return {"Authorization": f"Bearer {key}"} if key else {}


def run_doctor(cfg) -> list:
    rows = []

    def add(status, msg, hint=""):
        rows.append({"status": status, "msg": msg, "hint": hint if status != "OK" else ""})

    # --- конфиг и бэкенды ---
    try:
        add("OK", f"конфиг: {len(cfg.backends)} бэкендов: {', '.join(cfg.backends)}")
    except Exception as e:
        add("FAIL", f"конфиг не читается: {e}", "проверьте harness/config.json")
        return rows
    for name, bc in cfg.backends.items():
        url = (bc.get("base_url") or "").rstrip("/")
        if not url:
            add("WARN", f"{name}: нет base_url")
            continue
        try:
            req = urllib.request.Request(url + "/models",
                                         headers=_headers_for(cfg, name, bc))
            with urllib.request.urlopen(req, timeout=2) as r:
                ids = [m.get("id", "?") for m in _json.loads(r.read()).get("data", [])]
            add("OK", f"{name}: доступен, моделей: {len(ids)}")
        except Exception:
            add("WARN", f"{name}: {url} недоступен",
                "запустите сервер по RUNBOOK.md (или кнопкой «Пуск» в UI)")

    # --- auto-route ---
    ar = cfg.auto_route
    if ar.get("light_model"):
        add("OK", f"auto-route: {'вкл' if ar.get('enabled') else 'выкл'} "
                  f"(light: {ar['light_model']})")

    # --- загруженные модели oMLX ---
    if "omlx" in cfg.backends:
        try:
            _base = (cfg.backends["omlx"].get("base_url") or "").rstrip("/")
            _req = urllib.request.Request(
                _base + "/models/status",
                headers=_headers_for(cfg, "omlx", cfg.backends["omlx"]))
            with urllib.request.urlopen(_req, timeout=3) as r:
                _ms = _json.loads(r.read()).get("models", [])
            _loaded = [m for m in _ms if m.get("loaded")]
            if _loaded:
                _parts = [f"{m.get('id', '?')} "
                          f"({(m.get('actual_size') or m.get('resident_estimated_size') or 0) / 2**30:.1f} GB)"
                          for m in _loaded]
                add("OK", "модели oMLX загружены: " + ", ".join(_parts))
            else:
                add("WARN", "oMLX жив, но модели не загружены (ленивая загрузка)",
                    "первый запрос прогреет модель: 35B ~12 с, 2B ~1–4 с")
        except Exception:
            pass

    # --- процесс oMLX ---
    try:
        r = subprocess.run(["pgrep", "-f", "omlx serve"], capture_output=True, text=True)
        if r.stdout.strip():
            add("OK", "процесс oMLX-сервера работает")
        else:
            add("WARN", "oMLX-сервер не запущен",
                "RUNBOOK.md: запуск по явной команде (кнопка «Пуск» в UI — тоже явная команда)")
    except Exception:
        pass

    # --- SSD-кэш ---
    candidates = [Path(os.path.expanduser("~/omlx-cache")),
                  Path(__file__).resolve().parents[2].parent / "omlx-cache"]
    cache = next((c for c in candidates if c.exists()), None)
    if cache:
        add("OK", f"SSD-кэш: {cache} существует")
    else:
        add("WARN", "SSD-кэш отсутствует (~/omlx-cache)",
            "добавьте --paged-ssd-cache-dir в пресет запуска")

    # --- память ---
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        pages = {}
        for l in out.splitlines():
            if l.startswith("Pages") and ":" in l:
                try:
                    pages[l.split(":")[0].strip()] = int(l.split(":")[1].strip().rstrip("."))
                except ValueError:
                    pass
        free_gb = pages.get("Pages free", 0) * 16384 / 1e9
        add("OK" if free_gb > 10 else "WARN", f"свободная память: {free_gb:.1f} GB",
            "" if free_gb > 10 else "закройте тяжёлые приложения перед запуском модели")
    except Exception:
        pass

    # --- диск ---
    du = shutil.disk_usage("/")
    add("OK" if du.free > 30e9 else "FAIL", f"диск: свободно {du.free / 1e9:.0f} GB",
        "" if du.free > 30e9 else "нужно ≥30 GB под модели/кэш")

    return rows
