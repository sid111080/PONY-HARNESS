"""oMLX admin HF API — прокси для model manager'а (PLAN фаза 2, M3).

Аутентификация: при первом запуске oMLX открывает POST /admin/api/setup-api-key
(только loopback — см. omlx/admin/routes.py). Harness генерирует ключ, кладёт
его в файл .omlx_admin_key рядом с config.json (chmod 600, в gitignore) и
дальше ходит с Bearer-токеном. Если ключ задан externally (admin UI oMLX) —
положите его в .omlx_admin_key вручную.

Эндпоинты oMLX (схемы из openapi.json, 26.12):
  GET  /admin/api/hf/search?q&sort&limit&mlx_only&model_format&min_params&...
  GET  /admin/api/hf/recommended?mlx_only&model_format
  GET  /admin/api/hf/model-info?repo_id
  POST /admin/api/hf/download  {repo_id, hf_token?, files?}
  GET  /admin/api/hf/tasks
"""
import json
import secrets
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

KEY_FILENAME = ".omlx_admin_key"


class AdminError(RuntimeError):
    pass


def key_path(cfg) -> Path:
    """Файл ключа: рядом с config.json (или в пакете, если conf без пути)."""
    base = getattr(cfg, "path", None)
    base = Path(base).parent if base else Path(__file__).resolve().parents[1]
    return base / KEY_FILENAME


def load_key(cfg):
    try:
        txt = key_path(cfg).read_text().strip()
        return txt or None
    except Exception:
        return None


def save_key(cfg, key: str):
    p = key_path(cfg)
    p.write_text(key)
    try:
        p.chmod(0o600)
    except Exception:
        pass


def ensure_admin_key(cfg, base_url: str, timeout: int = 15):
    """Ключ admin API: из файла, либо first-run setup. None — если ключ
    уже задан в oMLX ( externally) и мы его не знаем."""
    key = load_key(cfg)
    if key:
        return key
    new_key = "pony-" + secrets.token_urlsafe(24)
    try:
        _request(base_url, "/admin/api/setup-api-key", method="POST",
                 body={"api_key": new_key, "api_key_confirm": new_key}, timeout=timeout)
    except AdminError as e:
        if "already configured" in str(e):
            return None
        raise
    save_key(cfg, new_key)
    return new_key


def _request(base_url: str, path: str, *, method="GET", body=None, key=None,
             params=None, timeout=60):
    url = base_url.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:200]
        except Exception:
            pass
        raise AdminError(f"HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        raise AdminError(f"oMLX недоступен ({base_url}): {e}") from e
    except json.JSONDecodeError as e:
        raise AdminError(f"oMLX вернул не-JSON: {e}") from e


def admin_get(base_url, key, path, params=None, timeout=60):
    return _request(base_url, path, method="GET", key=key, params=params, timeout=timeout)


def admin_post(base_url, key, path, body=None, timeout=120):
    return _request(base_url, path, method="POST", body=body, key=key, timeout=timeout)
