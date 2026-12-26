"""oMLX admin HF API — прокси для model manager'а (PLAN фаза 2, M3).

Аутентификация: не нужна. oMLX работает в локальном режиме (loopback only)
с skip_api_key_verification=true в settings.json — admin API и /v1 открыты
без ключа (включено 26.12). Старая схема с .omlx_admin_key удалена: локальный
ключ только создавал трение (протухший ключ в файле + закрытый setup-api-key
= модель-менеджер в тупике). 401 теперь означает «флаг выключен» — hf
подскажет, где его включить.

Эндпоинты oMLX (схемы из openapi.json, 26.12):
  GET  /admin/api/hf/search?q&sort&limit&mlx_only&model_format&min_params&...
  GET  /admin/api/hf/recommended?mlx_only&model_format
  GET  /admin/api/hf/model-info?repo_id
  POST /admin/api/hf/download  {repo_id, hf_token?, files?}
  GET  /admin/api/hf/tasks
"""
import json
import urllib.error
import urllib.parse
import urllib.request

class AdminError(RuntimeError):
    pass


def _request(base_url: str, path: str, *, method="GET", body=None,
             params=None, timeout=60):
    url = base_url.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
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
        if e.code == 401:
            raise AdminError(
                "HTTP 401: oMLX требует admin key — включите "
                "skip_api_key_verification в настройках oMLX (Security); "
                "локальный режим (loopback) работает без ключа") from e
        raise AdminError(f"HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        raise AdminError(f"oMLX недоступен ({base_url}): {e}") from e
    except json.JSONDecodeError as e:
        raise AdminError(f"oMLX вернул не-JSON: {e}") from e


def admin_get(base_url, path, params=None, timeout=60):
    return _request(base_url, path, method="GET", params=params, timeout=timeout)


def admin_post(base_url, path, body=None, timeout=120):
    return _request(base_url, path, method="POST", body=body, timeout=timeout)
