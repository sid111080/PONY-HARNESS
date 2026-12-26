"""Слой 2: роутер моделей и бэкендов — явные override, реестр моделей, failover."""
from .backends.base import Backend, BackendError, BackendUnavailable
from .backends.magnitude import MagnitudeBackend
from .backends.omlx import OMLXBackend
from .backends.openai_compat import OpenAICompat
from .config import load_admin_key

TYPES = {
    "openai_compat": OpenAICompat,
    "omlx": OMLXBackend,
    "magnitude": MagnitudeBackend,
}


class Router:
    def __init__(self, cfg):
        self.cfg = cfg
        self._cache = {}

    def _make(self, name: str) -> Backend:
        if name not in self._cache:
            bc = self.cfg.backend_cfg(name)
            cls = TYPES.get(bc.get("type", "openai_compat"))
            if cls is None:
                raise KeyError(f"Неизвестный type '{bc.get('type')}' у бэкенда '{name}'")
            b = cls(bc)
            b.name = name
            # oMLX после setup-api-key требует ключ и на /v1-эндпоинтах.
            # Ключ живёт в .omlx_admin_key рядом с config.json (gitignore) —
            # инжектим in-memory, в config.json (под git) секрет не кладём.
            if bc.get("type") == "omlx" and not b.api_key:
                b.api_key = load_admin_key(self.cfg) or ""
            self._cache[name] = b
        return self._cache[name]

    def resolve(self, backend=None, model=None):
        """-> (Backend, model_id).

        Приоритет: явный backend (строгий, без fallback) > реестр моделей > default.
        """
        r = self.cfg.router
        if backend:
            b = self._make(backend)
            if not b.health():
                hint = b.hint() if hasattr(b, "hint") else f"{b.base_url} не отвечает"
                raise BackendUnavailable(f"Бэкенд '{backend}' недоступен: {hint}")
            mid = model or b.default_model()
            if not mid:
                raise BackendError(f"'{backend}' жив, но моделей нет")
            return b, mid
        if model and model in r.get("models", {}):
            b = self._make(r["models"][model])
            if b.health():
                return b, model
        b = self._make(r.get("default", "omlx"))
        if not b.health():
            hint = b.hint() if hasattr(b, "hint") else f"{b.base_url} не отвечает"
            raise BackendUnavailable(f"Дефолтный бэкенд '{r.get('default')}' недоступен: {hint}")
        mid = model or b.default_model()
        if not mid:
            raise BackendError("Дефолтный бэкенд жив, но моделей нет")
        return b, mid

    def status(self) -> list:
        """[(name, ok, models_or_error)] — для `harness models`."""
        rows = []
        for name in self.cfg.backends:
            try:
                b = self._make(name)
                ok = b.health()
                rows.append((name, ok, b.models() if ok else []))
            except Exception as e:
                rows.append((name, False, [f"ошибка: {e}"]))
        return rows
