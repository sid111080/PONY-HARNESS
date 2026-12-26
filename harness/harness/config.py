"""Конфигурация: JSON-файл + переопределение переменной окружения HARNESS_CONFIG."""
import json
import os
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.json"


class Config:
    def __init__(self, data: dict, path=None):
        self.data = data
        self.path = Path(path) if path else None

    @classmethod
    def load(cls, path=None) -> "Config":
        p = Path(path or os.environ.get("HARNESS_CONFIG") or DEFAULT_CONFIG)
        if not p.exists():
            raise FileNotFoundError(f"Нет конфига: {p}")
        return cls(json.loads(p.read_text()), path=p)

    def save(self) -> bool:
        """Атомарная запись в файл, откуда конфиг загружен. False если пути нет
        (конфиг собран из dict в памяти — например, в тестах)."""
        if not self.path:
            return False
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(self.path)
        return True

    @property
    def backends(self) -> dict:
        return self.data.get("backends", {})

    @property
    def router(self) -> dict:
        return self.data.get("router", {})

    @property
    def roles(self) -> dict:
        return self.data.get("roles", {})

    @property
    def auto_route(self) -> dict:
        return self.data.get("auto_route", {})

    @property
    def agent(self) -> dict:
        return self.data.get("agent", {})

    @property
    def server(self) -> dict:
        return self.data.get("server", {})

    def backend_cfg(self, name: str) -> dict:
        if name not in self.backends:
            raise KeyError(f"Неизвестный бэкенд '{name}'; доступны: {', '.join(self.backends)}")
        return self.backends[name]


# --- oMLX admin API key ---
# Ключ живёт в файле РЯДОМ с config.json (chmod 600, в .gitignore) — секрет
# никогда не лежит в config.json (он под git). Один ключ используется и для
# admin API (Bearer), и для /v1: после setup-api-key oMLX требует ключ и на
# inference-эндпоинтах (замерено 26.12). Router инжектит его в omlx-бэкенд
# in-memory при создании; server.hf использует те же функции.
ADMIN_KEY_FILENAME = ".omlx_admin_key"


def admin_key_path(cfg) -> Path:
    """Файл ключа: рядом с config.json (или в каталоге пакета, если conf без пути)."""
    base = getattr(cfg, "path", None)
    base = Path(base).parent if base else Path(__file__).resolve().parent.parent
    return Path(base) / ADMIN_KEY_FILENAME


def load_admin_key(cfg):
    try:
        txt = admin_key_path(cfg).read_text().strip()
        return txt or None
    except Exception:
        return None


def save_admin_key(cfg, key: str) -> Path:
    p = admin_key_path(cfg)
    p.write_text(key)
    try:
        p.chmod(0o600)
    except Exception:
        pass
    return p
