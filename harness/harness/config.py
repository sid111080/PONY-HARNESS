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


# --- ключ oMLX admin API: удалён (26.12) ---
# oMLX работает в локальном режиме: skip_api_key_verification=true в
# ~/.omlx/settings.json (сервер слушает только loopback) — admin API и /v1
# открыты без ключа. Старая схема с файлом .omlx_admin_key убрана: ключ
# создавал трение (протух при перезапуске oMLX, setup-api-key был закрыт —
# модель-менеджер вставал с «ключ задан externally»).
