"""Персистентность сессий: сохранение/восстановление истории диалога в JSON."""
import json
import time
from pathlib import Path


class SessionStore:
    def __init__(self, dir_path):
        self.dir = Path(dir_path)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name):
        safe = "".join(c for c in str(name) if c.isalnum() or c in "-_.")[:64] or "session"
        return self.dir / f"{safe}.json"

    def save(self, name, messages, meta=None):
        p = self._path(name)
        data = {"name": name, "updated": time.time(), "messages": messages, "meta": meta or {}}
        p.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        return p

    def load(self, name):
        p = self._path(name)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text()).get("messages", [])
        except Exception:
            return None

    def list(self):
        rows = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                d = json.loads(p.read_text())
                rows.append((p.stem, d.get("updated", 0), len(d.get("messages", []))))
            except Exception:
                continue
        rows.sort(key=lambda r: -r[1])
        return rows
