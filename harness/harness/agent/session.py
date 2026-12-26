"""Персистентность сессий: сохранение/восстановление истории диалога в JSON."""
import json
import time
from pathlib import Path


def _title_of(messages, limit=60):
    """Заголовок чата: первое сообщение пользователя, одной строкой, обрезанное."""
    for m in messages or []:
        if m.get("role") == "user" and (m.get("content") or "").strip():
            t = " ".join(m["content"].split())
            return t[:limit] + ("…" if len(t) > limit else "")
    return ""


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

    def load_meta(self, name):
        """meta сессии (или None) — например, always_allow («Всегда» per-session)."""
        p = self._path(name)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text()).get("meta") or {}
        except Exception:
            return None

    def update_meta(self, name, **fields):
        """Слить поля в meta сессии, не трогая messages (файл перезаписывается целиком)."""
        p = self._path(name)
        try:
            d = json.loads(p.read_text()) if p.exists() else {}
        except Exception:
            d = {}
        meta = d.get("meta") or {}
        meta.update(fields)
        d["meta"] = meta
        d.setdefault("name", name)
        d.setdefault("messages", [])
        p.write_text(json.dumps(d, ensure_ascii=False, indent=1))

    def list(self):
        """-> [(name, updated_ts, msg_count, title)], свежие сверху."""
        rows = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                d = json.loads(p.read_text())
                msgs = d.get("messages", [])
                rows.append((p.stem, d.get("updated", 0), len(msgs), _title_of(msgs)))
            except Exception:
                continue
        rows.sort(key=lambda r: -r[1])
        return rows
