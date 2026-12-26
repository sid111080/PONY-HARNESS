"""PONY HARNESS server (PLAN фаза 1): FastAPI + SSE-стриминг чата."""
from .app import create_app

__all__ = ["create_app"]
