"""Единый контракт бэкендов (слой 3). Слой 1 знает только про этот модуль."""
from dataclasses import dataclass, field
from typing import Optional


class BackendError(RuntimeError):
    pass


class BackendUnavailable(BackendError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON-строка


@dataclass
class ChatResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)  # gen_tps / ttft_s / prefill_tps / cached_tokens


@dataclass
class StreamChunk:
    content: str = ""
    reasoning: str = ""
    tool_delta: Optional[dict] = None  # {"index", "id", "name", "arguments"}
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)


class Backend:
    """Чат-бэкенд в стиле OpenAI. Подклассы: openai_compat, omlx, magnitude."""

    name = "base"
    type_name = "base"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base_url = str(cfg.get("base_url", "")).rstrip("/")
        self.api_key = cfg.get("api_key", "") or ""

    # --- жизненный цикл ---
    def health(self) -> bool:
        raise NotImplementedError

    def models(self) -> list:
        raise NotImplementedError

    # --- инференс ---
    def chat(self, messages, *, model=None, tools=None, temperature=0.0,
             max_tokens=1024, stream=False, **kwargs):
        """stream=False -> ChatResult; stream=True -> Iterator[StreamChunk]."""
        raise NotImplementedError

    def default_model(self):
        # Приоритет — явный default_model в конфиге бэкенда: у oMLX с корневым
        # --model-dir первая в списке /v1/models не обязательно основная модель
        # (с 24.12 список открывает Qwen3.5-2B; FINDINGS §16).
        dm = (self.cfg or {}).get("default_model")
        if dm:
            return dm
        ms = self.models()
        return ms[0] if ms else None

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def __repr__(self):
        return f"<{self.__class__.__name__} {self.name} {self.base_url}>"
