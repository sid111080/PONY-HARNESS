"""Magnitude — НЕДОВЕРЕННЫЙ spec-адаптер: не проверен против живого Magnitude.

По их докам: Anthropic-совместимый эндпоинт /inference/v1, нейминг моделей
`local:<имя>:<hash>`. Их Qwen4-35B-A3B NVFP4 + DFlash2: 49 t/s decode на M2 Pro
(их публичные замеры). Приоритет понижен 21.12 (FINDINGS §9): на M2 Max паритет
с oMLX (~98 t/s с учётом bandwidth), а DFlash2-в-llama.cpp уже ломался.
Код — скелет для слоя 2; при первом подключении сверить формат с живым сервером.
"""
import json
import urllib.error
import urllib.request

from .base import Backend, BackendError, BackendUnavailable, ChatResult, ToolCall


def parse_model_id(model_id: str):
    """`local:<имя>:<hash>` -> (имя, hash); иначе -> (model_id, None)."""
    parts = str(model_id).split(":")
    if len(parts) == 3 and parts[0] == "local":
        return parts[1], parts[2]
    return model_id, None


class MagnitudeBackend(Backend):
    type_name = "magnitude"

    def _request(self, path, payload=None, timeout=600):
        url = f"{self.base_url}{path}"
        headers = {"Content-Type": "application/json",
                   "x-api-key": self.api_key or "none",
                   "anthropic-version": "2023-06-01"}
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method="GET" if data is None else "POST")
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            raise BackendError(f"HTTP {e.code} от {url}") from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise BackendUnavailable(f"Не достучаться до {url}: {e}") from e

    def health(self) -> bool:
        try:
            with self._request("/models", timeout=5) as r:
                return r.status == 200
        except BackendError:
            return False

    def models(self) -> list:
        with self._request("/models", timeout=10) as r:
            data = json.loads(r.read())
        if isinstance(data, dict):
            return [m.get("id", "") for m in data.get("data", []) if m.get("id")]
        return [str(m) for m in data]

    @staticmethod
    def _to_anthropic(messages):
        """OpenAI messages -> тело Anthropic /messages (минимальная конверсия)."""
        system, out = None, []
        for m in messages:
            role, content = m.get("role"), m.get("content") or ""
            if role == "system":
                system = f"{system}\n{content}" if system else content
            elif role == "user":
                out.append({"role": "user", "content": content})
            elif role == "assistant":
                out.append({"role": "assistant", "content": content})
            elif role == "tool":
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""),
                     "content": str(content)}]})
        return {"messages": out, "max_tokens": 1024, **({"system": system} if system else {})}

    @staticmethod
    def _tool_to_anthropic(t: dict) -> dict:
        fn = t.get("function", {})
        return {"name": fn.get("name"), "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {})}

    def chat(self, messages, *, model=None, tools=None, temperature=0.0,
             max_tokens=1024, stream=False, **kwargs):
        # TODO(verify): формат спекулятивный — сверить с живым Magnitude при первом подключении.
        body = self._to_anthropic(messages)
        body["max_tokens"] = max_tokens
        if temperature:
            body["temperature"] = temperature
        if model:
            body["model"] = model
        if tools:
            body["tools"] = [self._tool_to_anthropic(t) for t in tools]
        with self._request("/messages", body) as r:
            out = json.loads(r.read())
        text, tcs = "", []
        for block in out.get("content", []):
            if block.get("type") == "text":
                text += block.get("text", "")
            elif block.get("type") == "tool_use":
                tcs.append(ToolCall(id=block.get("id", ""), name=block.get("name", ""),
                                    arguments=json.dumps(block.get("input", {}))))
        return ChatResult(content=text, tool_calls=tcs,
                          finish_reason=out.get("stop_reason", ""),
                          usage=out.get("usage", {}))
