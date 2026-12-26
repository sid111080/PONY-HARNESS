"""Универсальный OpenAI-совместимый адаптер (oMLX, llama-server и всё, у кого /v1)."""
import base64
import json
import urllib.error
import urllib.request
from pathlib import Path

from .base import (Backend, BackendError, BackendUnavailable, ChatResult,
                   StreamChunk, ToolCall)


class OpenAICompat(Backend):
    type_name = "openai_compat"

    # --- транспорт ---
    def _request(self, path, payload=None, timeout=3600):
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(),
                                     method="GET" if data is None else "POST")
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "replace")[:400]
            except Exception:
                pass
            raise BackendError(f"HTTP {e.code} от {url}: {body}") from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise BackendUnavailable(f"Не достучаться до {url}: {e}") from e

    # --- жизненный цикл ---
    def health(self) -> bool:
        try:
            with self._request("/models", timeout=5) as r:
                return r.status == 200
        except BackendError:
            return False

    def models(self) -> list:
        with self._request("/models", timeout=10) as r:
            data = json.loads(r.read())
        return [m.get("id", "") for m in data.get("data", []) if m.get("id")]

    # --- инференс ---
    @staticmethod
    def _inflate_images(messages):
        """Части {"type": "image_path", "path": …} → data-URL image_url.

        В истории/сессии хранится путь (лёгкий JSON), base64 появляется только
        в исходящем запросе к модели. oMLX (VLM) принимает OpenAI-формат картинок.
        Исходный messages не мутируется — сессия остаётся с путями."""
        out = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if isinstance(p, dict) and p.get("type") == "image_path" and p.get("path"):
                        try:
                            raw = Path(p["path"]).read_bytes()
                            ext = Path(p["path"]).suffix.lower()
                            mime = ("image/jpeg" if ext in (".jpg", ".jpeg")
                                    else "image/png")
                            parts.append({"type": "image_url",
                                          "image_url": {"url": "data:%s;base64,%s" % (
                                              mime, base64.b64encode(raw).decode())}})
                        except OSError:
                            parts.append({"type": "text",
                                          "text": f"[изображение недоступно: {p['path']}]"})
                    else:
                        parts.append(p)
                m = {**m, "content": parts}
            out.append(m)
        return out

    def chat(self, messages, *, model=None, tools=None, temperature=0.0,
             max_tokens=1024, top_p=None, stream=False, chat_template_kwargs=None,
             thinking_budget=None, **kwargs):
        payload = {"messages": self._inflate_images(messages),
                   "temperature": temperature,
                   "max_tokens": max_tokens, "stream": stream}
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if stream:
            # oMLX кладёт тайминги (gen_tps/ttft/cached) в usage; в стриме
            # они приходят только по явному запросу — см. FINDINGS §12 todo
            payload["stream_options"] = {"include_usage": True}
        if model:
            payload["model"] = model
        if tools:
            payload["tools"] = tools
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
        if thinking_budget is not None:
            # oMLX: thinking_budget — ТОЛЬКО top-level поле запроса; внутри
            # chat_template_kwargs молча игнорируется (FINDINGS §6.1, замерено 26.12:
            # budget=64 → reasoning 445→140 симв / 150→67 токенов, воспроизводимо)
            payload["thinking_budget"] = int(thinking_budget)
        resp = self._request("/chat/completions", payload, timeout=kwargs.get("timeout", 3600))
        if stream:
            return self._stream(resp)
        with resp:
            out = json.loads(resp.read())
        return self._parse_final(out)

    # --- разбор non-stream ---
    def _parse_final(self, out: dict) -> ChatResult:
        choice = (out.get("choices") or [{}])[0]
        msg = choice.get("message", {})
        res = ChatResult(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or "",
            finish_reason=choice.get("finish_reason", ""),
            usage=out.get("usage", {}),
        )
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            res.tool_calls.append(ToolCall(id=tc.get("id", ""), name=fn.get("name", ""),
                                           arguments=fn.get("arguments", "")))
        res.metrics = self.extract_metrics(res.usage)
        return res

    def extract_metrics(self, usage: dict) -> dict:
        """oMLX кладёт тайминги в usage; остальные — нет. Достаём что есть."""
        m = {}
        det = usage.get("prompt_tokens_details") or {}
        for src, dst in (("generation_tokens_per_second", "gen_tps"),
                         ("prompt_tokens_per_second", "prefill_tps"),
                         ("time_to_first_token", "ttft_s")):
            if src in usage:
                m[dst] = usage[src]
        if "cached_tokens" in det:
            m["cached_tokens"] = det["cached_tokens"]
        return m

    # --- разбор stream ---
    def _stream(self, resp):
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    out = json.loads(data)
                except json.JSONDecodeError:
                    continue
                yield self._parse_chunk(out)

    def _parse_chunk(self, out: dict) -> StreamChunk:
        choice = (out.get("choices") or [{}])[0]
        delta = choice.get("delta", {})
        ch = StreamChunk(
            content=delta.get("content") or "",
            reasoning=delta.get("reasoning_content") or "",
            finish_reason=choice.get("finish_reason") or "",
            usage=out.get("usage", {}),
        )
        tcs = delta.get("tool_calls")
        if tcs:
            tc = tcs[0]
            fn = tc.get("function", {})
            ch.tool_delta = {"index": tc.get("index", 0), "id": tc.get("id"),
                             "name": fn.get("name"), "arguments": fn.get("arguments")}
        return ch
