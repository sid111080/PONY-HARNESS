"""Слой 1: агентный цикл. Не знает ничего о реализации бэкендов — только contract из base.py."""
from ..backends.base import ChatResult, ToolCall
from .compress import compress


def consume_stream(chunks, on_chunk=None) -> ChatResult:
    """Потребить поток StreamChunk -> ChatResult (сборка tool_calls по index)."""
    res = ChatResult()
    parts = {}
    for ch in chunks:
        if ch.content:
            res.content += ch.content
            if on_chunk:
                on_chunk(ch.content)
        if ch.reasoning:
            res.reasoning += ch.reasoning
        if ch.tool_delta:
            d = ch.tool_delta
            p = parts.setdefault(d.get("index", 0), {"id": "", "name": "", "args": ""})
            if d.get("id"):
                p["id"] = d["id"]
            if d.get("name"):
                p["name"] = d["name"]
            if d.get("arguments"):
                p["args"] += d["arguments"]
        if ch.finish_reason:
            res.finish_reason = ch.finish_reason
        if ch.usage:
            res.usage = ch.usage
    for i in sorted(parts):
        p = parts[i]
        if p["name"]:
            res.tool_calls.append(ToolCall(id=p["id"] or f"call_{i}", name=p["name"],
                                           arguments=p["args"] or "{}"))
    return res


class Agent:
    def __init__(self, router, cfg=None, toolset=None, system=None, max_steps=None,
                 summarizer=None):
        self.router = router
        a = (cfg.agent if cfg else {}) or {}
        self.max_steps = max_steps or a.get("max_steps", 8)
        self.system = system
        self.toolset = toolset
        # Этап 4: компрессия контекста + история диалога
        self.ctx_budget = a.get("context_budget_tokens") or 0
        self.ctx_keep_recent = a.get("compress_keep_recent", 6)
        self.summarizer = summarizer
        self.messages = []  # история диалога (без system)

    def run(self, user_message, *, backend=None, model=None, tools=True,
            temperature=0.0, max_tokens=1024, stream=True, on_chunk=None,
            verbose=False, reasoning=None, history=None):
        messages = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        if history is not None:
            messages.extend(history)
        else:
            messages.extend(self.messages)
        messages.append({"role": "user", "content": user_message})
        schemas = self.toolset.schemas() if (tools and self.toolset) else None
        # reasoning: None = дефолт бэкенда; False = выключить размышление (Qwen4 enable_thinking)
        ctk = {"enable_thinking": bool(reasoning)} if reasoning is not None else None
        b, mid = self.router.resolve(backend=backend, model=model)
        result = ChatResult()
        for step in range(self.max_steps):
            # Этап 4: компрессия контекста — при превышении бюджета средние turn'ы -> саммари
            if self.ctx_budget:
                def summarize(text, _b=b, _mid=mid):
                    if self.summarizer:
                        return self.summarizer(text)
                    r = _b.chat([{"role": "user", "content": text}], model=_mid,
                                temperature=0.0, max_tokens=512,
                                chat_template_kwargs={"enable_thinking": False})
                    return r.content
                messages, _ = compress(messages, self.ctx_budget, summarize,
                                       self.ctx_keep_recent, verbose=verbose)
            if verbose:
                print(f"[step {step + 1}] {b.name}/{mid}", flush=True)
            if stream:
                it = b.chat(messages, model=mid, tools=schemas, temperature=temperature,
                            max_tokens=max_tokens, stream=True, chat_template_kwargs=ctk)
                result = consume_stream(it, on_chunk=on_chunk)
                # метрики из стрима: usage приходит в последнем чанке
                # (stream_options.include_usage), конвертируем в metrics
                if not getattr(result, "metrics", None) and getattr(result, "usage", None) \
                        and hasattr(b, "extract_metrics"):
                    result.metrics = b.extract_metrics(result.usage)
            else:
                result = b.chat(messages, model=mid, tools=schemas, temperature=temperature,
                                max_tokens=max_tokens, chat_template_kwargs=ctk)
            if verbose and result.metrics:
                m = result.metrics
                print(f"    gen={m.get('gen_tps', '?')} t/s  ttft={m.get('ttft_s', '?')}s  "
                      f"cached={m.get('cached_tokens', '?')}", flush=True)
            if not result.tool_calls:
                return result
            messages.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments}}
                               for tc in result.tool_calls],
            })
            for tc in result.tool_calls:
                if verbose:
                    print(f"[tool] {tc.name}({tc.arguments[:120]})", flush=True)
                try:
                    out = self.toolset.dispatch(tc.name, tc.arguments) if self.toolset \
                        else "ERROR: toolset не подключён"
                except Exception as e:
                    out = f"ERROR: {type(e).__name__}: {e}"
                if verbose:
                    print(f"[tool ->] {out[:200]}", flush=True)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(out)})
        self.messages = [m for m in messages if m.get("role") != "system"]
        result.finish_reason = result.finish_reason or "max_steps"
        return result

    def stream(self, user_message, *, backend=None, model=None, tools=True,
               temperature=0.0, max_tokens=1024, top_p=None, ctk=None,
               thinking_budget=None, history=None, gate=None, session=None):
        """Агентская петля как генератор событий (для SSE веб-чата, фаза 2).

       _yield_-dict-и:
          {"type": "text"|"reasoning", "text": …}        — потоковые дельты
          {"type": "tool_call", "id", "name", "arguments"} — модель просит тулз
          {"type": "approval", "id", "name", "arguments"}  — нужно подтверждение
          {"type": "tool_result", "id", "name", "ok", "output"}
          {"type": "done", "result": ChatResult, "messages": […], "steps": n}

        Контракт: append-only; компакция тут сознательно НЕ делается — отдельный
        этап фазы 2 (rolling context window). gate — ApprovalGate: тулзы с
        needs_confirmation идут через решение пользователя; «Всегда» персистит
        вызывающий (POST /api/approval пишет permissions.allow в config), а не петля.
        """
        messages = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        if history is not None:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})
        schemas = self.toolset.schemas() if (tools and self.toolset) else None
        b, mid = self.router.resolve(backend=backend, model=model)
        result = ChatResult()
        steps = 0
        for step in range(self.max_steps):
            steps += 1
            result = ChatResult()
            parts = {}
            it = b.chat(messages, model=mid, tools=schemas, temperature=temperature,
                        max_tokens=max_tokens, top_p=top_p, stream=True,
                        chat_template_kwargs=ctk, thinking_budget=thinking_budget)
            for ch in it:
                if ch.content:
                    result.content += ch.content
                    yield {"type": "text", "text": ch.content}
                if ch.reasoning:
                    result.reasoning += ch.reasoning
                    yield {"type": "reasoning", "text": ch.reasoning}
                if ch.tool_delta:
                    d = ch.tool_delta
                    p = parts.setdefault(d.get("index", 0),
                                         {"id": "", "name": "", "args": ""})
                    if d.get("id"):
                        p["id"] = d["id"]
                    if d.get("name"):
                        p["name"] = d["name"]
                    if d.get("arguments"):
                        p["args"] += d["arguments"]
                if ch.finish_reason:
                    result.finish_reason = ch.finish_reason
                if ch.usage:
                    result.usage = ch.usage
            for i in sorted(parts):
                p = parts[i]
                if p["name"]:
                    result.tool_calls.append(
                        ToolCall(id=p["id"] or f"call_{i}", name=p["name"],
                                 arguments=p["args"] or "{}"))
            if not result.tool_calls:
                # финальный ответ — в историю (иначе сессия без assistant-сообщения)
                messages.append({"role": "assistant",
                                 "content": result.content or ""})
                break
            messages.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.name,
                                             "arguments": tc.arguments}}
                               for tc in result.tool_calls],
            })
            for tc in result.tool_calls:
                yield {"type": "tool_call", "id": tc.id, "name": tc.name,
                       "arguments": tc.arguments}
                reason = None
                if gate is not None and self.toolset \
                        and self.toolset.needs_confirmation(tc.name):
                    aid = gate.request(tc.name, tc.arguments, session=session)
                    yield {"type": "approval", "id": aid, "name": tc.name,
                           "arguments": tc.arguments}
                    decision = gate.wait(aid)
                    if decision not in ("once", "always"):
                        reason = {"deny": "пользователь запретил вызов",
                                  "timeout": "нет ответа вовремя — вызов отменён",
                                  }.get(decision, decision)
                if reason:
                    out = f"ERROR: {reason}"
                else:
                    try:
                        out = self.toolset.dispatch(tc.name, tc.arguments) \
                            if self.toolset else "ERROR: toolset не подключён"
                    except Exception as e:  # noqa: BLE001
                        out = f"ERROR: {type(e).__name__}: {e}"
                yield {"type": "tool_result", "id": tc.id, "name": tc.name,
                       "ok": not str(out).startswith("ERROR"),
                       "output": str(out)[:2000]}
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": str(out)})
                # screenshot: картинка — модели (VLM) user-сообщением с частью
                # image_path, юзеру — SSE-событием image. В истории хранится
                # путь (лёгкий), base64 собирается только при отправке модели
                # (openai_compat._inflate_images) — сессия не раздувается.
                if tc.name == "screenshot" and self.toolset and not reason \
                        and getattr(self.toolset, "last_screenshot", None):
                    shot = self.toolset.last_screenshot
                    self.toolset.last_screenshot = None
                    yield {"type": "image", "name": shot["name"], "path": shot["path"]}
                    messages.append({
                        "role": "user",
                        "content": [
                            {"type": "text",
                             "text": f"Скриншот ({shot['name']}) из инструмента screenshot:"},
                            {"type": "image_path", "path": shot["path"]},
                        ],
                    })
        if steps >= self.max_steps and result.tool_calls:
            result.finish_reason = result.finish_reason or "max_steps"
        if not getattr(result, "metrics", None) and getattr(result, "usage", None) \
                and hasattr(b, "extract_metrics"):
            result.metrics = b.extract_metrics(result.usage)
        self.messages = [m for m in messages if m.get("role") != "system"]
        yield {"type": "done", "result": result, "steps": steps,
               "messages": self.messages}
