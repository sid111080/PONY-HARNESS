"""Слой 1: агентный цикл. Не знает ничего о реализации бэкендов — только contract из base.py."""
import json
import re
from concurrent.futures import ThreadPoolExecutor

from ..backends.base import ChatResult, ToolCall
from .compress import compress, estimate_tokens


# --- псевдовызовы тулзов текстом (страховка агентской петли) ---
# Модели (особенно с «загрязнённой» историей нативных tool_calls) иногда пишут
# вызовы ТЕКСТОМ вместо нативных: «< tool_call>< function=list_dir>< parameter=path>…».
# Нативная петля считает такой ответ финальным текстом — и обрывается.
# Парсим Known-формат → исполняем как обычные вызовы.
_TOOL_BLOCK_RE = re.compile(r"<\s*tool_call\s*>(.*?)<\s*/\s*tool_call\s*>", re.DOTALL)
_FUNC_RE = re.compile(
    r"<\s*function\s*=\s*[\"']?([\w.\-]+)[\"']?\s*>(.*?)<\s*/\s*function\s*>", re.DOTALL)
_PARAM_RE = re.compile(
    r"<\s*parameter\s*=\s*[\"']?([\w.\-]+)[\"']?\s*>(.*?)<\s*/\s*parameter\s*>", re.DOTALL)


def parse_text_tool_calls(text: str):
    """[(name, args_json)] из текстовых псевдовызовов; [] если не найдено.

    Значения параметров: пробуем json.loads (числа/bool/объекты), иначе строка.
    Пробелы внутри <> допускаются («< tool_call>», «< /parameter>») — так писала
    Qwen4 в живом кейсе 26.12 (сессия web-2026-12-26-1727, запрос про /Users/alexander/GTA)."""
    out = []
    for block in _TOOL_BLOCK_RE.findall(text or ""):
        for fm in _FUNC_RE.finditer(block):
            name, body = fm.group(1), fm.group(2)
            args = {}
            for pm in _PARAM_RE.finditer(body):
                key, val = pm.group(1), pm.group(2).strip()
                try:
                    args[key] = json.loads(val)
                except (ValueError, TypeError):
                    args[key] = val
            out.append((name, json.dumps(args, ensure_ascii=False)))
    return out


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
                 summarizer=None, ctx_window_fn=None):
        self.router = router
        a = (cfg.agent if cfg else {}) or {}
        self.max_steps = max_steps or a.get("max_steps", 16)
        self.system = system
        self.toolset = toolset
        # Этап 4: компрессия контекста + история диалога
        self.ctx_budget = a.get("context_budget_tokens") or 0
        self.ctx_keep_recent = a.get("compress_keep_recent", 6)
        # Фаза 2 (PLAN §3.1/§4.2): триггер компакции — доля окна модели (oMLX admin
        # model_context_length через ctx_window_fn); окно неизвестно (oMLX выключен)
        # — откат к фиксированному context_budget_tokens.
        self.compress_frac = a.get("compress_threshold_frac", 0.8)
        self.ctx_window_fn = ctx_window_fn
        self.summarizer = summarizer
        self.messages = []  # история диалога (без system)

    # --- Фаза 2: rolling context window (компакция + инварианты) ---
    def _compress_threshold(self, mid):
        """Доля окна модели (PLAN §4.2, по умолчанию 80%); окно неизвестно — фикс. ctx_budget."""
        win = 0
        if self.ctx_window_fn:
            try:
                win = self.ctx_window_fn(mid) or 0
            except Exception:
                win = 0
        if win:
            return max(1024, int(win * self.compress_frac))
        return self.ctx_budget

    def _summarize(self, text, b=None, mid=None):
        """Саммари старых turn'ов. Приоритет: summarizer (2B, дешёвый/resident) ->
        текущая модель -> обрезка. Не бросает: сбой компакции не должен ронять петлю
        (худой саммари лучше ERROR-события и обрыва сессии)."""
        if self.summarizer:
            try:
                out = self.summarizer(text)
                if out:
                    return out
            except Exception:
                pass
        if b is not None:
            try:
                r = b.chat([{"role": "user", "content": text}], model=mid,
                           temperature=0.0, max_tokens=512,
                           chat_template_kwargs={"enable_thinking": False})
                if r.content:
                    return r.content
            except Exception:
                pass
        return text[:1500] + "\n[…обрезано: саммаризатор недоступен]"

    def _maybe_compress(self, messages, mid, b=None, verbose=False):
        """-> (messages, compressed: bool, info|None). Единственная легальная
        перезапись истории (append-only, PLAN §4.1): если estimate_tokens > порога —
        средние turn'ы заменяются саммари. До первого вызова модели покрывает также
        инвариант §4.3 (загруженная сессия крупнее окна)."""
        threshold = self._compress_threshold(mid)
        if not threshold:
            return messages, False, None
        est = estimate_tokens(messages)
        if est <= threshold:
            return messages, False, None
        new, did = compress(messages, threshold,
                            lambda t: self._summarize(t, b, mid),
                            self.ctx_keep_recent, verbose=verbose)
        if not did:
            return messages, False, None
        return new, True, {"before": est, "after": estimate_tokens(new),
                           "threshold": threshold}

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
            # Фаза 2: rolling context — при est > порога (80% окна) средние turn'ы -> саммари (2B)
            messages, _did, _info = self._maybe_compress(messages, mid, b=b,
                                                         verbose=verbose)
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

        Контракт: append-only; единственная перезапись истории — явная компакция
        (фаза 2, rolling context window): при estimate_tokens > 80% окна модели
        средние turn'ы заменяются саммари 2B (событие compaction клиенту).
        gate — ApprovalGate: тулзы с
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
        auto_continues = 0  # авто-продолжения после обрыва по лимиту токенов
        for step in range(self.max_steps):
            steps += 1
            result = ChatResult()
            parts = {}
            # Фаза 2 (PLAN §3.1/§4.2-4.3): rolling context — при est > 80% окна
            # сжимаем старые turn'ы (саммари 2B). До первого вызова модели это же
            # покрывает инвариант «загруженная сессия крупнее окна» (§4.3).
            messages, did_comp, comp_info = self._maybe_compress(messages, mid, b=b)
            if did_comp:
                yield {"type": "compaction", "before": comp_info["before"],
                       "after": comp_info["after"], "threshold": comp_info["threshold"]}
            # Инвариант max_tokens (PLAN §4.4): промпт + генерация <= окно с запасом.
            # Считается заново на каждом шаге (не копится), никогда не клампит в 1
            # (урок dsh §19): если места нет — оставляем как есть, oMLX терпит
            # превышение окна (FINDINGS §20), а компакция выше уже уменьшила est.
            eff_max = max_tokens
            if self.ctx_window_fn:
                try:
                    win = self.ctx_window_fn(mid) or 0
                except Exception:
                    win = 0
                if win:
                    room = win - estimate_tokens(messages)
                    if room > 256:
                        eff_max = min(max_tokens, room)
            it = b.chat(messages, model=mid, tools=schemas, temperature=temperature,
                        max_tokens=eff_max, top_p=top_p, stream=True,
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
                # страховка: псевдовызовы тулзов текстом → исполняем как нативные
                # (иначе петля обрывается на XML-блоке; см. parse_text_tool_calls)
                pseudo = parse_text_tool_calls(result.content or "") \
                    if (tools and self.toolset) else []
                if pseudo:
                    result.tool_calls = [
                        ToolCall(id=f"text_{i}", name=name, arguments=args)
                        for i, (name, args) in enumerate(pseudo)]
                elif result.finish_reason == "length" and auto_continues < 3:
                    # Обрыв по лимиту токенов — НЕ финальный ответ. Continue,
                    # а не конец петли: 27.12 агент «прекращал работу» каждые
                    # 2048 токенов (finish_reason=length) и ждал, пока его
                    # переспросят; на «продолжи» модель только декларировала
                    # продолжение без действий. Нudge в истории + следующий шаг.
                    auto_continues += 1
                    messages.append({"role": "assistant",
                                     "content": result.content or ""})
                    messages.append({"role": "user", "content":
                                     "[система] Твой предыдущий ход оборвался по "
                                     "лимитту токенов. Продолжи с того же места: "
                                     "не повторяй уже сказанное и не начинай заново. "
                                     "Если собирался вызвать инструмент — вызови его."})
                    continue
                else:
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
            # Параллельное исполнение тулзов одного хода (ускорение; замер
            # 27.12: 97 run_shell ≈ 2/3 wall-time сессии). Условия: ≥2 вызова,
            # веб-режим (gate), ни один не требует подтверждения (в UI одна
            # модалка approval — параллельные подтверждения skonфликтуются),
            # нет screenshot (stateful last_screenshot). Результаты — в порядке
            # вызовов; секвенционный цикл ниже эти вызовы пропускает.
            parallel_done = False
            if (len(result.tool_calls) > 1 and gate is not None
                    and self.toolset is not None
                    and not any(self.toolset.needs_confirmation(tc.name)
                                for tc in result.tool_calls)
                    and not any(tc.name == "screenshot" for tc in result.tool_calls)):
                for tc in result.tool_calls:
                    yield {"type": "tool_call", "id": tc.id, "name": tc.name,
                           "arguments": tc.arguments}
                def _run_one(tc):
                    try:
                        return str(self.toolset.dispatch(tc.name, tc.arguments))
                    except Exception as e:  # noqa: BLE001
                        return f"ERROR: {type(e).__name__}: {e}"
                with ThreadPoolExecutor(max_workers=min(4, len(result.tool_calls))) as ex:
                    outs = list(ex.map(_run_one, result.tool_calls))
                parallel_done = True
                for tc, out in zip(result.tool_calls, outs):
                    yield {"type": "tool_result", "id": tc.id, "name": tc.name,
                           "ok": not out.startswith("ERROR"), "output": out[:2000]}
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": out})
            for tc in result.tool_calls:
                if parallel_done:
                    continue  # уже исполнено параллельно выше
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
        # Лимит шагов исчерпан, а модель ещё зовёт тулзы — не обрываем на пустоте:
        # один финальный вызов БЕЗ тулзов, чтобы модель дала текстовый вывод по
        # собранной информации (живой кейс 26.12: 10 шагов list_dir/read_file на
        # Flutter-проекте /Users/alexander/GTA → finish=tool_calls, ответ пустой).
        if steps >= self.max_steps and result.tool_calls:
            synth = list(messages) + [{
                "role": "user",
                "content": "[Лимит действий исчерпан. Больше инструментов не вызывай — "
                           "дай итоговый ответ на основе уже собранной информации.]"}]
            try:
                fin = b.chat(synth, model=mid, tools=None, temperature=temperature,
                             max_tokens=max_tokens, top_p=top_p, stream=False,
                             chat_template_kwargs=ctk)
                if fin.content:
                    result.content = fin.content
                    yield {"type": "text", "text": fin.content}
                if getattr(fin, "usage", None):
                    result.usage = fin.usage
                messages.append({"role": "assistant", "content": fin.content or ""})
            except Exception:  # noqa: BLE001 — сбой синтеза не должен ронять done
                pass
            result.finish_reason = "max_steps"
        if not getattr(result, "metrics", None) and getattr(result, "usage", None) \
                and hasattr(b, "extract_metrics"):
            result.metrics = b.extract_metrics(result.usage)
        self.messages = [m for m in messages if m.get("role") != "system"]
        yield {"type": "done", "result": result, "steps": steps,
               "messages": self.messages}
