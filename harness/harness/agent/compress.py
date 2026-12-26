"""Компрессия контекста: при превышении токен-бюджета старые.turn'ы заменяются саммари модели.

Нюанс префикс-кэша: компрессия меняет префикс => один разовый prefill-miss,
после чего кэш перестраивается (SSD-кэш oMLX сохраняет хвост). Оценка токенов —
эвристика chars/4; для точного контроля можно подставлять usage.prompt_tokens.
"""

SUMMARY_PROMPT = (
    "Ты сжимаешь историю агентной сессии. Напиши краткое саммари разговора, сохранив: "
    "задачи, принятые решения, пути к файлам и их содержимое, выполненные команды и их результаты, "
    "ошибки. Формат: нумерованный список фактов. Без вступлений и выводов."
)


def estimate_tokens(messages):
    n = 0
    for m in messages:
        n += len(str(m.get("content") or "")) // 4 + 4
        for tc in m.get("tool_calls") or []:
            n += len(str(tc)) // 4 + 4
    return n


def _trim_safe(body, keep_recent):
    """Не сиротим tool-сообщения: откатываем границу к ассистенту с их tool_calls."""
    if keep_recent >= len(body):
        return 0
    start = len(body) - keep_recent
    while start > 0 and body[start].get("role") == "tool":
        start -= 1
    return start


def compress(messages, budget, summarize_fn, keep_recent=6, verbose=False):
    """-> (new_messages, compressed: bool). summarize_fn(text) -> str."""
    est = estimate_tokens(messages)
    if est <= budget:
        return messages, False
    head, body = [], messages
    if messages and messages[0].get("role") == "system":
        head, body = messages[:1], messages[1:]
    start = _trim_safe(body, keep_recent)
    middle, recent = body[:start], body[start:]
    if not middle:
        return messages, False
    transcript = []
    for m in middle:
        content = str(m.get("content") or "")
        if m.get("role") == "tool":
            transcript.append(f"[результат инструмента {m.get('tool_call_id', '')}]: {content[:500]}")
        else:
            transcript.append(f"[{m.get('role')}]: {content[:1500]}")
    summary = summarize_fn(SUMMARY_PROMPT + "\n\n" + "\n".join(transcript))
    if verbose:
        after = estimate_tokens(head + [{"content": summary}] + recent)
        print(f"[compress] {est} -> ~{after} токенов", flush=True)
    return head + [{"role": "user", "content": "[Сжатый контекст сессии]\n" + summary}] + recent, True
