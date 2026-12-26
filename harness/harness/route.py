"""Автороутинг: лёгкие задачи → малая модель, тяжёлые → основная (FINDINGS §18).

Классификатор — сама лёгкая модель (Qwen3.5-2B, ~198 t/s): один вызов с
max_tokens=8 даёт вердикт LIGHT/HEAVY (~0.2–0.5 с на прогретой модели).
При любой ошибке — fail-safe в HEAVY (дефолтная основная модель).
Явные --model/--role/--backend и включённые инструменты всегда приоритетнее.
"""
import re
import time

# Rule-префильтр: 2B нестабильна на коротких кодовых промптах («напиши функцию
# быстрой сортировки» → LIGHT). Маркеры кода/языков → HEAVY без вызова модели.
# Перелов в HEAVY безопасен (дефолтная модель), пропуск кода в LIGHT — вреден.
_CODE_HINTS = re.compile(
    r"напиши|реализуй|отладь|отрефактор|юнит-тест|unit test|алгоритм|algorithm|"
    r"traceback|stack ?trace|regex|\bsql\b|\bdebug\b|\brefactor\b|\bimplement\b|"
    r"python|javascript|typescript|golang|\brust\b|\bc\+\+|\bbash\b|\bhtml\b|\bcss\b|"
    r"исправь (?:ошибк|баг|код)|fix (?:the )?(?:bug|code|error)|\bкод\b|\bскрипт",
    re.I)

PROMPT = (
    "You are a task router. Classify the task as LIGHT or HEAVY.\n"
    "LIGHT: translation, simple factual questions, text classification, rewriting, short text.\n"
    "HEAVY: anything about code, algorithms, math, analysis, planning, explanations of how "
    "things work, multi-step tasks, work with files or tools. If unsure — HEAVY.\n"
    "Task: {prompt}\n"
    "Reply with exactly one word: LIGHT or HEAVY."
)


def parse_verdict(text):
    """'light'/'heavy' из ответа модели. Неоднозначно/пусто → 'heavy' (fail-safe)."""
    t = (text or "").strip().lower()
    if "light" in t and "heavy" not in t:
        return "light"
    return "heavy"


def classify(router, prompt, cfg=None):
    """-> (verdict, meta|None). meta: {model, secs, raw} или {model, error}."""
    ar = (cfg.auto_route if cfg is not None else {}) or {}
    light = ar.get("light_model")
    if not light:
        return "heavy", None
    if _CODE_HINTS.search(prompt):
        return "heavy", {"rule": "code-hint"}
    try:
        b, mid = router.resolve(model=light)
    except Exception:
        return "heavy", None
    t0 = time.time()
    try:
        res = b.chat(
            [{"role": "user", "content": PROMPT.format(prompt=prompt[:2000])}],
            model=mid,
            temperature=ar.get("temperature", 0.0),
            max_tokens=ar.get("max_tokens", 8),
            stream=False,
            chat_template_kwargs={"enable_thinking": False},
        )
    except Exception as e:
        return "heavy", {"model": mid, "error": str(e)[:80]}
    raw = (res.content or "").strip()
    return parse_verdict(raw), {"model": mid, "secs": round(time.time() - t0, 2), "raw": raw[:40]}
