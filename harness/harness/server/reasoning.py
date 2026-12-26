"""Reasoning-уровни per-model (PLAN §3.1).

UX-шкала off/low/medium/high. Возможности определяются per-model:
- enable_thinking — проверено на обеих моделях (FINDINGS §12, §16);
- thinking_budget — НЕ проверен (открытый вопрос §6.1): oMLX может его
  игнорировать. Отправляем, только если модель заявляет поддержку; живая
  проверка — при первом запуске сервера с oMLX.

Переопределение возможностей: config.json → server.model_caps = {
"<model_id>": {"enable_thinking": false, "thinking_budget": false}}.
"""

LEVELS = ("off", "low", "medium", "high")
DEFAULT_BUDGETS = {"low": 512, "medium": 2048, "high": 8192}
DEFAULT_CAPS = {"enable_thinking": True, "thinking_budget": True}


def caps_for(model, cfg_caps=None):
    """Возможности модели: дефолт, перекрытый server.model_caps из конфига."""
    caps = dict(DEFAULT_CAPS)
    if cfg_caps and model in cfg_caps:
        caps.update(cfg_caps[model] or {})
    return caps


def available_levels(model, cfg_caps=None):
    """Какие уровни реально доступны модели (для UI-селектора)."""
    caps = caps_for(model, cfg_caps)
    if not caps.get("enable_thinking", True):
        return ["off"]
    return list(LEVELS)


def _norm(level):
    if level is None:
        return None
    level = str(level).strip().lower()
    if level not in LEVELS:
        raise ValueError(f"Неизвестный reasoning-уровень '{level}'; доступны: {', '.join(LEVELS)}")
    return level


def build_ctk(model, level, *, cfg_caps=None):
    """UX-уровень -> chat_template_kwargs (enable_thinking) для бэкенда.

    off -> {"enable_thinking": False}
    low/medium/high -> {"enable_thinking": True}

    ВАЖНО: thinking_budget сюда НЕ кладём — oMLX игнорирует его внутри
    chat_template_kwargs (FINDINGS §6.1). Бюджет отдаётся отдельным
    top-level полем через budget_for().
    """
    level = _norm(level)
    if level is None:
        return None
    caps = caps_for(model, cfg_caps)
    if level == "off" or not caps.get("enable_thinking", True):
        return {"enable_thinking": False}
    return {"enable_thinking": True}


def budget_for(model, level, *, budgets=None, cfg_caps=None):
    """UX-уровень -> top-level thinking_budget (int) или None.

    None если: уровень off/None, модель не поддерживает бюджет,
    или для уровня не задан бюджет в конфиге.
    """
    level = _norm(level)
    if level is None or level == "off":
        return None
    caps = caps_for(model, cfg_caps)
    if not caps.get("enable_thinking", True) or not caps.get("thinking_budget", True):
        return None
    budget = (budgets or DEFAULT_BUDGETS).get(level)
    return int(budget) if budget else None
