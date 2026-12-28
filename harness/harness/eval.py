"""Eval-харнесс качества квантов: автоматизируемые задачи с детерминированной проверкой.

31 задача × 6 категорий (arithmetic, code, logic, format, russian, needle).
Проверка только автоматическая (без LLM-судьи): точные ответы, запуск кода в песочнице,
формат, извлечение. Генерация: temperature=0, enable_thinking=false — детерминизм.

Использование: harness eval [--models a,b] [--category code] [--out путь]

Провалы дампаются в raw_dir (сырой ответ для разбора); задачи, ответ на которые шёл >60 с,
помечаются в detail как затык сервера (не чистый провал качества) — см. FINDINGS §11.
"""
import json
import re
import subprocess
import time
from pathlib import Path

# ---------------- задачи ----------------

TASKS = [
    # --- arithmetic (точные ответы) ---
    {"id": "arithmetic-01", "cat": "arithmetic", "prompt": "Сколько будет 17*23? Ответь только число.", "check": "num", "expect": 391},
    {"id": "arithmetic-02", "cat": "arithmetic", "prompt": "Чему равно 144/12 + 7*3? Ответь только число.", "check": "num", "expect": 33},
    {"id": "arithmetic-03", "cat": "arithmetic", "prompt": "Найди N: 7*N = 189. Ответь только число.", "check": "num", "expect": 27},
    {"id": "arithmetic-04", "cat": "arithmetic", "prompt": "Сколько процентов от 80 будет 20? Ответь только число.", "check": "num", "expect": 25},
    {"id": "arithmetic-05", "cat": "arithmetic", "prompt": "Вычисли 2 в степени 10 минус 100. Ответь только число.", "check": "num", "expect": 924},
    {"id": "arithmetic-06", "cat": "arithmetic", "prompt": "Поезд прошёл 240 км за 3 часа. Какова средняя скорость в км/ч? Ответь только число.", "check": "num", "expect": 80},

    # --- code (генерация + запуск в песочнице) ---
    {"id": "code-01", "cat": "code", "max_tokens": 1024,
     "prompt": "Напиши на Python функцию fib(n) — n-е число Фибоначчи (fib(0)=0, fib(1)=1). "
               "Программа должна печатать только значение fib(10), без пояснений.",
     "check": "code_stdout", "expect": "55"},
    {"id": "code-02", "cat": "code", "max_tokens": 1024,
     "prompt": "Напиши на Python программу, печатающую все простые числа от 2 до 30 через запятую "
               "в одну строку. Только вывод, без пояснений.",
     "check": "code_nums", "expect": [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]},
    {"id": "code-03", "cat": "code", "max_tokens": 1024,
     "prompt": "Напиши на Python функцию reverse_words(s), разворачивающую порядок слов в строке. "
               "Программа должна печатать только результат reverse_words('hello world from mlx'), без пояснений.",
     "check": "code_stdout", "expect": "mlx from world hello"},
    {"id": "code-04", "cat": "code", "max_tokens": 1024,
     "prompt": "Напиши на Python программу, печатающую сумму цифр числа 9875. Только число, без пояснений.",
     "check": "code_stdout", "expect": "29"},
    {"id": "code-05", "cat": "code", "max_tokens": 1024,
     "prompt": "Напиши на Python функцию count_vowels(s), считающую гласные (англ., регистронезависимо). "
               "Программа должна печатать только count_vowels('Apple'), без пояснений.",
     "check": "code_stdout", "expect": "2"},
    {"id": "code-06", "cat": "code", "max_tokens": 1024,
     "prompt": "Напиши на Python программу, печатающую квадраты чисел от 1 до 5, каждое с новой строки. "
               "Только вывод, без пояснений.",
     "check": "code_nums", "expect": [1, 4, 9, 16, 25]},

    # --- logic (multiple choice / точные ответы) ---
    {"id": "logic-01", "cat": "logic",
     "prompt": "Все розы — цветы. Некоторые цветы быстро вянут. Какой вывод верный? "
               "A) Все розы быстро вянут B) Некоторые розы — цветы C) Все цветы — розы D) Розы никогда не вянут. "
               "Ответь только буквой.", "check": "mcq", "expect": "B"},
    {"id": "logic-02", "cat": "logic",
     "prompt": "Все зиги — заги. Некоторые заги — пурги. Какой вывод верный? "
               "A) Все зиги — пурги B) Некоторые зиги — пурги C) Из этого ничего однозначно не следует "
               "D) Все пурги — зиги. Ответь только буквой.", "check": "mcq", "expect": "C"},
    {"id": "logic-03", "cat": "logic",
     "prompt": "Продолжи последовательность: 2, 6, 12, 20, 30, ... A) 40 B) 42 C) 44 D) 36. "
               "Ответь только буквой.", "check": "mcq", "expect": "B"},
    {"id": "logic-04", "cat": "logic",
     "prompt": "Ивану 10 лет. Его брат на 3 года старше, а сестра на 2 года младше брата. "
               "Сколько лет сестре? Ответь только число.", "check": "num", "expect": 11},
    {"id": "logic-05", "cat": "logic",
     "prompt": "Сколько месяцев в году имеют 28 дней? A) 1 B) 2 C) 12 D) Ни одного. "
               "Ответь только буквой.", "check": "mcq", "expect": "C"},
    {"id": "logic-06", "cat": "logic",
     "prompt": "Сколько раз за 24 часа часовая и минутная стрелки часов совпадают? "
               "A) 11 B) 12 C) 22 D) 24. Ответь только буквой.", "check": "mcq", "expect": "C"},

    # --- format (следование инструкциям) ---
    {"id": "format-01", "cat": "format",
     "prompt": "Ответь ровно тремя строками. Каждая строка начинается с номера и точки (формат '1. текст'). "
               "Назови три города России.",
     "check": "regex_lines", "pattern": r"^\d+\.\s*\S", "lines": 3},
    {"id": "format-02", "cat": "format",
     "prompt": "Выведи JSON-объект: поле name — столица России, поле year — год её основания (число). "
               "Только JSON, без пояснений.",
     "check": "json_field", "field": "year", "expect": 1147},
    {"id": "format-03", "cat": "format",
     "prompt": "Перечисли через запятую первые 5 чётных чисел, начиная с 2. Только числа через запятую.",
     "check": "nums_exact", "expect": [2, 4, 6, 8, 10]},
    {"id": "format-04", "cat": "format",
     "prompt": "Напиши предложение из ровно 5 слов на тему весны. Ничего кроме предложения.",
     "check": "word_count", "n": 5},
    {"id": "format-05", "cat": "format",
     "prompt": "Ответь одним словом: какого цвета небо в ясный день?",
     "check": "contains_any", "expect": ["голуб", "син"]},

    # --- russian ---
    {"id": "russian-01", "cat": "russian",
     "prompt": "Столица Австралии? Один город.", "check": "contains", "expect": "анберр"},
    {"id": "russian-02", "cat": "russian",
     "prompt": "Поставь множественное число: 'дом, окно, мышь'. Три слова через запятую.",
     "check": "contains_all", "expect": ["дома", "окна", "мыши"]},
    {"id": "russian-03", "cat": "russian",
     "prompt": "Исправь ошибку в слове: 'Корова'. Ответь правильным словом целиком.",
     "check": "contains", "expect": "корова"},
    {"id": "russian-04", "cat": "russian",
     "prompt": "Вставь пропущенные буквы: 'выраж...ние' (слова, передающие мысли). "
               "Ответь словом целиком.",
     "check": "contains", "expect": "выражение"},
    {"id": "russian-05", "cat": "russian",
     "prompt": "Напиши один синоним к слову 'быстрый'. Одно слово.",
     "check": "contains_any", "expect": ["скор", "стрем", "провор", "шуст", "оператив", "поспеш", "торопл"]},

    # --- needle (длинный контекст: факт в заполнителе) ---
    {"id": "needle-01", "cat": "needle", "kind": "needle", "max_tokens": 256,
     "fact": "Код активации системы: ZEBRA-42-777.",
     "question": "Какой код активации системы?", "check": "contains", "expect": "ZEBRA-42-777"},
    {"id": "needle-02", "cat": "needle", "kind": "needle", "max_tokens": 256,
     "fact": "Номер заказа клиента: 84512X.",
     "question": "Какой номер заказа клиента?", "check": "contains", "expect": "84512X"},
    {"id": "needle-03", "cat": "needle", "kind": "needle", "max_tokens": 256,
     "fact": "Менеджер проекта: Анна Петрова.",
     "question": "Кто менеджер проекта? Ответь фамилией.", "check": "contains", "expect": "Петрова"},
]

_FILLER = ("Нейтральный текст-заполнитель для проверки длинного контекста. "
           "В нём нет полезной информации, он нужен только для объёма. ")


def build_prompt(task):
    if task.get("kind") == "needle":
        return (f"Прочитай текст и ответь на вопрос в самом конце.\n\n"
                + _FILLER * 40 + "\n" + task["fact"] + "\n" + _FILLER * 40
                + f"\n\nВопрос: {task['question']}")
    return task["prompt"]


# ---------------- верификаторы ----------------

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers(text):
    return [float(m) if "." in m else int(m) for m in _NUM_RE.findall(text)]


_ANSWER_PHRASE_RE = re.compile(
    r"(?:ответ|answer|правильн\w*|верн\w*)\s*[:\-—–]*\s*\**\(?\s*([A-D])\b", re.IGNORECASE)


def _mcq_letter(text):
    # 1) последний явный «Ответ: X» — модель может self-correct'иться
    #    («Ответ: B — неверно. Пересчитаю… Ответ: C» → итог C, logic-06);
    # 2) иначе ПЕРВАЯ отдельная буква — verbose-ответы с разбором вариантов
    #    («**B** … A — нет, C — нет, D — нет» → итог B, logic-01).
    # Историческая версия брала последнюю букву и давала ложный FAIL на logic-01.
    matches = list(_ANSWER_PHRASE_RE.finditer(text))
    if matches:
        return matches[-1].group(1).upper()
    letters = re.findall(r"(?<![A-Za-zА-Яа-я])([A-D])(?![A-Za-zА-Яа-я])", text)
    return letters[0] if letters else ""


def _extract_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()


def _run_code(code, sandbox, task_id, timeout=15):
    d = Path(sandbox)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{task_id}.py"
    f.write_text(code)
    try:
        r = subprocess.run(["python3", str(f)], capture_output=True, text=True, timeout=timeout)
        return r.stdout, r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        return "", "timeout", -1


def _norm(s):
    return " ".join(str(s).split())


def verify(task, text, sandbox):
    check = task["check"]
    if check == "num":
        nums = _numbers(text)
        return any(abs(n - task["expect"]) < 1e-6 for n in nums), f"nums={nums[:5]} expect={task['expect']}"
    if check == "contains":
        return task["expect"].lower() in text.lower(), _norm(text)[:80]
    if check == "contains_any":
        return any(e.lower() in text.lower() for e in task["expect"]), _norm(text)[:80]
    if check == "contains_all":
        missing = [e for e in task["expect"] if e.lower() not in text.lower()]
        return (not missing), f"missing={missing}"
    if check == "mcq":
        got = _mcq_letter(text)
        return got == task["expect"], f"got={got!r} expect={task['expect']}"
    if check == "nums_exact":
        got = _numbers(text)
        return got == task["expect"], f"got={got} expect={task['expect']}"
    if check == "code_stdout":
        out, err, rc = _run_code(_extract_code(text), sandbox, task["id"])
        if rc != 0:
            return False, f"код упал rc={rc}: {_norm(err)[:100]}"
        return _norm(out) == _norm(task["expect"]), f"out={_norm(out)[:60]!r} expect={task['expect']!r}"
    if check == "code_nums":
        out, err, rc = _run_code(_extract_code(text), sandbox, task["id"])
        if rc != 0:
            return False, f"код упал rc={rc}: {_norm(err)[:100]}"
        got = _numbers(out)
        exp = task["expect"]
        return got == exp or sorted(got) == sorted(exp), f"got={got} expect={exp}"
    if check == "regex_lines":
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        pat = re.compile(task["pattern"])
        ok = len(lines) == task["lines"] and all(pat.match(l) for l in lines)
        return ok, f"lines={len(lines)}/{task['lines']}"
    if check == "word_count":
        words = [w for w in re.split(r"\s+", text.strip()) if w]
        return len(words) == task["n"], f"words={len(words)}/{task['n']}"
    if check == "json_field":
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return False, "JSON не найден"
        try:
            obj = json.loads(m.group(0))
        except Exception as e:
            return False, f"битый JSON: {e}"
        got = obj.get(task["field"])
        exp = task["expect"]
        ok = (got == exp) or (isinstance(got, (int, float)) and abs(got - exp) < 1e-6) \
            or str(got).strip().lower() == str(exp).strip().lower()
        return ok, f"{task['field']}={got!r} expect={exp!r}"
    return False, f"неизвестная проверка {check}"


# ---------------- runner и отчёт ----------------

def run_eval(router, models, tasks, sandbox="/tmp/harness-eval-sandbox", raw_dir=None, verbose=True,
             on_result=None, cancel=None):
    """on_result(row) — колбэк на каждой задаче (прогресс в UI);
    cancel() -> True — прервать прогон (возвращает уже накопленное)."""
    results = []
    for model in models:
        b, mid = router.resolve(model=model)
        for t in tasks:
            if cancel and cancel():
                return results
            prompt = build_prompt(t)
            mt = t.get("max_tokens", 512)
            t0 = time.time()
            res = b.chat([{"role": "user", "content": prompt}], model=mid,
                         temperature=0.0, max_tokens=mt,
                         chat_template_kwargs={"enable_thinking": False})
            elapsed = time.time() - t0
            passed, detail = verify(t, res.content, sandbox)
            if elapsed > 60:  # затык сервера (подгрузка/своп модели), а не провал качества
                detail += " [ЗАДЕРЖКА >60с — не чистый провал, см. FINDINGS §11]"
            if not passed and raw_dir:
                d = Path(raw_dir) / mid.replace("/", "_")
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{t['id']}.txt").write_text(res.content or "(пустой ответ)")
            row = {"model": mid, "id": t["id"], "cat": t["cat"], "passed": passed,
                   "detail": detail, "sec": round(elapsed, 1),
                   "gen_tps": round(res.metrics.get("gen_tps", 0), 1)}
            results.append(row)
            if on_result:
                on_result(row)
            if verbose:
                short = mid.replace("Qwen4-35B-A3B-", "")
                print(f"  [{'OK ' if passed else 'FAIL'}] {short:12s} {t['id']}: {detail[:70]}", flush=True)
    return results


def scorecard(results):
    models = sorted({r["model"] for r in results})
    cats = sorted({r["cat"] for r in results})
    table = {}
    for m in models:
        for c in cats:
            rows = [r for r in results if r["model"] == m and r["cat"] == c]
            table[(m, c)] = (sum(r["passed"] for r in rows), len(rows))
    return models, cats, table


def render_md(results, models, cats, table):
    short = lambda m: m.replace("Qwen4-35B-A3B-", "")
    lines = ["# Eval качества квантов: " + " vs ".join(short(m) for m in models), "",
             f"_Запуск: {time.strftime('%d.%m.%Y %H:%M')}; temperature=0; enable_thinking=false; "
             f"задач на модель: {len(results) // len(models)}._", "",
             "| Категория | " + " | ".join(short(m) for m in models) + " |",
             "|---|" + "---|" * len(models)]
    for c in cats:
        lines.append(f"| {c} | " + " | ".join(f"{table[(m, c)][0]}/{table[(m, c)][1]}" for m in models) + " |")
    lines.append("| **ИТОГО** | " + " | ".join(
        f"**{sum(r['passed'] for r in results if r['model'] == m)}/{sum(1 for r in results if r['model'] == m)}**"
        for m in models) + " |")
    fails = [r for r in results if not r["passed"]]
    if fails:
        lines += ["", "## Провалы", ""]
        for r in fails:
            lines.append(f"- **{short(r['model'])} / {r['id']}**: {r['detail'][:130]}")
    lines += ["", "---", "",
              "_Отчёт сгенерирован `harness eval`; анализ и выводы — `bench/FINDINGS.md` §11._"]
    return "\n".join(lines) + "\n"
