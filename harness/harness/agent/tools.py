"""Минимальный набор инструментов (этап 1): calculator, файлы и shell в песочнице.

Безопасность: файловые операции и shell жёстко ограничены sandbox_root;
калькулятор — whitelist AST без импортов и атрибутов.
"""
import ast
import json
import operator
import os
import pwd
import secrets
import subprocess
import threading
from pathlib import Path

# Инструменты записи/исполнения: по умолчанию требуют подтверждения пользователя
# (Unsloth-style «один раз / всегда / запретить»). Конфиг permissions.confirm
# переопределяет дефолт полностью; permissions.allow — постоянные разрешения
# («Всегда»), persistятся в config.json сервером /api/approval.
DEFAULT_CONFIRM_TOOLS = {"write_file", "edit_file", "run_shell"}

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_MAX_POW = 512


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow):
            r = _safe_eval(node.right)
            if abs(r) > _MAX_POW:
                raise ValueError(f"Слишком большая степень (>|{_MAX_POW}|)")
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Выражение содержит недопустимые элементы (только числа и + - * / // % **)")


class Toolset:
    """Реестр инструментов: JSON-схемы для function calling + dispatch.

    Права (этап 4): permissions={"confirm": [...], "deny": [...]};
    approver — callback(name, args_json) -> bool для инструментов из confirm.
    MCP: register_mcp(client) подключает внешние инструменты (имена mcp__<сервер>__<инструмент>).
    """

    def __init__(self, sandbox_root: str, shell_timeout: int = 120,  # было 30: pip/сборки падали по таймауту → ретраи (замер 27.12)
                 permissions=None, approver=None, shots_dir=None):
        self.sandbox = Path(sandbox_root).resolve()
        self.shell_timeout = shell_timeout
        self.sandbox.mkdir(parents=True, exist_ok=True)
        self.permissions = permissions or {}
        self.approver = approver
        # каталог скриншотов (тулз screenshot): веб передаёт смонтированный
        self.shots = Path(shots_dir).resolve() if shots_dir else self.sandbox / ".screenshots"
        self.last_screenshot = None  # маркер для Agent.stream: {"name", "path"}
        self.mcp = {}          # full_name -> (client, server_tool_name)
        self.mcp_servers = {}  # server_name -> client
        self._mcp_schemas = {}  # full_name -> OpenAI-схема

    # --- политика доверия: deny > allow > confirm ---

    def _confirm_set(self) -> set:
        """Явный permissions.confirm переопределяет дефолт (write/execute)."""
        c = self.permissions.get("confirm")
        return set(c) if c else set(DEFAULT_CONFIRM_TOOLS)

    def needs_confirmation(self, name: str) -> bool:
        """Нужно ли подтверждение пользователя перед вызовом инструмента.

        deny — не спрашиваем (вызов и так заблокирован); allow («Всегда»)
        — не спрашиваем; иначе — по confirm-множеству."""
        if name in set(self.permissions.get("deny", [])):
            return False
        if name in set(self.permissions.get("allow", [])):
            return False
        return name in self._confirm_set()

    # --- schemas (OpenAI function calling) ---
    def schemas(self) -> list:
        base = [
            {"type": "function", "function": {
                "name": "calculator",
                "description": "Вычислить арифметическое выражение (+ - * / // % **).",
                "parameters": {"type": "object",
                               "properties": {"expression": {"type": "string",
                                                              "description": "Например: 17*23+4"}},
                               "required": ["expression"]}}},
            {"type": "function", "function": {
                "name": "screenshot",
                "description": ("Сделать скриншот: экран Android-эмулятора "
                                "(source='emulator', через adb screencap) или экрана Mac "
                                "(source='screen'). Снимок увидит пользователь и получит "
                                "модель для анализа."),
                "parameters": {"type": "object",
                               "properties": {
                                   "source": {"type": "string",
                                              "enum": ["emulator", "screen"],
                                              "description": "Источник: emulator — Android-эмулятор, screen — экран Mac"},
                                   "path": {"type": "string",
                                            "description": "Имя файла (опционально, по умолчанию авто)"}},
                               "required": []}}},
            {"type": "function", "function": {
                "name": "read_file",
                "description": "Прочитать текстовый файл из песочницы.",
                "parameters": {"type": "object",
                               "properties": {"path": {"type": "string"}},
                               "required": ["path"]}}},
            {"type": "function", "function": {
                "name": "write_file",
                "description": "Записать текстовый файл в песочницу (создаёт каталоги).",
                "parameters": {"type": "object",
                               "properties": {"path": {"type": "string"},
                                              "content": {"type": "string"}},
                               "required": ["path", "content"]}}},
            {"type": "function", "function": {
                "name": "list_dir",
                "description": "Список файлов и каталогов в песочнице.",
                "parameters": {"type": "object",
                               "properties": {"path": {"type": "string",
                                                        "description": "Пустая строка = корень песочницы"}},
                               "required": []}}},
            {"type": "function", "function": {
                "name": "run_shell",
                "description": "Выполнить bash-команду в песочнице (timeout 30s).",
                "parameters": {"type": "object",
                               "properties": {"command": {"type": "string"}},
                               "required": ["command"]}}},
            {"type": "function", "function": {
                "name": "edit_file",
                "description": "Заменить первое вхождение old_string в файле (песочница).",
                "parameters": {"type": "object",
                               "properties": {"path": {"type": "string"},
                                              "old_string": {"type": "string"},
                                              "new_string": {"type": "string"}},
                               "required": ["path", "old_string", "new_string"]}}},
            {"type": "function", "function": {
                "name": "search",
                "description": "Regex-поиск по файлам песочницы (формат file:line: текст).",
                "parameters": {"type": "object",
                               "properties": {"pattern": {"type": "string"},
                                              "path": {"type": "string",
                                                       "description": "Каталог, по умолчанию '.'"},
                                              "max_results": {"type": "integer"}},
                               "required": ["pattern"]}}},
        ]
        return base + list(self._mcp_schemas.values())

    # --- песочница ---
    def _resolve(self, p: str) -> Path:
        p = str(p or "").strip()
        path = Path(p) if os.path.isabs(p) else self.sandbox / p
        path = path.resolve()
        if path != self.sandbox and not str(path).startswith(str(self.sandbox) + os.sep):
            raise PermissionError(f"Путь вне песочницы ({self.sandbox}): {p}")
        return path

    # --- реализация ---
    def calculator(self, expression: str) -> str:
        tree = ast.parse(str(expression), mode="eval")
        return str(_safe_eval(tree))

    def read_file(self, path: str) -> str:
        p = self._resolve(path)
        if p.is_dir():
            # actionable error: модель должна сама исправиться на list_dir
            return (f"ERROR: '{path}' — это каталог, а не файл. "
                    f"Для просмотра содержимого используй list_dir с путём '{path}'.")
        if not p.exists():
            return (f"ERROR: файл не найден: {path}. Проверь путь; "
                    f"список каталога — list_dir.")
        return p.read_text(errors="replace")[:20000]

    def write_file(self, path: str, content: str) -> str:
        p = self._resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(content))
        return f"OK: записано {len(str(content))} байт в {path}"

    def list_dir(self, path: str = "") -> str:
        p = self._resolve(path or ".")
        if p.is_file():
            return (f"ERROR: '{path}' — это файл, а не каталог. "
                    f"Для чтения содержимого используй read_file.")
        if not p.exists():
            return (f"ERROR: каталог не найден: {path}. "
                    f"Проверь путь или покажи список родительского каталога.")
        items = sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name))
        return "\n".join(f"{'f' if i.is_file() else 'd'} {i.name}" for i in items[:200]) or "(пусто)"

    def _env(self):
        """Реальный HOME из pwd, а не из окружения сервера: bash разворачивает ~
        по $HOME, а Android SDK/emulator ищут $HOME/.android — подменённый HOME
        ломал поиск AVD («Unknown AVD name» при существующем Pixel_10a,
        поймано 26.12 в сессии web-2026-12-26-1727)."""
        return {"HOME": pwd.getpwuid(os.getuid()).pw_dir,
                **{k: v for k, v in os.environ.items() if k != "HOME"}}

    def run_shell(self, command: str) -> str:
        try:
            r = subprocess.run(["/bin/bash", "-c", str(command)], cwd=self.sandbox,
                               env=self._env(), capture_output=True, text=True,
                               timeout=self.shell_timeout)
            out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr else "")
            return f"[exit {r.returncode}]\n{out[:8000]}".strip() or f"[exit {r.returncode}] (пусто)"
        except subprocess.TimeoutExpired:
            return (f"ERROR: timeout {self.shell_timeout}s — для долгих сборок/установок "
                    f"запускай: nohup <cmd> > /tmp/task.log 2>&1 & и читай лог следующим шагом")

    # --- скриншоты (эмулятор / экран Mac) ---

    def _adb_path(self):
        """adb из PATH или из Android SDK (реальный HOME)."""
        try:
            r = subprocess.run(
                ["/bin/bash", "-c",
                 "command -v adb 2>/dev/null || echo $HOME/Library/Android/sdk/platform-tools/adb"],
                env=self._env(), capture_output=True, text=True, timeout=10)
            for line in reversed((r.stdout or "").strip().splitlines()):
                line = line.strip()
                if line and os.path.exists(line) and os.access(line, os.X_OK):
                    return line
        except Exception:  # noqa: BLE001
            pass
        return None

    def _capture_emulator(self, out: Path) -> str:
        """adb exec-out screencap -p → PNG в stdout → файл. '' если успех."""
        adb = self._adb_path()
        if not adb:
            return ("ERROR: adb не найден (PATH и ~/Library/Android/sdk/platform-tools). "
                    "Установи Android SDK или используй source='screen'.")
        r = subprocess.run(
            ["/bin/bash", "-c", f"'{adb}' devices | awk 'NR>1 && $2==\"device\" {{print $1; exit}}'"],
            env=self._env(), capture_output=True, text=True, timeout=15)
        dev = (r.stdout or "").strip()
        if not dev:
            return "ERROR: нет подключённых устройств (adb devices пуст) — эмулятор не запущен?"
        r = subprocess.run([adb, "-s", dev, "exec-out", "screencap", "-p"],
                           env=self._env(), capture_output=True, timeout=30)
        if r.returncode != 0 or not r.stdout:
            return f"ERROR: screencap не удался: {(r.stderr or b'')[:200]!r}"
        out.write_bytes(r.stdout)
        return ""

    def _capture_screen(self, out: Path) -> str:
        """screencapture -x (macOS, без звука). '' если успех."""
        try:
            r = subprocess.run(["screencapture", "-x", str(out)],
                               env=self._env(), capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            return "ERROR: screencapture недоступен (только macOS)"
        if r.returncode != 0:
            return f"ERROR: screencapture: {(r.stderr or '').strip()[:200]}"
        return ""

    def screenshot(self, source: str = "screen", path: str = "") -> str:
        """Скриншот эмулятора (adb) или экрана Mac. Возвращает OK+путь;
        Agent.stream по last_screenshot шлёт картинку модели (VLM) и юзеру."""
        name = str(path or "").strip()
        if not name:
            import time as _t
            name = f"screen_{int(_t.time())}.png"
        name = Path(name).name  # только имя файла — без path traversal
        name = "".join(c if c.isalnum() or c in ".-_" else "_" for c in name)
        if not name.lower().endswith(".png"):
            name += ".png"
        out = self.shots / name
        try:
            self.shots.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            return f"ERROR: не создан каталог скриншотов: {e}"
        err = self._capture_emulator(out) if str(source) == "emulator" else self._capture_screen(out)
        if err:
            return err
        if not out.exists() or out.stat().st_size == 0:
            return "ERROR: скриншот пустой (проверь разрешения macOS на запись экрана?)"
        self.last_screenshot = {"name": name, "path": str(out)}
        return f"OK: скриншот сохранён: {out}"

    def edit_file(self, path: str, old_string: str, new_string: str) -> str:
        p = self._resolve(path)
        if not p.is_file():
            return f"ERROR: файл не найден: {path}"
        text = p.read_text(errors="replace")
        if old_string not in text:
            return f"ERROR: old_string не найден в {path}"
        count = text.count(old_string)
        p.write_text(text.replace(old_string, new_string, 1))
        return f"OK: заменено первое вхождение в {path} (всего вхождений: {count})"

    def search(self, pattern: str, path: str = ".", max_results: int = 50) -> str:
        import re
        root = self._resolve(path or ".")
        if not root.is_dir():
            return f"ERROR: каталог не найден: {path}"
        try:
            rx = re.compile(pattern)
        except re.error as e:
            return f"ERROR: невалидный regex: {e}"
        hits = []
        for f in sorted(root.rglob("*")):
            if not f.is_file() or f.stat().st_size > 1_000_000:
                continue
            if any(part in {".git", "__pycache__", "node_modules"} for part in f.parts):
                continue
            try:
                for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{f.relative_to(self.sandbox)}:{i}: {line.strip()[:200]}")
                        if len(hits) >= max_results:
                            return "\n".join(hits) + f"\n(лимит {max_results})"
            except Exception:
                continue
        return "\n".join(hits) if hits else "(совпадений нет)"

    # --- MCP ---
    def register_mcp(self, client) -> int:
        """Подключить инструменты MCP-сервера; возвращает число зарегистрированных."""
        self.mcp_servers[client.name] = client
        n = 0
        for t in client.list_tools():
            full = f"mcp__{client.name}__{t['name']}"
            self.mcp[full] = (client, t["name"])
            self._mcp_schemas[full] = {"type": "function", "function": {
                "name": full, "description": t.get("description", ""),
                "parameters": t.get("inputSchema", {"type": "object", "properties": {}})}}
            n += 1
        return n

    # --- dispatch ---
    def dispatch(self, name: str, arguments_json: str) -> str:
        deny = set(self.permissions.get("deny", []))
        allow = set(self.permissions.get("allow", []))
        confirm = self._confirm_set()
        if name in deny:
            return f"ERROR: инструмент '{name}' запрещён правами (deny)"
        if name in allow:
            pass  # постоянное разрешение («Всегда») — без подтверждения
        elif name in confirm and self.approver and not self.approver(name, arguments_json):
            return f"ERROR: пользователь отклонил инструмент '{name}'"
        try:
            args = json.loads(arguments_json) if arguments_json else {}
        except json.JSONDecodeError:
            args = {}
        if name in self.mcp:
            client, server_tool = self.mcp[name]
            try:
                return client.call_tool(server_tool, args if isinstance(args, dict) else {})
            except Exception as e:
                return f"ERROR: MCP {name}: {type(e).__name__}: {e}"
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or not callable(fn):
            return f"ERROR: неизвестный инструмент: {name}"
        return str(fn(**args)) if isinstance(args, dict) else str(fn(args))


class ApprovalGate:
    """Общий реестр запросов разрешения (решение в одном потоке, ожидание в другом).

    Веб-чат: SSE-стрим агентской петли регистрирует запрос (request) и ждёт
    решения (wait), UI решает через POST /api/approval (decide). Toolset об
    этом ничего не знает: политика — в needs_confirmation, стрим зовёт гейт
    только для инструментов, которым оно нужно. CLI идёт прежним путём
    (approver-колбэк в dispatch)."""

    def __init__(self, timeout: float = 300.0):
        self.timeout = timeout
        self._pending = {}  # aid -> {"event", "decision", "name", "args"}

    def request(self, name: str, args: str, session: str = None) -> str:
        aid = secrets.token_hex(6)
        self._pending[aid] = {"event": threading.Event(), "decision": None,
                              "name": name, "args": args, "session": session}
        return aid

    def info(self, aid: str):
        """Карточка запроса (для POST-эндпоинта): name/args или None."""
        return self._pending.get(aid)

    def decide(self, aid: str, decision: str) -> bool:
        """decision: 'once'|'always'|'deny'. True — запрос найден."""
        p = self._pending.get(aid)
        if not p:
            return False
        p["decision"] = decision
        p["event"].set()
        return True

    def wait(self, aid: str) -> str:
        """Блокируется до решения; 'timeout', если не ответили за timeout."""
        p = self._pending.get(aid)
        if p is None:
            return "deny"
        got = p["event"].wait(self.timeout)
        self._pending.pop(aid, None)  # one-shot
        if not got:
            return "timeout"
        return p["decision"] or "timeout"
