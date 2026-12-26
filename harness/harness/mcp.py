"""Минимальный MCP-клиент (stdio, JSON-RPC 2.0): запуск сервера, tools/list, tools/call.

Конфиг: "mcp_servers": [{"name": "...", "command": "...", "args": [...]}].
Инструменты мержатся в Toolset с именами mcp__<сервер>__<инструмент>.
"""
import json
import subprocess
import threading
import time


class MCPError(RuntimeError):
    pass


class MCPClient:
    def __init__(self, name, command, args=None, timeout=30):
        self.name = name
        self.command = command
        self.args = args or []
        self.timeout = timeout
        self.proc = None
        self._id = 0
        self._lock = threading.Lock()

    def start(self):
        self.proc = subprocess.Popen(
            [self.command] + self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "my-hurness", "version": "0.1.0"}})
        self._notify("notifications/initialized", {})
        return self

    def _send(self, obj):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _request(self, method, params):
        with self._lock:
            self._id += 1
            rid = self._id
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            deadline = time.time() + self.timeout
            while time.time() < deadline:
                line = self.proc.stdout.readline()
                if not line:
                    raise MCPError(f"MCP '{self.name}': сервер закрыл соединение")
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") == rid:
                    if "error" in msg:
                        raise MCPError(f"MCP '{self.name}' {method}: {msg['error']}")
                    return msg.get("result", {})
            raise MCPError(f"MCP '{self.name}': timeout на {method}")

    def _notify(self, method, params):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def list_tools(self):
        return self._request("tools/list", {}).get("tools", [])

    def call_tool(self, name, arguments):
        res = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        parts = [b.get("text", "") for b in res.get("content", []) if b.get("type") == "text"]
        out = "\n".join(parts) or "(пусто)"
        if res.get("isError"):
            return f"[ошибка MCP-инструмента] {out}"
        return out

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
