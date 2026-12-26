#!/usr/bin/env python3
"""Mock MCP-сервер для тестов harness-клиента: один инструмент add(a, b)."""
import json
import sys


def respond(rid, result):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}) + "\n")
    sys.stdout.flush()


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, rid = msg.get("method"), msg.get("id")
        if method == "initialize":
            respond(rid, {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                          "serverInfo": {"name": "mock", "version": "0.1"}})
        elif method == "notifications/initialized":
            pass  # уведомление — ответа не требует
        elif method == "tools/list":
            respond(rid, {"tools": [{
                "name": "add",
                "description": "Сложить два числа",
                "inputSchema": {"type": "object",
                                "properties": {"a": {"type": "number"},
                                               "b": {"type": "number"}},
                                "required": ["a", "b"]}}]})
        elif method == "tools/call":
            p = msg.get("params", {})
            if p.get("name") == "add":
                try:
                    total = p["arguments"]["a"] + p["arguments"]["b"]
                    respond(rid, {"content": [{"type": "text", "text": str(total)}]})
                except Exception as e:
                    respond(rid, {"content": [{"type": "text", "text": str(e)}], "isError": True})
            else:
                respond(rid, {"content": [{"type": "text", "text": "unknown tool"}], "isError": True})
        elif rid is not None:
            respond(rid, {})


if __name__ == "__main__":
    main()
