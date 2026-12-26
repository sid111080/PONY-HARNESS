import json

para = (
    "Agentic harnesses keep a stable prefix: system prompt, tool schemas, and an append-only "
    "history of messages and tool results. The KV cache for that prefix can be reused across "
    "steps if nothing in the middle of the sequence changes. "
)
prompt = (
    "You are a coding agent. Below is a long context of repeated notes. "
    + para * 380
    + "\n\nQuestion: summarize the main idea of the notes above in two sentences."
)
print(
    json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128,
            "temperature": 0,
            "stream": False,
        }
    )
)
