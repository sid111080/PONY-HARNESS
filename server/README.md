# server/ — Swift-сервер инференса (этап 1+)

Планируемая структура SwiftPM-пакета (ТЗ §6):

```
server/
├── Package.swift              # зависимости: mlx-swift (+locked), vapor
├── Sources/
│   ├── MyHarnessServer/       # исполняемый файл: main, конфигурация (CLI > env > YAML)
│   ├── APIGateway/            # Vapor-роуты: /v1/chat/completions, /v1/completions,
│   │                          #   /v1/models, /health, /metrics; SSE-стриминг
│   ├── Scheduler/             # actor: очередь, continuous batching, fair scheduling,
│   │                          #   отмена по disconnect/timeout
│   ├── Engine/                # actor: токенизация, forward через Metal, семплинг, KV-кэш
│   ├── Tokenizer/             # нативные BPE/SentencePiece/WordPiece/Unigram + Python-фолбэк
│   ├── ModelManager/          # реестр моделей, load/unload, лимиты памяти, dual-model
│   └── Metrics/               # JSON-логи, Prometheus-метрики
└── Tests/
```

Статус: каркас будет создан после утверждения аналитической записки (этап 0 гейт, ТЗ §3).
