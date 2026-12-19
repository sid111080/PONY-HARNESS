# Каталог моделей (ТЗ F1)

**В MVP — только локальные модели.** Загрузка по сети из скоупа исключена (ТЗ 4.0):
модель размещается здесь вручную или внешней утилитой (например, `hf download` вне процесса сервера).

## Ожидаемая структура

```
models/
├── <имя-модели>/                    # MLX-каталог (safetensors)
│   ├── config.json                  # архитектура, sloi, attn, kvanty
│   ├── model-00001-of-0000N.safetensors
│   ├── tokenizer.json | tokenizer.model | vocab.json + merges.txt
│   ├── chat_template.jinja
│   └── preprocessor_config.json     # если vision
├── <имя-модели>.gguf                # либо single-file GGUF
└── ...                              # LoRA-адаптеры Unsloth: <база>/adapters/<имя>/
```

## Правила

- Имя каталога/файла = имя модели в API (`GET /v1/models`, `model` в запросах).
- Перед загрузкой сервер проверяет свободное место на диске (минимум из конфига) и лимиты памяти.
- Крупная MoE (напр. Qwen3-Next-80B-A3B 4-bit) занимает ~42–45 ГБ; учитывайте SSD-кэш экспертов.
- Каталог не коммитится в git (см. .gitignore).
