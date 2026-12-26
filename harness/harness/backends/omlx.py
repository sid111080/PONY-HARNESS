"""oMLX — основной движок проекта (bench/FINDINGS.md §9).

Проверенный пресет (M2 Max 96 GB, Qwen4-35B-A3B-MLX-4bit + MTP автоматически;
с 24.12 корневой --model-dir: 35B + Qwen3.5-2B, FINDINGS §16):
    ~/.venvs-omlx/bin/omlx serve --model-dir /Users/alexander/models --host 127.0.0.1 --port 8125 --memory-guard off
Замерено 21.12: decode med 103.6 t/s (p5–p95 100.3–104.3), 18k warm 77.6 t/s,
TTFT 18k warm 0.26–0.30 с, cold prefill 18k 405–413 t/s, 30 мин без деградации.
`--memory-guard off` обязателен (иначе enforcer роняет decode до 37.6 t/s).
"""
from .base import BackendUnavailable
from .openai_compat import OpenAICompat

SERVE_PRESET = ("~/.venvs-omlx/bin/omlx serve --model-dir /Users/alexander/models "
                "--host 127.0.0.1 --port 8125 --memory-guard off "
                "--paged-ssd-cache-dir /Users/alexander/omlx-cache")


class OMLXBackend(OpenAICompat):
    type_name = "omlx"

    def serve_preset(self) -> str:
        return SERVE_PRESET

    def hint(self) -> str:
        return (f"oMLX недоступен на {self.base_url}. Запуск: {SERVE_PRESET} "
                "(корневой каталог /Users/alexander/models должен содержать подкаталоги моделей: "
                "Qwen4-35B-A3B-MLX-4bit, Qwen3.5-2B-MLX-4bit)")

    def health(self) -> bool:
        try:
            return super().health()
        except BackendUnavailable:
            return False
