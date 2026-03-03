"""Server configuration — CLI args + environment variables."""

import argparse
import os
from dataclasses import dataclass, field
from typing import List, Optional


# ── Model IDs on HuggingFace ──────────────────────────────────────────────────
MODEL_IDS = {
    "base":         "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "base_hq":      "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "custom_voice": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "voice_design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
}

ALL_MODEL_KEYS = list(MODEL_IDS.keys())
DEFAULT_MODELS = ["base"]


@dataclass
class ServerConfig:
    """Parsed server configuration."""

    host: str = "0.0.0.0"
    port: int = 8100
    models_to_load: List[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    voices_dir: str = ""          # resolved at runtime
    log_level: str = "info"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"

    def __post_init__(self):
        if not self.voices_dir:
            # voices/ lives at the project root (next to start.py)
            self.voices_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "voices",
            )


def parse_args(argv: Optional[List[str]] = None) -> ServerConfig:
    """Parse CLI arguments into a ServerConfig."""
    parser = argparse.ArgumentParser(description="Qwen3-TTS API Server")
    parser.add_argument("--host", default=os.getenv("TTS_HOST", "0.0.0.0"), help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=int(os.getenv("TTS_PORT", "8100")), help="Bind port (default: 8100)")
    parser.add_argument(
        "--models",
        default=os.getenv("TTS_MODELS", "base"),
        help=f"Comma-separated model keys to pre-load. Options: {', '.join(ALL_MODEL_KEYS)}, all (default: base)",
    )
    parser.add_argument("--voices-dir", default=os.getenv("TTS_VOICES_DIR", ""), help="Voice registry directory")
    parser.add_argument("--log-level", default=os.getenv("TTS_LOG_LEVEL", "info"), help="Log level (default: info)")
    parser.add_argument("--dtype", default=os.getenv("TTS_DTYPE", "bfloat16"), help="Model dtype (default: bfloat16)")

    args = parser.parse_args(argv)

    # Resolve model list
    models_str: str = args.models.strip()
    if models_str.lower() == "all":
        models_to_load = list(ALL_MODEL_KEYS)
    else:
        models_to_load = [m.strip() for m in models_str.split(",") if m.strip()]
        for m in models_to_load:
            if m not in MODEL_IDS:
                parser.error(f"Unknown model key '{m}'. Valid: {', '.join(ALL_MODEL_KEYS)}, all")

    return ServerConfig(
        host=args.host,
        port=args.port,
        models_to_load=models_to_load,
        voices_dir=args.voices_dir,
        log_level=args.log_level,
        dtype=args.dtype,
    )
