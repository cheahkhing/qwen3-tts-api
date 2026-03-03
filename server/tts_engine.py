"""TTS Engine — model management, voice registry, and generation."""

import asyncio
import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import MODEL_IDS, ServerConfig

logger = logging.getLogger("tts_engine")


@dataclass
class RegisteredVoice:
    """Metadata + cached prompt for a registered voice."""
    voice_id: str
    mode: str                          # "icl" or "x_vector"
    quality: str                       # "standard" or "high"
    registered_at: str                 # ISO 8601
    ref_text: Optional[str] = None
    prompt_items: Any = None           # List[VoiceClonePromptItem] — set after loading


class TTSEngine:
    """
    Manages Qwen3-TTS model lifecycle, voice registry, and inference.

    Thread safety: all GPU inference is serialized through an asyncio Lock.
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self._models: Dict[str, Any] = {}       # model_key → Qwen3TTSModel
        self._lock = asyncio.Lock()
        self._voices: Dict[str, RegisteredVoice] = {}

        os.makedirs(config.voices_dir, exist_ok=True)

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self, model_key: str):
        """Load a single model by key. Blocks until done."""
        if model_key in self._models:
            return

        from qwen_tts import Qwen3TTSModel

        model_id = MODEL_IDS[model_key]
        logger.info("Loading model: %s (%s) ...", model_key, model_id)
        t0 = time.time()

        model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map="cuda",
            dtype=self.config.dtype,
            attn_implementation=self.config.attn_implementation,
        )
        self._models[model_key] = model
        logger.info("Model %s loaded in %.1fs", model_key, time.time() - t0)

    def load_startup_models(self):
        """Load models specified in config at server startup."""
        for key in self.config.models_to_load:
            self._load_model(key)

    def _ensure_model(self, model_key: str):
        """Lazy-load a model if not already loaded."""
        if model_key not in self._models:
            self._load_model(model_key)
        return self._models[model_key]

    def get_loaded_model_keys(self) -> List[str]:
        """Return list of currently loaded model keys."""
        return list(self._models.keys())

    # ── Voice registry ────────────────────────────────────────────────────────

    def _voice_dir(self, voice_id: str) -> str:
        return os.path.join(self.config.voices_dir, voice_id)

    def _save_voice_metadata(self, voice: RegisteredVoice, wav_bytes: bytes):
        """Persist voice metadata + WAV to disk."""
        vdir = self._voice_dir(voice.voice_id)
        os.makedirs(vdir, exist_ok=True)
        meta = {
            "voice_id": voice.voice_id,
            "mode": voice.mode,
            "quality": voice.quality,
            "registered_at": voice.registered_at,
            "ref_text": voice.ref_text,
        }
        with open(os.path.join(vdir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        with open(os.path.join(vdir, "ref_audio.wav"), "wb") as f:
            f.write(wav_bytes)

    def load_persisted_voices(self):
        """Load all voices from the voices/ directory on startup."""
        if not os.path.isdir(self.config.voices_dir):
            return

        for name in os.listdir(self.config.voices_dir):
            meta_path = os.path.join(self.config.voices_dir, name, "meta.json")
            wav_path = os.path.join(self.config.voices_dir, name, "ref_audio.wav")
            if not os.path.isfile(meta_path) or not os.path.isfile(wav_path):
                continue
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)

                voice = RegisteredVoice(
                    voice_id=meta["voice_id"],
                    mode=meta["mode"],
                    quality=meta["quality"],
                    registered_at=meta["registered_at"],
                    ref_text=meta.get("ref_text"),
                )

                # Determine which model to use for recomputing prompt
                model_key = "base_hq" if voice.quality == "high" else "base"
                model = self._ensure_model(model_key)

                x_vector_only = voice.mode == "x_vector"
                prompt_items = model.create_voice_clone_prompt(
                    ref_audio=wav_path,
                    ref_text=voice.ref_text if not x_vector_only else None,
                    x_vector_only_mode=x_vector_only,
                )
                voice.prompt_items = prompt_items
                self._voices[voice.voice_id] = voice
                logger.info("Loaded persisted voice: %s (quality=%s)", voice.voice_id, voice.quality)
            except Exception:
                logger.exception("Failed to load voice '%s'", name)

    def get_voice(self, voice_id: str) -> Optional[RegisteredVoice]:
        return self._voices.get(voice_id)

    def list_voices(self) -> List[RegisteredVoice]:
        return list(self._voices.values())

    def delete_voice(self, voice_id: str) -> bool:
        if voice_id not in self._voices:
            return False
        del self._voices[voice_id]
        vdir = self._voice_dir(voice_id)
        if os.path.isdir(vdir):
            shutil.rmtree(vdir, ignore_errors=True)
        return True

    async def register_voice(
        self,
        voice_id: str,
        ref_audio_base64: str,
        ref_text: Optional[str],
        quality: str,
    ) -> RegisteredVoice:
        """Register a new voice from base64 audio."""
        import base64

        # Decode audio
        wav_bytes = base64.b64decode(ref_audio_base64)

        # Write to temp file for model input
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            tmp.write(wav_bytes)
            tmp.close()

            model_key = "base_hq" if quality == "high" else "base"
            x_vector_only = ref_text is None or ref_text.strip() == ""
            mode = "x_vector" if x_vector_only else "icl"

            async with self._lock:
                model = self._ensure_model(model_key)
                prompt_items = model.create_voice_clone_prompt(
                    ref_audio=tmp.name,
                    ref_text=ref_text if not x_vector_only else None,
                    x_vector_only_mode=x_vector_only,
                )
        finally:
            os.unlink(tmp.name)

        voice = RegisteredVoice(
            voice_id=voice_id,
            mode=mode,
            quality=quality,
            registered_at=datetime.now(timezone.utc).isoformat(),
            ref_text=ref_text,
            prompt_items=prompt_items,
        )

        # Persist
        self._save_voice_metadata(voice, wav_bytes)
        self._voices[voice_id] = voice
        return voice

    # ── Generation ────────────────────────────────────────────────────────────

    async def generate_custom_voice(
        self,
        text: str,
        speaker: str,
        language: str = "Auto",
        instruct: str = "",
    ) -> Tuple[np.ndarray, int]:
        """Generate speech with a built-in speaker."""
        async with self._lock:
            model = self._ensure_model("custom_voice")
            wavs, sr = model.generate_custom_voice(
                text=text,
                speaker=speaker,
                language=language,
                instruct=instruct,
            )
        return wavs[0], sr

    async def generate_voice_clone(
        self,
        text: str,
        language: str = "Auto",
        ref_audio_base64: Optional[str] = None,
        ref_text: Optional[str] = None,
        voice_id: Optional[str] = None,
        quality: str = "standard",
    ) -> Tuple[np.ndarray, int]:
        """Generate speech by cloning a voice."""
        import base64

        if voice_id:
            # Use registered voice
            voice = self._voices.get(voice_id)
            if voice is None:
                raise ValueError(f"Voice '{voice_id}' not found")

            # Use the model that matches the registered quality, or fallback
            model_key = "base_hq" if voice.quality == "high" else "base"

            async with self._lock:
                model = self._ensure_model(model_key)
                wavs, sr = model.generate_voice_clone(
                    text=text,
                    language=language,
                    voice_clone_prompt=voice.prompt_items,
                )
            return wavs[0], sr

        if not ref_audio_base64:
            raise ValueError("Either voice_id or ref_audio_base64 must be provided")

        # Decode and write to temp file
        wav_bytes = base64.b64decode(ref_audio_base64)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            tmp.write(wav_bytes)
            tmp.close()

            model_key = "base_hq" if quality == "high" else "base"
            x_vector_only = ref_text is None or ref_text.strip() == ""

            async with self._lock:
                model = self._ensure_model(model_key)
                wavs, sr = model.generate_voice_clone(
                    text=text,
                    language=language,
                    ref_audio=tmp.name,
                    ref_text=ref_text if not x_vector_only else None,
                    x_vector_only_mode=x_vector_only,
                )
        finally:
            os.unlink(tmp.name)

        return wavs[0], sr

    async def generate_voice_design(
        self,
        text: str,
        instruct: str,
        language: str = "Auto",
    ) -> Tuple[np.ndarray, int]:
        """Generate speech with a designed voice."""
        async with self._lock:
            model = self._ensure_model("voice_design")
            wavs, sr = model.generate_voice_design(
                text=text,
                instruct=instruct,
                language=language,
            )
        return wavs[0], sr

    # ── Info helpers ──────────────────────────────────────────────────────────

    def get_speakers(self) -> List[Dict[str, str]]:
        """Get speakers from the custom_voice model (lazy-loads if needed)."""
        model = self._ensure_model("custom_voice")
        names = model.get_supported_speakers() or []
        # Speaker language mapping
        speaker_langs = {
            "vivian": "Chinese", "serena": "Chinese", "uncle_fu": "Chinese",
            "dylan": "Chinese", "eric": "Chinese", "ryan": "English",
            "aiden": "English", "ono_anna": "Japanese", "sohee": "Korean",
        }
        return [
            {"name": n, "native_language": speaker_langs.get(n.lower(), "Unknown")}
            for n in names
        ]

    @staticmethod
    def get_gpu_info() -> Dict[str, Any]:
        """Get GPU name and VRAM stats."""
        if not torch.cuda.is_available():
            return {"gpu": "N/A", "vram_used_gb": 0.0, "vram_total_gb": 0.0}
        return {
            "gpu": torch.cuda.get_device_name(0),
            "vram_used_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
            "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        }
