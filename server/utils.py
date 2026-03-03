"""Audio encoding / decoding helpers."""

import base64
import io
import struct
from typing import Tuple

import numpy as np


def numpy_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Convert a float32/float64 numpy waveform to 16-bit PCM WAV bytes."""
    # Clamp and convert to int16
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767).astype(np.int16)
    buf = io.BytesIO()
    _write_wav(buf, pcm, sample_rate)
    return buf.getvalue()


def numpy_to_base64(audio: np.ndarray, sample_rate: int) -> str:
    """Convert numpy waveform to base64-encoded WAV string."""
    return base64.b64encode(numpy_to_wav_bytes(audio, sample_rate)).decode("ascii")


def base64_to_temp_wav(b64_audio: str) -> Tuple[bytes, str]:
    """Decode a base64 audio string to raw bytes. Returns (raw_bytes, data_uri)."""
    raw = base64.b64decode(b64_audio)
    return raw, f"data:audio/wav;base64,{b64_audio}"


def base64_to_audio_source(b64_audio: str) -> str:
    """
    Convert base64 audio to a data-URI string that Qwen3-TTS accepts as AudioLike (str).
    The model's _normalize_audio_inputs handles base64 strings directly.
    """
    return b64_audio


def _write_wav(buf: io.BytesIO, pcm: np.ndarray, sample_rate: int):
    """Write a minimal WAV header + PCM data."""
    num_samples = pcm.shape[0]
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = num_samples * block_align

    # RIFF header
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVE")
    # fmt chunk
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))  # chunk size
    buf.write(struct.pack("<H", 1))   # PCM format
    buf.write(struct.pack("<H", num_channels))
    buf.write(struct.pack("<I", sample_rate))
    buf.write(struct.pack("<I", byte_rate))
    buf.write(struct.pack("<H", block_align))
    buf.write(struct.pack("<H", bits_per_sample))
    # data chunk
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(pcm.tobytes())
