"""Pydantic request/response schemas for all API endpoints."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# ── Requests ──────────────────────────────────────────────────────────────────

class CustomVoiceRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    speaker: str = Field(..., description="Built-in speaker name (e.g. Ryan, Aiden)")
    language: str = Field("Auto", description="Target language")
    instruct: str = Field("", description="Style/emotion instruction")
    response_format: Literal["wav", "base64"] = Field("wav", description="Response format")


class VoiceCloneRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    language: str = Field("Auto", description="Target language")
    ref_audio_base64: Optional[str] = Field(None, description="Base64-encoded reference audio")
    ref_text: Optional[str] = Field(None, description="Transcript of reference audio")
    voice_id: Optional[str] = Field(None, description="Registered voice ID (if set, ref_audio_base64 not needed)")
    quality: Literal["standard", "high"] = Field("standard", description="Model quality: standard (0.6B) or high (1.7B)")
    response_format: Literal["wav", "base64"] = Field("wav", description="Response format")


class VoiceDesignRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    language: str = Field("Auto", description="Target language")
    instruct: str = Field(..., description="Natural-language voice description")
    response_format: Literal["wav", "base64"] = Field("wav", description="Response format")


class VoiceRegisterRequest(BaseModel):
    voice_id: str = Field(..., description="Unique identifier for this voice", pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    ref_audio_base64: str = Field(..., description="Base64-encoded reference audio")
    ref_text: Optional[str] = Field(None, description="Transcript of reference audio")
    quality: Literal["standard", "high"] = Field("high", description="Model quality for prompt computation")


# ── Responses ─────────────────────────────────────────────────────────────────

class AudioBase64Response(BaseModel):
    audio_base64: str
    sample_rate: int
    duration_seconds: float


class VoiceRegisterResponse(BaseModel):
    voice_id: str
    message: str
    mode: str
    quality: str


class VoiceInfo(BaseModel):
    voice_id: str
    mode: str
    quality: str
    registered_at: str


class VoiceListResponse(BaseModel):
    voices: List[VoiceInfo]


class VoiceDeleteResponse(BaseModel):
    voice_id: str
    message: str


class SpeakerInfo(BaseModel):
    name: str
    native_language: str


class SpeakerListResponse(BaseModel):
    speakers: List[SpeakerInfo]


class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]
    gpu: str
    vram_used_gb: float
    vram_total_gb: float


class ErrorDetail(BaseModel):
    code: str
    message: str
    status: int


class ErrorResponse(BaseModel):
    error: ErrorDetail
