"""FastAPI application — routes, lifespan, error handling."""

import logging
import sys
import time
from contextlib import asynccontextmanager
from typing import Union

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse

from .config import ServerConfig, parse_args
from .models import (
    AudioBase64Response,
    CustomVoiceRequest,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    SpeakerInfo,
    SpeakerListResponse,
    VoiceCloneRequest,
    VoiceDeleteResponse,
    VoiceDesignRequest,
    VoiceInfo,
    VoiceListResponse,
    VoiceRegisterRequest,
    VoiceRegisterResponse,
)
from .tts_engine import TTSEngine
from .utils import numpy_to_base64, numpy_to_wav_bytes

logger = logging.getLogger("tts_server")

# ── Global state (set during lifespan) ────────────────────────────────────────
engine: TTSEngine = None  # type: ignore
config: ServerConfig = None  # type: ignore


def _error(status: int, code: str, message: str):
    """Raise an HTTPException with structured error body."""
    raise HTTPException(
        status_code=status,
        detail=ErrorResponse(
            error=ErrorDetail(code=code, message=message, status=status)
        ).model_dump(),
    )


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, config
    config = app.state.config

    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    logger.info("Starting Qwen3-TTS API Server on %s:%d", config.host, config.port)
    logger.info("Pre-loading models: %s", config.models_to_load)

    engine = TTSEngine(config)
    engine.load_startup_models()
    engine.load_persisted_voices()

    logger.info("Server ready. Voices loaded: %d", len(engine.list_voices()))
    yield
    logger.info("Shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

def create_app(cfg: ServerConfig) -> FastAPI:
    app = FastAPI(
        title="Qwen3-TTS API",
        version="1.0.0",
        description="REST API for Qwen3-TTS speech synthesis with voice cloning, custom voices, and voice design.",
        lifespan=lifespan,
    )
    app.state.config = cfg
    _register_routes(app)
    return app


def _register_routes(app: FastAPI):
    """Register all API routes."""

    # ── 1. Custom Voice ───────────────────────────────────────────────────────

    @app.post("/v1/tts/custom-voice", tags=["TTS"])
    async def tts_custom_voice(req: CustomVoiceRequest):
        try:
            audio, sr = await engine.generate_custom_voice(
                text=req.text,
                speaker=req.speaker,
                language=req.language,
                instruct=req.instruct,
            )
        except ValueError as e:
            _error(400, "invalid_request", str(e))
        except Exception as e:
            logger.exception("Custom voice generation failed")
            _error(500, "generation_error", str(e))

        return _audio_response(audio, sr, req.response_format)

    # ── 2. Voice Clone ────────────────────────────────────────────────────────

    @app.post("/v1/tts/voice-clone", tags=["TTS"])
    async def tts_voice_clone(req: VoiceCloneRequest):
        # Validate: need either voice_id or ref_audio_base64
        if not req.voice_id and not req.ref_audio_base64:
            _error(400, "missing_input", "Provide either 'voice_id' or 'ref_audio_base64'.")

        try:
            audio, sr = await engine.generate_voice_clone(
                text=req.text,
                language=req.language,
                ref_audio_base64=req.ref_audio_base64,
                ref_text=req.ref_text,
                voice_id=req.voice_id,
                quality=req.quality,
            )
        except ValueError as e:
            msg = str(e)
            if "not found" in msg.lower():
                _error(404, "voice_not_found", msg)
            _error(400, "invalid_request", msg)
        except Exception as e:
            logger.exception("Voice clone generation failed")
            _error(500, "generation_error", str(e))

        return _audio_response(audio, sr, req.response_format)

    # ── 3. Voice Design ───────────────────────────────────────────────────────

    @app.post("/v1/tts/voice-design", tags=["TTS"])
    async def tts_voice_design(req: VoiceDesignRequest):
        try:
            audio, sr = await engine.generate_voice_design(
                text=req.text,
                instruct=req.instruct,
                language=req.language,
            )
        except ValueError as e:
            _error(400, "invalid_request", str(e))
        except Exception as e:
            logger.exception("Voice design generation failed")
            _error(500, "generation_error", str(e))

        return _audio_response(audio, sr, req.response_format)

    # ── 4. Register Voice ─────────────────────────────────────────────────────

    @app.post("/v1/voices/register", tags=["Voices"], response_model=VoiceRegisterResponse)
    async def register_voice(req: VoiceRegisterRequest):
        if engine.get_voice(req.voice_id):
            _error(409, "voice_exists", f"Voice '{req.voice_id}' already exists. Delete it first or use a different ID.")

        try:
            voice = await engine.register_voice(
                voice_id=req.voice_id,
                ref_audio_base64=req.ref_audio_base64,
                ref_text=req.ref_text,
                quality=req.quality,
            )
        except Exception as e:
            logger.exception("Voice registration failed")
            _error(500, "registration_error", str(e))

        return VoiceRegisterResponse(
            voice_id=voice.voice_id,
            message="Voice registered successfully.",
            mode=voice.mode,
            quality=voice.quality,
        )

    # ── 5. List Voices ────────────────────────────────────────────────────────

    @app.get("/v1/voices", tags=["Voices"], response_model=VoiceListResponse)
    async def list_voices():
        voices = engine.list_voices()
        return VoiceListResponse(
            voices=[
                VoiceInfo(
                    voice_id=v.voice_id,
                    mode=v.mode,
                    quality=v.quality,
                    registered_at=v.registered_at,
                )
                for v in voices
            ]
        )

    # ── 6. Delete Voice ───────────────────────────────────────────────────────

    @app.delete("/v1/voices/{voice_id}", tags=["Voices"], response_model=VoiceDeleteResponse)
    async def delete_voice(voice_id: str):
        if not engine.delete_voice(voice_id):
            _error(404, "voice_not_found", f"Voice '{voice_id}' not found.")
        return VoiceDeleteResponse(voice_id=voice_id, message="Voice deleted.")

    # ── 7. List Speakers ──────────────────────────────────────────────────────

    @app.get("/v1/speakers", tags=["Info"], response_model=SpeakerListResponse)
    async def list_speakers():
        try:
            speakers = engine.get_speakers()
        except Exception as e:
            logger.exception("Failed to get speakers")
            _error(500, "model_error", str(e))

        return SpeakerListResponse(
            speakers=[SpeakerInfo(**s) for s in speakers]
        )

    # ── 8. Health Check ───────────────────────────────────────────────────────

    @app.get("/v1/health", tags=["Info"], response_model=HealthResponse)
    async def health():
        gpu_info = TTSEngine.get_gpu_info()
        return HealthResponse(
            status="ok",
            models_loaded=engine.get_loaded_model_keys(),
            **gpu_info,
        )


# ── Response helpers ──────────────────────────────────────────────────────────

def _audio_response(audio, sr: int, fmt: str) -> Union[Response, JSONResponse]:
    if fmt == "base64":
        duration = len(audio) / sr
        return JSONResponse(
            content=AudioBase64Response(
                audio_base64=numpy_to_base64(audio, sr),
                sample_rate=sr,
                duration_seconds=round(duration, 3),
            ).model_dump()
        )
    else:
        wav_bytes = numpy_to_wav_bytes(audio, sr)
        return Response(content=wav_bytes, media_type="audio/wav")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    import uvicorn
    cfg = parse_args()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level=cfg.log_level)


if __name__ == "__main__":
    main()
