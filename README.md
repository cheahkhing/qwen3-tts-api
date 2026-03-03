# Qwen3-TTS API Server

A REST API server for [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) speech synthesis with voice cloning, custom voices, and voice design.

## Features

- **Voice Cloning** — clone any voice from a short audio reference
- **Custom Voice** — use built-in premium speakers with style/emotion control
- **Voice Design** — generate novel voices from natural-language descriptions
- **Voice Registry** — register, persist, and reuse cloned voices across sessions
- **Multiple Models** — load standard (0.6B) or high-quality (1.7B) models on demand

---

## Prerequisites

- **OS:** Windows 10/11 (also works on Linux)
- **GPU:** NVIDIA GPU with ≥12 GB VRAM (tested on RTX 4070 Ti SUPER 16GB)
- **CUDA:** CUDA Toolkit 12.x installed
- **Python:** 3.10–3.12
- **Conda:** Miniconda or Anaconda (recommended for environment isolation)

---

## Quick Setup

### 1. Create conda environment

```bash
conda create -n qwen3-tts python=3.12 -y
conda activate qwen3-tts
```

### 2. Install PyTorch with CUDA

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Verify:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: True NVIDIA GeForce RTX ...
```

### 3. Install Qwen3-TTS

```bash
# Clone the repo (if not already done)
git clone https://github.com/QwenLM/Qwen3-TTS.git

# Install from source
pip install -e ./Qwen3-TTS
```

### 4. Install SoX (audio processing, required by the tokenizer)

```bash
conda install -c conda-forge sox -y
```

### 5. Install server dependencies

```bash
pip install -r requirements.txt
```

> **Note:** If you already installed Qwen3-TTS from source (step 3), the `qwen-tts` entry in `requirements.txt` will be satisfied.

---

## Starting the Server

```bash
python start.py
```

Default: binds to `0.0.0.0:8100`, loads the 0.6B Base model for voice cloning.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | `0.0.0.0` | Bind address |
| `--port` | `8100` | Bind port |
| `--models` | `base` | Comma-separated model keys to pre-load |
| `--voices-dir` | `voices/` | Voice registry directory |
| `--log-level` | `info` | Logging level |
| `--dtype` | `bfloat16` | Model precision |

### Model Keys

| Key | Model | VRAM | Purpose |
|-----|-------|------|---------|
| `base` | 0.6B Base | ~2.5 GB | Voice cloning (standard quality) |
| `base_hq` | 1.7B Base | ~5 GB | Voice cloning (high quality) |
| `custom_voice` | 0.6B CustomVoice | ~2.5 GB | Built-in premium speakers |
| `voice_design` | 1.7B VoiceDesign | ~5 GB | Design voice from description |

### Examples

```bash
# Pre-load both clone models (recommended)
python start.py --models base,base_hq

# Load all models (~14.5 GB VRAM)
python start.py --models all

# Custom port
python start.py --port 9000
```

### Environment Variables

All CLI flags have environment variable equivalents:

| Variable | Flag |
|----------|------|
| `TTS_HOST` | `--host` |
| `TTS_PORT` | `--port` |
| `TTS_MODELS` | `--models` |
| `TTS_VOICES_DIR` | `--voices-dir` |
| `TTS_LOG_LEVEL` | `--log-level` |
| `TTS_DTYPE` | `--dtype` |

---

## API Endpoints

### TTS Generation

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/v1/tts/custom-voice` | Synthesize with a built-in speaker |
| `POST` | `/v1/tts/voice-clone` | Synthesize with a cloned or registered voice |
| `POST` | `/v1/tts/voice-design` | Synthesize with a voice created from description |

### Voice Management

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/v1/voices/register` | Register a new voice from reference audio |
| `GET` | `/v1/voices` | List all registered voices |
| `DELETE` | `/v1/voices/{voice_id}` | Delete a registered voice |

### Info

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/v1/health` | Health check with GPU/VRAM info |
| `GET` | `/v1/speakers` | List built-in speakers |

All TTS endpoints accept `response_format`: `"wav"` (default, returns audio bytes) or `"base64"` (returns JSON with base64-encoded audio).

---

## Verifying the Installation

```bash
# Start server
python start.py

# In another terminal:
python -c "import requests; print(requests.get('http://localhost:8100/v1/health').json())"
```

Expected output:
```json
{
  "status": "ok",
  "models_loaded": ["base"],
  "gpu": "NVIDIA GeForce RTX 4070 Ti SUPER",
  "vram_used_gb": 2.02,
  "vram_total_gb": 15.99
}
```

---

## Troubleshooting

### FlashAttention not available
This is fine — the server uses **SDPA** (Scaled Dot-Product Attention), which is built into PyTorch and provides ~95% of FlashAttention's performance without any compilation.

### SoX not found warnings
Install SoX via conda: `conda install -c conda-forge sox -y`

### CUDA out of memory
Use `--models base` to load only the 0.6B model (~4 GB total VRAM). Models not pre-loaded will be lazy-loaded on first request — if VRAM is too tight, the server will return a 500 error for those endpoints.

### Model download slow
Models are downloaded from HuggingFace on first use and cached in `~/.cache/huggingface/`. Subsequent starts are fast (~8s per model).
