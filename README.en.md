# Wyoming Sherpa-ONNX ASR Server

Offline ASR server based on the Wyoming protocol supporting `Qwen3-ASR` (`0.6B` / `1.7B`) and `SenseVoice-Small` (Mandarin/Cantonese/English/Japanese/Korean), with fixed-window speaker gating and GTCRN denoise.

## Highlights

- Multiple offline ASR models:
  - `Qwen3-ASR` (`0.6B` / `1.7B` int8, supports global hotwords)
  - `SenseVoice-Small` (`2024-07-17` int8, `zh/yue/en/ja/ko`, ultra-fast CPU inference with built-in ITN & punctuation)
- Speaker gate disabled by default (multi-speaker directory enrollment, enable when needed)
- GTCRN denoise enabled by default
- Auto-download for missing models (Qwen3-ASR from ModelScope, SenseVoice / speaker / denoise from sherpa-onnx releases, with custom URL override)
- 30-second max audio per request

## Processing Pipeline

`Audio -> (optional) GTCRN denoise -> fixed-window speaker gate -> ASR (Qwen3-ASR / SenseVoice-Small)`

## Known Limitations and Context

1. We still need a stronger algorithm for gate-passed segment reconstruction
- Current behavior: with fixed-window gating, middle segments can be rejected while head/tail segments pass.
- Gap: accurately reconstructing passed segments into a stable ASR input (without word drops/splits) is still an open problem in this project.
- Status: community contributions are welcome for better temporal smoothing/alignment after speaker gating.

2. HA currently cannot be force-stopped by STT server during capture
- Current behavior: even when many segments are rejected, HA voice assistant may keep listening until session ends.
- You may see many rejected segments in server logs while microphone capture continues.
- This is a HA/Wyoming client capability boundary and needs HA-side protocol/runtime improvements.

## Quick Start (Python)

```bash
git clone https://github.com/duanyudan86/wyoming-sherpa-onnx.git
cd wyoming-sherpa-onnx
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_server.py
```

Common commands:

```bash
python run_server.py --debug
python run_server.py --model-name sense-voice-small
python run_server.py --model-name sherpa-onnx-qwen3-asr-1.7B-int8
python run_server.py --hotwords "kids-room,light"
```

## Quick Start (Docker)

```bash
git clone https://github.com/duanyudan86/wyoming-sherpa-onnx.git
cd wyoming-sherpa-onnx
docker compose up -d --build
docker compose logs -f
```

`docker-compose.yml` defines two isolated containers that can be run together or individually:
- **ASR service** (`wyoming-sherpa-onnx`, port `10300`): `docker compose up -d --build wyoming-sherpa-onnx`
- **TTS service** (`wyoming-moss-tts`, port `10200`): `docker compose up -d --build wyoming-moss-tts`

Default mounts:
- `${HOME}/data/models -> /app/data/models`
- `${HOME}/data/speaker_refs -> /data/speaker_refs`
- `${HOME}/data/tts_voices -> /data/tts_voices` (custom TTS voice-cloning reference WAVs)

## Model and Directory Rules

### 1) ASR Models

- Default: `sherpa-onnx-qwen3-asr-0.6B-int8` (alias: `qwen3-asr-0.6b`)
- Optional: `sherpa-onnx-qwen3-asr-1.7B-int8` (alias: `qwen3-asr-1.7b`)
- Optional: `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17` (aliases: `sense-voice-small`, `sense-voice`)
- Select with `MODEL_NAME` (or `--model-name`), with optional `MODEL_DIR` / `MODEL_URL` overrides
- Auto-mapped directories:
  - `data/models/sherpa-onnx-qwen3-asr-0.6B-int8`
  - `data/models/sherpa-onnx-qwen3-asr-1.7B-int8`
  - `data/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17`

Model selection notes:
- `0.6B` is recommended for daily HA short commands with contextual understanding and hotwords.
- `1.7B` gives a higher accuracy ceiling at higher CPU/memory cost.
- `sense-voice-small` (~228 MB ONNX / ~155 MB archive) delivers ultra-fast non-autoregressive CPU inference (typically RTF `< 0.1`) with built-in ITN/punctuation and Mandarin/Cantonese/English/Japanese/Korean support—ideal for Raspberry Pi, NAS, and low-power hosts (note: `--hotwords` is not natively supported).

### 2) Speaker Models

Select with `SPEAKER_MODEL_NAME` (or `--speaker-model-name`):
- `wespeaker-zh-cnceleb-resnet34` (Chinese, default)
- `wespeaker-en-voxceleb-resnet34` (English)
- `3dspeaker-campplus-zh-en` (Chinese/English multilingual)

Notes:
- `SPEAKER_MODEL_FILE` is an optional override.
- Default speaker model directory is fixed: `data/models/speaker`

### 3) Denoise Models

Select with `DENOISE_MODEL_NAME` (or `--denoise-model-name`):
- `gtcrn-simple` (default)

Notes:
- `DENOISE_MODEL_FILE` is an optional override.
- Default denoise model directory is fixed: `data/models/denoise`

## Multi-Speaker Enrollment

Required layout:

```text
data/speaker_refs/<speaker_id>/*.wav
```

Example:

```text
data/speaker_refs/alice/a1.wav
data/speaker_refs/alice/a2.wav
data/speaker_refs/bob/b1.wav
```

Important:
- Root-level `*.wav` directly under `data/speaker_refs` are ignored.
- Startup logs will warn when such files are detected.

## Default Configuration

- `SPEAKER_GATE=false`
- `SPEAKER_THRESHOLD=0.40`
- `DENOISE=true`
- `HOTWORDS=""`
- `ZEROCONF=false`

## CLI and Environment Quick Reference

| Feature | CLI | Env | Default |
|---|---|---|---|
| Host | `--host` | `HOST` | `0.0.0.0` |
| Port | `--port` | `PORT` | `10300` |
| ASR model | `--model-name` | `MODEL_NAME` | `sherpa-onnx-qwen3-asr-0.6B-int8` |
| ASR model dir override | `--model-dir` | `MODEL_DIR` | auto-mapped by model |
| ASR model URL override | `--model-url` | `MODEL_URL` | model default URL |
| Auto download | `--auto-download/--no-auto-download` | `AUTO_DOWNLOAD` | `true` |
| Debug logs | `--debug` | `DEBUG` | `false` |
| Hotwords (Qwen3-ASR) | `--hotwords` | `HOTWORDS` | empty |
| SenseVoice language hint | `--sense-voice-language` | `SENSE_VOICE_LANGUAGE` | empty in CLI (auto), `zh` in Compose |
| SenseVoice ITN & punctuation | `--sense-voice-itn/--no-sense-voice-itn` | `SENSE_VOICE_USE_ITN` | `true` |
| Speaker gate | `--speaker-gate/--no-speaker-gate` | `SPEAKER_GATE` | `false` |
| Speaker threshold | `--speaker-threshold` | `SPEAKER_THRESHOLD` | `0.40` |
| Speaker model name | `--speaker-model-name` | `SPEAKER_MODEL_NAME` | `wespeaker-zh-cnceleb-resnet34` |
| Speaker model file override | `--speaker-model-file` | `SPEAKER_MODEL_FILE` | empty |
| Speaker model dir override | `--speaker-model-dir` | `SPEAKER_MODEL_DIR` | `data/models/speaker` |
| Speaker refs root | `--speaker-reference-dir` | `SPEAKER_REFERENCE_DIR` | `data/speaker_refs` |
| Speaker refs file list override | `--speaker-reference-wavs` | `SPEAKER_REFERENCE_WAVS` | empty (auto scan) |
| Denoise | `--denoise/--no-denoise` | `DENOISE` | `true` |
| Denoise model name | `--denoise-model-name` | `DENOISE_MODEL_NAME` | `gtcrn-simple` |
| Denoise model file override | `--denoise-model-file` | `DENOISE_MODEL_FILE` | empty |
| Denoise model dir override | N/A | `DENOISE_MODEL_DIR` | `data/models/denoise` |

## Upstream References

- sherpa-onnx: https://github.com/k2-fsa/sherpa-onnx
- Wyoming Protocol: https://github.com/OHF-Voice/wyoming
- MOSS-TTS-Nano: https://github.com/OpenMOSS/MOSS-TTS-Nano
- Qwen3-ASR: https://github.com/QwenLM/Qwen3-ASR
- SenseVoice: https://github.com/FunAudioLLM/SenseVoice
- ModelScope Qwen3-ASR ONNX: https://www.modelscope.cn/models/zengshuishui/Qwen3-ASR-onnx/files
- WeSpeaker: https://github.com/wenet-e2e/wespeaker
- 3D-Speaker: https://github.com/modelscope/3D-Speaker

## Standalone Wyoming TTS Service (MOSS-TTS-Nano Pure ONNX CPU)

This repository also provides a standalone Dockerized Wyoming TTS server powered by [OpenMOSS/MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) (Apache-2.0, torch-free CPU inference via `onnxruntime`):

- **Streaming & low latency**: Supports both `synthesize` and Home Assistant streaming `synthesize-start/chunk/stop`, with ONNX Runtime multi-session spinning disabled by default (`TTS_ALLOW_SPINNING=false`) and lean 4-session loading to keep memory footprint low.
- **Mono & sample-rate adaptation**: Outputs **24 kHz mono 16-bit PCM** by default (ideal for Home Assistant and ESPHome voice satellites), configurable via `TTS_OUTPUT_SAMPLE_RATE` (`16000`/`22050`/`24000`/`48000`) and `TTS_OUTPUT_CHANNELS` (`1` or `2`).
- **Built-in voices + user custom reference audio cloning**:
  - Includes 18 built-in multilingual voices out of the box.
  - Drop any 3–12s reference WAV into `${HOME}/data/tts_voices/` as `<voice_name>.wav` or `<voice_name>/*.wav` (mono/stereo and common sample rates are automatically resampled). Encoded prompt codes are cached under `${HOME}/data/models/moss-tts-nano/.voice_cache/` and the encoder session is unloaded immediately after encoding.
- **Auto-download**: Downloads ONNX weights automatically from ModelScope with automatic Hugging Face fallback (`TTS_DOWNLOAD_SOURCE=auto|modelscope|huggingface`).

Python quick start:

```bash
pip install -r requirements-tts.txt
python run_tts_server.py --port 10200 --output-channels 1 --output-sample-rate 24000
```

In Home Assistant, add a **Wyoming Protocol** integration pointing to `<host>:10200`.

## Optional English Fourier model

`python run_server.py --model-name oruk-fourier-2b --no-denoise --no-speaker-gate` downloads the pinned 2.41 GB INT8 export from [Oruk](https://huggingface.co/oruk/oruk-fourier-2b). The service advertises English under the selected model name. To run offline after the initial setup, add `--no-auto-download`. To use an existing model, point `--model-dir` at the extracted directory containing all three ONNX graphs, both external weight files and the tokenizer.

In Home Assistant, add the **Wyoming Protocol** integration using the host running this service and port **10300**, then select its English speech-to-text model in a voice assistant. The weights are CC BY-NC 4.0 with attribution. Oruk requires separate permission for hosted/API serving or commercial deployment.
