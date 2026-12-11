"""CLI and environment configuration for the Wyoming MOSS-TTS-Nano server."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from .tts_models import (
    DEFAULT_TTS_MODEL_NAME,
    SUPPORTED_DOWNLOAD_SOURCES,
    SUPPORTED_OUTPUT_SAMPLE_RATES,
    TtsModelSpec,
    resolve_tts_model_spec,
    supported_tts_model_names_help,
)
from .tts_runtime import (
    EXECUTION_PROVIDER_CPU,
    EXECUTION_PROVIDER_CUDA,
    SAMPLE_MODE_FIXED,
    SAMPLE_MODE_FULL,
    SAMPLE_MODE_GREEDY,
)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("true", "1", "yes", "on")


def _default_models_root() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "models"


def _default_voices_root() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "tts_voices"


@dataclass(slots=True)
class TtsAppConfig:
    host: str
    port: int
    service_name: str
    enable_zeroconf: bool
    model_name: str
    model_spec: TtsModelSpec
    model_dir: Path
    download_source: str
    auto_download: bool
    voices_dir: Path
    voice_cache_dir: Path
    default_voice: str
    output_sample_rate: int
    output_channels: int
    num_threads: int
    allow_spinning: bool
    sample_mode: str
    execution_provider: str
    max_new_frames: int
    max_text_tokens: int
    max_ref_seconds: float
    normalize_text: bool
    preload_custom_voices: bool
    warmup: bool
    streaming_enabled: bool
    debug: bool


def parse_tts_args(argv: list[str] | None = None) -> TtsAppConfig:
    parser = argparse.ArgumentParser(
        description="Wyoming TTS server for local MOSS-TTS-Nano ONNX models."
    )
    parser.add_argument(
        "--host",
        default=_env_str("HOST", "0.0.0.0"),
        help="Server listen host.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_env_int("PORT", 10200),
        help="Server listen port (default: 10200).",
    )
    parser.add_argument(
        "--service-name",
        default=_env_str("SERVICE_NAME", "wyoming-moss-tts"),
        help="mDNS service instance name for Home Assistant auto discovery.",
    )
    parser.add_argument(
        "--zeroconf",
        action="store_true",
        default=None,
        help="Enable mDNS service broadcast.",
    )
    parser.add_argument(
        "--no-zeroconf",
        action="store_true",
        help="Disable mDNS service broadcast.",
    )
    parser.add_argument(
        "--model-name",
        default=_env_str("TTS_MODEL_NAME", DEFAULT_TTS_MODEL_NAME),
        help=f"TTS model name or alias. Supported: {supported_tts_model_names_help()}.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Root directory holding MOSS-TTS-Nano-100M-ONNX and MOSS-Audio-Tokenizer-Nano-ONNX.",
    )
    parser.add_argument(
        "--download-source",
        default=_env_str("TTS_DOWNLOAD_SOURCE", "auto"),
        choices=SUPPORTED_DOWNLOAD_SOURCES,
        help="Model download source: auto (ModelScope then HF), modelscope, or huggingface.",
    )
    parser.add_argument(
        "--auto-download",
        action="store_true",
        default=None,
        help="Auto download missing ONNX model weights (default: True).",
    )
    parser.add_argument(
        "--no-auto-download",
        action="store_true",
        help="Disable auto download of model files.",
    )
    parser.add_argument(
        "--voices-dir",
        type=Path,
        default=Path(_env_str("TTS_VOICES_DIR", str(_default_voices_root()))),
        help="Directory for user custom reference WAV files (<voice>.wav or <voice>/*.wav).",
    )
    parser.add_argument(
        "--voice-cache-dir",
        type=Path,
        default=None,
        help="Writable cache directory for encoded custom voice prompt codes.",
    )
    parser.add_argument(
        "--default-voice",
        default=_env_str("TTS_DEFAULT_VOICE", ""),
        help="Default voice name. Empty prefers first custom voice if present, else Junhao.",
    )
    parser.add_argument(
        "--output-sample-rate",
        type=int,
        default=_env_int("TTS_OUTPUT_SAMPLE_RATE", 24000),
        help="Output PCM sample rate in Hz (recommended: 24000, 16000, 22050, or 48000).",
    )
    parser.add_argument(
        "--output-channels",
        type=int,
        choices=(1, 2),
        default=_env_int("TTS_OUTPUT_CHANNELS", 1),
        help="Output PCM channels: 1 for mono (default, best for HA/ESPHome), 2 for stereo.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=_env_int("NUM_THREADS", 2),
        help="ONNX Runtime intra-op thread count (recommended: 2-4).",
    )
    parser.add_argument(
        "--allow-spinning",
        action="store_true",
        default=None,
        help="Enable ONNX Runtime intra-op thread spinning (default: False to prevent multi-session contention).",
    )
    parser.add_argument(
        "--no-allow-spinning",
        action="store_true",
        help="Disable ONNX Runtime thread spinning.",
    )
    parser.add_argument(
        "--sample-mode",
        choices=(SAMPLE_MODE_FIXED, SAMPLE_MODE_GREEDY, SAMPLE_MODE_FULL),
        default=_env_str("TTS_SAMPLE_MODE", SAMPLE_MODE_FIXED),
        help="MOSS-TTS-Nano local sampler mode (default: fixed).",
    )
    parser.add_argument(
        "--execution-provider",
        choices=(EXECUTION_PROVIDER_CPU, EXECUTION_PROVIDER_CUDA),
        default=_env_str("TTS_EXECUTION_PROVIDER", EXECUTION_PROVIDER_CPU),
        help="ONNX Runtime execution provider (default: cpu).",
    )
    parser.add_argument(
        "--max-new-frames",
        type=int,
        default=_env_int("TTS_MAX_NEW_FRAMES", 375),
        help="Maximum generated 12.5Hz audio frames per text chunk (375 ~= 30s).",
    )
    parser.add_argument(
        "--max-text-tokens",
        type=int,
        default=_env_int("TTS_MAX_TEXT_TOKENS", 75),
        help="Maximum text tokens per synthesis chunk for long text splitting.",
    )
    parser.add_argument(
        "--max-ref-seconds",
        type=float,
        default=_env_float("TTS_MAX_REF_SECONDS", 12.0),
        help="Maximum duration (seconds) kept from user reference WAVs (default: 12.0).",
    )
    parser.add_argument(
        "--normalize-text",
        action="store_true",
        default=None,
        help="Enable built-in lightweight text normalization for numbers/dates/units (default: True).",
    )
    parser.add_argument(
        "--no-normalize-text",
        action="store_true",
        help="Disable built-in text normalization.",
    )
    parser.add_argument(
        "--preload-custom-voices",
        action="store_true",
        default=None,
        help="Pre-encode uncached custom reference WAVs at startup then unload encoder (default: True).",
    )
    parser.add_argument(
        "--no-preload-custom-voices",
        action="store_true",
        help="Encode custom reference WAVs lazily on first use.",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        default=None,
        help="Warm up ONNX sessions on startup (default: True).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip startup warmup.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        default=None,
        help="Advertise and handle Wyoming streaming text synthesis events (default: True).",
    )
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Disable Wyoming streaming text synthesis events.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging.",
    )

    args = parser.parse_args(argv)

    def _resolve_flag(cli_val: bool | None, neg_val: bool, env_name: str, default: bool) -> bool:
        val = _env_bool(env_name, default) if cli_val is None else bool(cli_val)
        return val and not neg_val

    model_spec = resolve_tts_model_spec(args.model_name)
    if model_spec is None:
        parser.error(
            f"Unknown TTS model name '{args.model_name}'. "
            f"Supported models: {supported_tts_model_names_help()}."
        )

    if args.output_sample_rate not in SUPPORTED_OUTPUT_SAMPLE_RATES:
        parser.error(
            f"Unsupported --output-sample-rate {args.output_sample_rate}. "
            f"Supported values: {', '.join(str(r) for r in SUPPORTED_OUTPUT_SAMPLE_RATES)}."
        )

    if args.num_threads <= 0:
        parser.error("--num-threads must be >= 1.")
    if args.max_new_frames <= 0:
        parser.error("--max-new-frames must be >= 1.")
    if args.max_text_tokens <= 0:
        parser.error("--max-text-tokens must be >= 1.")
    if args.max_ref_seconds < 0.5:
        parser.error("--max-ref-seconds must be >= 0.5.")

    env_model_dir = _env_str("TTS_MODEL_DIR", "").strip()
    if args.model_dir is not None:
        model_dir = args.model_dir.expanduser().resolve()
    elif env_model_dir:
        model_dir = Path(env_model_dir).expanduser().resolve()
    else:
        model_dir = (_default_models_root() / model_spec.dir_name).resolve()

    env_cache_dir = _env_str("TTS_VOICE_CACHE_DIR", "").strip()
    if args.voice_cache_dir is not None:
        voice_cache_dir = args.voice_cache_dir.expanduser().resolve()
    elif env_cache_dir:
        voice_cache_dir = Path(env_cache_dir).expanduser().resolve()
    else:
        voice_cache_dir = (model_dir / ".voice_cache").resolve()

    return TtsAppConfig(
        host=args.host,
        port=args.port,
        service_name=args.service_name,
        enable_zeroconf=_resolve_flag(args.zeroconf, args.no_zeroconf, "ZEROCONF", False),
        model_name=model_spec.canonical_name,
        model_spec=model_spec,
        model_dir=model_dir,
        download_source=args.download_source,
        auto_download=_resolve_flag(args.auto_download, args.no_auto_download, "AUTO_DOWNLOAD", True),
        voices_dir=args.voices_dir.expanduser().resolve(),
        voice_cache_dir=voice_cache_dir,
        default_voice=str(args.default_voice or "").strip(),
        output_sample_rate=args.output_sample_rate,
        output_channels=args.output_channels,
        num_threads=args.num_threads,
        allow_spinning=_resolve_flag(args.allow_spinning, args.no_allow_spinning, "TTS_ALLOW_SPINNING", False),
        sample_mode=args.sample_mode,
        execution_provider=args.execution_provider,
        max_new_frames=args.max_new_frames,
        max_text_tokens=args.max_text_tokens,
        max_ref_seconds=args.max_ref_seconds,
        normalize_text=_resolve_flag(args.normalize_text, args.no_normalize_text, "TTS_NORMALIZE_TEXT", True),
        preload_custom_voices=_resolve_flag(
            args.preload_custom_voices,
            args.no_preload_custom_voices,
            "TTS_PRELOAD_CUSTOM_VOICES",
            True,
        ),
        warmup=_resolve_flag(args.warmup, args.no_warmup, "TTS_WARMUP", True),
        streaming_enabled=_resolve_flag(args.streaming, args.no_streaming, "TTS_STREAMING", True),
        debug=bool(args.debug or _env_bool("DEBUG", False)),
    )
