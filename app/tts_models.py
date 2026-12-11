"""TTS model catalog, language metadata, and voice specification helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MOSS_TTS_MODELSCOPE_REPO_ID = "openmoss/MOSS-TTS-Nano-100M-ONNX"
MOSS_CODEC_MODELSCOPE_REPO_ID = "openmoss/MOSS-Audio-Tokenizer-Nano-ONNX"
MOSS_TTS_HF_REPO_ID = "OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX"
MOSS_CODEC_HF_REPO_ID = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX"

MOSS_TTS_PROJECT_URL = "https://github.com/OpenMOSS/MOSS-TTS-Nano"
MOSS_TTS_ATTRIBUTION_NAME = "OpenMOSS / MOSS-TTS-Nano"

DEFAULT_TTS_MODEL_NAME = "moss-tts-nano-100m-onnx"
DEFAULT_TTS_VOICE_NAME = "Junhao"

# 20 languages supported by MOSS-TTS-Nano plus common BCP-47 tags used by Home Assistant.
MOSS_TTS_SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "zh",
    "zh-CN",
    "zh-Hans",
    "en",
    "en-US",
    "de",
    "es",
    "fr",
    "ja",
    "it",
    "hu",
    "ko",
    "ru",
    "fa",
    "ar",
    "pl",
    "pt",
    "cs",
    "da",
    "sv",
    "el",
    "tr",
)

ENGLISH_BUILTIN_VOICES: frozenset[str] = frozenset(
    {"Trump", "Ava", "Bella", "Adam", "Nathan"}
)

BUILTIN_VOICE_DESCRIPTIONS: dict[str, str] = {
    "Junhao": "MOSS-TTS-Nano built-in Chinese male voice (Junhao)",
    "Zhiming": "MOSS-TTS-Nano built-in Chinese male voice (Zhiming)",
    "Weiguo": "MOSS-TTS-Nano built-in Chinese male voice (Weiguo)",
    "Xiaoyu": "MOSS-TTS-Nano built-in Chinese female voice (Xiaoyu)",
    "Yuewen": "MOSS-TTS-Nano built-in Chinese female voice (Yuewen)",
    "Lingyu": "MOSS-TTS-Nano built-in Chinese female voice (Lingyu)",
    "Trump": "MOSS-TTS-Nano built-in English voice (Trump)",
    "Ava": "MOSS-TTS-Nano built-in English female voice (Ava)",
    "Bella": "MOSS-TTS-Nano built-in English female voice (Bella)",
    "Adam": "MOSS-TTS-Nano built-in English male voice (Adam)",
    "Nathan": "MOSS-TTS-Nano built-in English male voice (Nathan)",
}

SUPPORTED_OUTPUT_SAMPLE_RATES: tuple[int, ...] = (16000, 22050, 24000, 48000)
SUPPORTED_DOWNLOAD_SOURCES: tuple[str, ...] = ("auto", "modelscope", "huggingface")


@dataclass(frozen=True, slots=True)
class TtsModelSpec:
    canonical_name: str
    family: str
    dir_name: str
    description: str
    languages: tuple[str, ...]
    tts_subdir: str
    codec_subdir: str
    modelscope_tts_repo: str
    modelscope_codec_repo: str
    hf_tts_repo: str
    hf_codec_repo: str
    attribution_name: str = MOSS_TTS_ATTRIBUTION_NAME
    attribution_url: str = MOSS_TTS_PROJECT_URL


@dataclass(frozen=True, slots=True)
class TtsVoiceInfo:
    name: str
    description: str
    languages: tuple[str, ...]
    is_custom: bool = False
    source_path: Path | None = None
    prompt_frames: int = 0


_MOSS_TTS_NANO_ONNX = TtsModelSpec(
    canonical_name=DEFAULT_TTS_MODEL_NAME,
    family="moss-tts-nano",
    dir_name="moss-tts-nano",
    description="MOSS-TTS-Nano 100M multilingual CPU ONNX TTS",
    languages=MOSS_TTS_SUPPORTED_LANGUAGES,
    tts_subdir="MOSS-TTS-Nano-100M-ONNX",
    codec_subdir="MOSS-Audio-Tokenizer-Nano-ONNX",
    modelscope_tts_repo=MOSS_TTS_MODELSCOPE_REPO_ID,
    modelscope_codec_repo=MOSS_CODEC_MODELSCOPE_REPO_ID,
    hf_tts_repo=MOSS_TTS_HF_REPO_ID,
    hf_codec_repo=MOSS_CODEC_HF_REPO_ID,
)

SUPPORTED_TTS_MODELS: tuple[TtsModelSpec, ...] = (_MOSS_TTS_NANO_ONNX,)

_TTS_MODEL_ALIAS_TO_SPEC: dict[str, TtsModelSpec] = {
    "moss-tts-nano-100m-onnx": _MOSS_TTS_NANO_ONNX,
    "moss-tts-nano-onnx": _MOSS_TTS_NANO_ONNX,
    "moss-tts-nano-100m": _MOSS_TTS_NANO_ONNX,
    "moss-tts-nano": _MOSS_TTS_NANO_ONNX,
    "moss-tts": _MOSS_TTS_NANO_ONNX,
}


def _normalize_key(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def resolve_tts_model_spec(model_name: str) -> TtsModelSpec | None:
    """Resolve a TTS model name or alias to its specification."""
    normalized = _normalize_key(model_name)
    if not normalized:
        return _MOSS_TTS_NANO_ONNX
    return _TTS_MODEL_ALIAS_TO_SPEC.get(normalized)


def supported_tts_model_names_help() -> str:
    """Return human-readable list of supported TTS model names and aliases."""
    return "'moss-tts-nano-100m-onnx' (aliases: 'moss-tts-nano', 'moss-tts-nano-onnx')"
