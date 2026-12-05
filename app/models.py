"""ASR model catalog and specification helpers."""

from __future__ import annotations

from dataclasses import dataclass

from . import fourier

QWEN3_MODELSCOPE_REPO_ID = "zengshuishui/Qwen3-ASR-onnx"
QWEN3_MODELSCOPE_REPO_PAGE = (
    "https://www.modelscope.cn/models/zengshuishui/Qwen3-ASR-onnx/files"
)

SENSE_VOICE_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
)

DEFAULT_MODEL_NAME = "sherpa-onnx-qwen3-asr-0.6B-int8"


@dataclass(frozen=True, slots=True)
class AsrModelSpec:
    canonical_name: str
    family: str
    dir_name: str
    description: str
    languages: tuple[str, ...]
    supports_hotwords: bool
    download_type: str
    default_url: str
    modelscope_profile: str = ""
    preserve_repetitions: bool = False
    attribution_name: str = "k2-fsa/sherpa-onnx"
    attribution_url: str = "https://github.com/k2-fsa/sherpa-onnx"


_QWEN3_0_6B = AsrModelSpec(
    canonical_name="sherpa-onnx-qwen3-asr-0.6B-int8",
    family="qwen3-asr",
    dir_name="sherpa-onnx-qwen3-asr-0.6B-int8",
    description="Qwen3-ASR 0.6B (int8) via sherpa-onnx",
    languages=("zh", "en"),
    supports_hotwords=True,
    download_type="modelscope-qwen3",
    default_url=QWEN3_MODELSCOPE_REPO_PAGE,
    modelscope_profile="model_0.6B",
)

_QWEN3_1_7B = AsrModelSpec(
    canonical_name="sherpa-onnx-qwen3-asr-1.7B-int8",
    family="qwen3-asr",
    dir_name="sherpa-onnx-qwen3-asr-1.7B-int8",
    description="Qwen3-ASR 1.7B (int8) via sherpa-onnx",
    languages=("zh", "en"),
    supports_hotwords=True,
    download_type="modelscope-qwen3",
    default_url=QWEN3_MODELSCOPE_REPO_PAGE,
    modelscope_profile="model_1.7B",
)

_SENSE_VOICE_SMALL = AsrModelSpec(
    canonical_name="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
    family="sense-voice",
    dir_name="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
    description="SenseVoice-Small (int8) via sherpa-onnx",
    languages=("zh", "en", "ja", "ko", "yue"),
    supports_hotwords=False,
    download_type="tar-bz2",
    default_url=SENSE_VOICE_ARCHIVE_URL,
)

_ORUK_FOURIER_2B = AsrModelSpec(
    canonical_name=fourier.MODEL,
    family="qwen3-asr",
    dir_name=fourier.MODEL,
    description="Qwen3-ASR via sherpa-onnx",
    languages=("en",),
    supports_hotwords=True,
    download_type="hf-fourier",
    default_url=f"https://huggingface.co/{fourier.REPO}",
    preserve_repetitions=True,
    attribution_name="Oruk",
    attribution_url=f"https://huggingface.co/{fourier.REPO}",
)

SUPPORTED_ASR_MODELS: tuple[AsrModelSpec, ...] = (
    _QWEN3_0_6B,
    _QWEN3_1_7B,
    _SENSE_VOICE_SMALL,
    _ORUK_FOURIER_2B,
)

_MODEL_ALIAS_TO_SPEC: dict[str, AsrModelSpec] = {
    # Qwen3-ASR 0.6B
    "sherpa-onnx-qwen3-asr-0.6b-int8": _QWEN3_0_6B,
    "qwen3-asr-0.6b-int8": _QWEN3_0_6B,
    "qwen3-asr-0.6b": _QWEN3_0_6B,
    "qwen3-0.6b": _QWEN3_0_6B,
    # Qwen3-ASR 1.7B
    "sherpa-onnx-qwen3-asr-1.7b-int8": _QWEN3_1_7B,
    "qwen3-asr-1.7b-int8": _QWEN3_1_7B,
    "qwen3-asr-1.7b": _QWEN3_1_7B,
    "qwen3-1.7b": _QWEN3_1_7B,
    # SenseVoice-Small (official 2024-07-17 int8)
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17": _SENSE_VOICE_SMALL,
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8": _SENSE_VOICE_SMALL,
    "sense-voice-small": _SENSE_VOICE_SMALL,
    "sensevoice-small": _SENSE_VOICE_SMALL,
    "sense-voice": _SENSE_VOICE_SMALL,
    "sensevoice": _SENSE_VOICE_SMALL,
    # Oruk Fourier 2B (optional English Qwen3-ASR export)
    fourier.MODEL: _ORUK_FOURIER_2B,
}

SUPPORTED_SENSE_VOICE_LANGUAGES: tuple[str, ...] = (
    "",
    "auto",
    "zh",
    "en",
    "yue",
    "ja",
    "ko",
    "nospeech",
)


def _normalize_key(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def resolve_asr_model_spec(model_name: str) -> AsrModelSpec | None:
    """Resolve an ASR model name or alias to its specification."""
    normalized = _normalize_key(model_name)
    if not normalized:
        return _QWEN3_0_6B
    return _MODEL_ALIAS_TO_SPEC.get(normalized)


def supported_model_names_help() -> str:
    """Return human-readable list of canonical model names and short aliases."""
    return (
        "'sherpa-onnx-qwen3-asr-0.6B-int8' (alias: 'qwen3-asr-0.6b'), "
        "'sherpa-onnx-qwen3-asr-1.7B-int8' (alias: 'qwen3-asr-1.7b'), "
        "'sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17' "
        "(alias: 'sense-voice-small' / 'sense-voice'), "
        f"'{fourier.MODEL}'"
    )
