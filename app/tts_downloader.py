"""MOSS-TTS-Nano ONNX model validation and ModelScope / Hugging Face download helpers."""

from __future__ import annotations

import logging
from pathlib import Path

from .tts_models import DEFAULT_TTS_MODEL_NAME, TtsModelSpec, resolve_tts_model_spec

LOGGER = logging.getLogger("wyoming-moss-tts")

TTS_CORE_REQUIRED_FILES: tuple[str, ...] = (
    "browser_poc_manifest.json",
    "tts_browser_onnx_meta.json",
    "tokenizer.model",
    "moss_tts_prefill.onnx",
    "moss_tts_decode_step.onnx",
    "moss_tts_local_fixed_sampled_frame.onnx",
    "moss_tts_global_shared.data",
    "moss_tts_local_shared.data",
)

CODEC_DECODE_REQUIRED_FILES: tuple[str, ...] = (
    "codec_browser_onnx_meta.json",
    "moss_audio_tokenizer_decode_step.onnx",
    "moss_audio_tokenizer_decode_shared.data",
)

CODEC_ENCODE_REQUIRED_FILES: tuple[str, ...] = (
    "moss_audio_tokenizer_encode.onnx",
    "moss_audio_tokenizer_encode.data",
)


def _is_non_empty_file(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


def _infer_tts_spec(
    model_spec: TtsModelSpec | None = None,
    model_name: str = "",
) -> TtsModelSpec:
    if model_spec is not None:
        return model_spec
    if model_name:
        resolved = resolve_tts_model_spec(model_name)
        if resolved is not None:
            return resolved
    spec = resolve_tts_model_spec(DEFAULT_TTS_MODEL_NAME)
    assert spec is not None
    return spec


def resolve_tts_asset_dirs(
    model_dir: Path,
    model_spec: TtsModelSpec | None = None,
) -> tuple[Path, Path]:
    """Resolve (tts_dir, codec_dir) inside a root model directory.

    Supports both:
    - Root layout: ``<model_dir>/MOSS-TTS-Nano-100M-ONNX`` + ``<model_dir>/MOSS-Audio-Tokenizer-Nano-ONNX``
    - Direct TTS dir layout where ``<model_dir>/browser_poc_manifest.json`` exists and codec sits as sibling.
    """
    spec = _infer_tts_spec(model_spec=model_spec)
    root = model_dir.expanduser().resolve()
    if _is_non_empty_file(root / "browser_poc_manifest.json"):
        tts_dir = root
        codec_dir = root.parent / spec.codec_subdir
        return tts_dir, codec_dir
    return root / spec.tts_subdir, root / spec.codec_subdir


def check_tts_model_exists(
    model_dir: Path,
    model_spec: TtsModelSpec | None = None,
    require_encoder: bool = False,
) -> bool:
    """Verify all required MOSS-TTS-Nano ONNX weights and metadata exist."""
    tts_dir, codec_dir = resolve_tts_asset_dirs(model_dir, model_spec=model_spec)
    for rel in TTS_CORE_REQUIRED_FILES:
        if not _is_non_empty_file(tts_dir / rel):
            LOGGER.debug("Missing TTS ONNX asset: %s", tts_dir / rel)
            return False

    codec_required = list(CODEC_DECODE_REQUIRED_FILES)
    if require_encoder:
        codec_required.extend(CODEC_ENCODE_REQUIRED_FILES)
    for rel in codec_required:
        if not _is_non_empty_file(codec_dir / rel):
            LOGGER.debug("Missing Codec ONNX asset: %s", codec_dir / rel)
            return False

    return True


def check_tts_encoder_exists(
    model_dir: Path,
    model_spec: TtsModelSpec | None = None,
) -> bool:
    """Verify MOSS-Audio-Tokenizer-Nano encoder ONNX files exist for voice cloning."""
    _, codec_dir = resolve_tts_asset_dirs(model_dir, model_spec=model_spec)
    return all(_is_non_empty_file(codec_dir / rel) for rel in CODEC_ENCODE_REQUIRED_FILES)


def get_tts_model_hint_url(
    model_spec: TtsModelSpec | None = None,
    source: str = "auto",
) -> str:
    spec = _infer_tts_spec(model_spec=model_spec)
    if source == "huggingface":
        return (
            f"https://huggingface.co/{spec.hf_tts_repo}\n"
            f"https://huggingface.co/{spec.hf_codec_repo}"
        )
    return (
        f"ModelScope: https://modelscope.cn/models/{spec.modelscope_tts_repo} "
        f"& https://modelscope.cn/models/{spec.modelscope_codec_repo}\n"
        f"Hugging Face: https://huggingface.co/{spec.hf_tts_repo} "
        f"& https://huggingface.co/{spec.hf_codec_repo}"
    )


def _download_repo_modelscope(repo_id: str, local_dir: Path) -> None:
    from modelscope.hub.snapshot_download import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading from ModelScope: repo=%s target=%s", repo_id, local_dir)
    snapshot_download(model_id=repo_id, local_dir=str(local_dir))


def _download_repo_huggingface(repo_id: str, local_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading from Hugging Face: repo=%s target=%s", repo_id, local_dir)
    snapshot_download(repo_id=repo_id, local_dir=str(local_dir))


def _download_repo_with_fallback(
    *,
    source: str,
    modelscope_repo: str,
    hf_repo: str,
    local_dir: Path,
) -> None:
    normalized_source = str(source or "auto").strip().lower()
    if normalized_source == "modelscope":
        _download_repo_modelscope(modelscope_repo, local_dir)
        return
    if normalized_source == "huggingface":
        _download_repo_huggingface(hf_repo, local_dir)
        return

    # Auto mode: prefer ModelScope (fast in CN), fall back to Hugging Face.
    try:
        _download_repo_modelscope(modelscope_repo, local_dir)
    except Exception as ms_exc:
        LOGGER.warning(
            "ModelScope download failed for %s (%s); falling back to Hugging Face (%s)",
            modelscope_repo,
            ms_exc,
            hf_repo,
        )
        _download_repo_huggingface(hf_repo, local_dir)


def download_tts_model(
    model_dir: Path,
    model_spec: TtsModelSpec | None = None,
    source: str = "auto",
    require_encoder: bool = True,
) -> Path:
    """Download missing MOSS-TTS-Nano ONNX TTS and Codec assets into model_dir."""
    spec = _infer_tts_spec(model_spec=model_spec)
    root = model_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    tts_dir, codec_dir = resolve_tts_asset_dirs(root, model_spec=spec)

    tts_ok = all(_is_non_empty_file(tts_dir / rel) for rel in TTS_CORE_REQUIRED_FILES)
    if not tts_ok:
        _download_repo_with_fallback(
            source=source,
            modelscope_repo=spec.modelscope_tts_repo,
            hf_repo=spec.hf_tts_repo,
            local_dir=tts_dir,
        )
    else:
        LOGGER.info("TTS ONNX directory already verified, skipping download: %s", tts_dir)

    codec_required = list(CODEC_DECODE_REQUIRED_FILES)
    if require_encoder:
        codec_required.extend(CODEC_ENCODE_REQUIRED_FILES)
    codec_ok = all(_is_non_empty_file(codec_dir / rel) for rel in codec_required)
    if not codec_ok:
        _download_repo_with_fallback(
            source=source,
            modelscope_repo=spec.modelscope_codec_repo,
            hf_repo=spec.hf_codec_repo,
            local_dir=codec_dir,
        )
    else:
        LOGGER.info("Codec ONNX directory already verified, skipping download: %s", codec_dir)

    if not check_tts_model_exists(root, model_spec=spec, require_encoder=require_encoder):
        raise RuntimeError(f"TTS ONNX model verification failed after download under {root}")

    return root
