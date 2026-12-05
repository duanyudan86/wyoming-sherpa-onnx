"""ASR, speaker, and denoise model validation and download helpers."""

from __future__ import annotations

import logging
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from .models import (
    AsrModelSpec,
    DEFAULT_MODEL_NAME,
    QWEN3_MODELSCOPE_REPO_ID,
    QWEN3_MODELSCOPE_REPO_PAGE,
    resolve_asr_model_spec,
)

LOGGER = logging.getLogger("wyoming-sherpa-onnx")

MODEL_REPO_ID = QWEN3_MODELSCOPE_REPO_ID
MODEL_REPO_PAGE = QWEN3_MODELSCOPE_REPO_PAGE

QWEN3_CORE_REQUIRED_FILES = (
    "conv_frontend.onnx",
    "encoder.int8.onnx",
    "decoder.int8.onnx",
)
# Backward-compatible export
CORE_REQUIRED_FILES = QWEN3_CORE_REQUIRED_FILES

SENSE_VOICE_MODEL_CANDIDATES = (
    "model.int8.onnx",
    "model.onnx",
)

MODEL_PROFILES: dict[str, str] = {
    "0.6b": "model_0.6B",
    "1.7b": "model_1.7B",
}

_HTTP_HEADERS = {"User-Agent": "wyoming-sherpa-onnx/1.0"}
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_PROGRESS_LOG_STEP_BYTES = 32 * 1024 * 1024  # 32 MiB


def _is_non_empty_file(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


def resolve_sense_voice_model_file(model_dir: Path) -> Path | None:
    """Locate SenseVoice ONNX weight file (preferring int8 over fp32)."""
    for filename in SENSE_VOICE_MODEL_CANDIDATES:
        candidate = model_dir / filename
        if _is_non_empty_file(candidate):
            return candidate
    return None


def _check_qwen3_model_exists(model_dir: Path) -> bool:
    conv_frontend = model_dir / "conv_frontend.onnx"
    encoder = model_dir / "encoder.int8.onnx"
    decoder = model_dir / "decoder.int8.onnx"
    tokenizer_dir = model_dir / "tokenizer"

    if not _is_non_empty_file(conv_frontend):
        LOGGER.debug("Missing conv_frontend.onnx under model dir: %s", model_dir)
        return False

    if not _is_non_empty_file(encoder):
        LOGGER.debug("Missing encoder.int8.onnx under model dir: %s", model_dir)
        return False

    if not _is_non_empty_file(decoder):
        LOGGER.debug("Missing decoder.int8.onnx under model dir: %s", model_dir)
        return False

    if not tokenizer_dir.is_dir():
        LOGGER.debug("Missing tokenizer directory under model dir: %s", model_dir)
        return False

    has_tokenizer_assets = all(
        _is_non_empty_file(tokenizer_dir / name)
        for name in ("vocab.json", "merges.txt", "tokenizer_config.json")
    )
    if not has_tokenizer_assets:
        LOGGER.debug(
            "Tokenizer directory is missing required files (vocab/merges/tokenizer_config) under model dir: %s",
            model_dir,
        )
        return False

    LOGGER.debug("Qwen3-ASR model files verified: %s", model_dir)
    return True


def _check_sense_voice_model_exists(model_dir: Path) -> bool:
    model_file = resolve_sense_voice_model_file(model_dir)
    if model_file is None:
        LOGGER.debug(
            "Missing SenseVoice ONNX file (%s) under model dir: %s",
            "/".join(SENSE_VOICE_MODEL_CANDIDATES),
            model_dir,
        )
        return False

    tokens_file = model_dir / "tokens.txt"
    if not _is_non_empty_file(tokens_file):
        LOGGER.debug("Missing tokens.txt under model dir: %s", model_dir)
        return False

    LOGGER.debug(
        "SenseVoice model files verified: model=%s tokens=%s",
        model_file,
        tokens_file,
    )
    return True


def _infer_spec(model_dir: Path, model_name: str = "", model_spec: AsrModelSpec | None = None) -> AsrModelSpec:
    if model_spec is not None:
        return model_spec
    for hint in (model_name, model_dir.name):
        if hint:
            resolved = resolve_asr_model_spec(hint)
            if resolved is not None:
                return resolved
    return resolve_asr_model_spec(DEFAULT_MODEL_NAME)  # type: ignore[return-value]


def check_model_exists(
    model_dir: Path,
    model_spec: AsrModelSpec | None = None,
    model_name: str = "",
) -> bool:
    """Verify that the target ASR model directory contains all required files."""
    if not model_dir.exists() or not model_dir.is_dir():
        return False

    spec = _infer_spec(model_dir=model_dir, model_name=model_name, model_spec=model_spec)
    if spec.download_type == "hf-fourier":
        from . import fourier

        return fourier.complete(model_dir) or fourier.complete(model_dir / fourier.SUBDIRECTORY)
    if spec.family == "sense-voice":
        return _check_sense_voice_model_exists(model_dir)
    return _check_qwen3_model_exists(model_dir)


def select_model_profile_key(model_dir: Path, model_name: str = "") -> str:
    """Choose 0.6B/1.7B profile key based on selected Qwen3-ASR directory/name."""
    hint = f"{model_dir.name} {model_name}".lower()
    if "1.7" in hint:
        return "1.7b"
    return "0.6b"


def get_model_hint_url(
    model_spec: AsrModelSpec | None = None,
    model_url: str = "",
) -> str:
    cleaned = str(model_url or "").strip()
    if cleaned:
        return cleaned
    if model_spec is not None and model_spec.default_url:
        return model_spec.default_url
    return MODEL_REPO_PAGE


def check_speaker_model_exists(model_file: Path) -> bool:
    if not _is_non_empty_file(model_file):
        return False
    if model_file.suffix.lower() != ".onnx":
        LOGGER.debug("Speaker model is not ONNX: %s", model_file)
        return False
    return True


def check_denoise_model_exists(model_file: Path) -> bool:
    if not _is_non_empty_file(model_file):
        return False
    if model_file.suffix.lower() != ".onnx":
        LOGGER.debug("Denoise model is not ONNX: %s", model_file)
        return False
    return True


def get_speaker_model_hint_url(model_url: str) -> str:
    return model_url


def _stream_download_file(url: str, dst_path: Path, timeout: int = 300) -> int:
    """Download a URL to dst_path in chunks with progress logging."""
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    downloaded = 0
    next_log_at = _PROGRESS_LOG_STEP_BYTES

    with urllib.request.urlopen(req, timeout=timeout) as resp, dst_path.open("wb") as out:
        content_len_header = resp.headers.get("Content-Length")
        total_bytes = int(content_len_header) if content_len_header and content_len_header.isdigit() else 0

        while True:
            chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_log_at:
                if total_bytes > 0:
                    pct = min(100.0, downloaded * 100.0 / total_bytes)
                    LOGGER.info(
                        "Download progress: %s / %s (%.1f%%)",
                        format_size(downloaded),
                        format_size(total_bytes),
                        pct,
                    )
                else:
                    LOGGER.info("Download progress: %s", format_size(downloaded))
                next_log_at += _PROGRESS_LOG_STEP_BYTES

    return downloaded


def _safe_extract_tar(archive_path: Path, dst_dir: Path) -> None:
    """Safely extract a tar archive while blocking path traversal."""
    dst_root = dst_dir.resolve()
    with tarfile.open(archive_path, mode="r:*") as tar:
        members = tar.getmembers()
        for member in members:
            member_path = (dst_root / member.name).resolve()
            if member_path != dst_root and dst_root not in member_path.parents:
                raise RuntimeError(f"Unsafe path in archive: {member.name}")
            if member.issym() or member.islnk():
                link_target = (member_path.parent / member.linkname).resolve()
                if link_target != dst_root and dst_root not in link_target.parents:
                    raise RuntimeError(f"Unsafe link in archive: {member.name} -> {member.linkname}")

        try:
            tar.extractall(path=dst_root, filter="data")
        except TypeError:
            tar.extractall(path=dst_root)


def _locate_sense_voice_extracted_dir(extract_root: Path) -> Path | None:
    """Find the directory inside an extracted archive containing SenseVoice assets."""
    if _check_sense_voice_model_exists(extract_root):
        return extract_root

    for tokens_path in sorted(extract_root.rglob("tokens.txt")):
        parent = tokens_path.parent
        if _check_sense_voice_model_exists(parent):
            return parent
    return None


def download_speaker_model(model_dir: Path, model_file: str, model_url: str) -> Path:
    model_dir = model_dir.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    target_file = model_dir / model_file

    if check_speaker_model_exists(target_file):
        LOGGER.info("Speaker model already exists, skipping download: %s", target_file)
        return target_file

    LOGGER.info(
        "Downloading speaker model: file=%s target=%s",
        model_file,
        target_file,
    )
    try:
        with tempfile.TemporaryDirectory(prefix="speaker-ms-") as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            tmp_file = tmp_dir / model_file
            _stream_download_file(model_url, tmp_file, timeout=120)
            shutil.copy2(tmp_file, target_file)

        if not check_speaker_model_exists(target_file):
            raise RuntimeError("Speaker model verification failed after download")
        LOGGER.info("Speaker model downloaded to: %s", target_file)
        return target_file
    except Exception as exc:
        LOGGER.error("Speaker model download failed: %s", exc)
        raise RuntimeError(f"Failed to download speaker model: {exc}") from exc


def download_denoise_model(model_dir: Path, model_file: str, model_url: str) -> Path:
    model_dir = model_dir.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    target_file = model_dir / model_file

    if check_denoise_model_exists(target_file):
        LOGGER.info("Denoise model already exists, skipping download: %s", target_file)
        return target_file

    LOGGER.info("Downloading denoise model: file=%s target=%s", model_file, target_file)
    try:
        with tempfile.TemporaryDirectory(prefix="denoise-model-") as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            tmp_file = tmp_dir / model_file
            _stream_download_file(model_url, tmp_file, timeout=120)
            shutil.copy2(tmp_file, target_file)

        if not check_denoise_model_exists(target_file):
            raise RuntimeError("Denoise model verification failed after download")
        LOGGER.info("Denoise model downloaded to: %s", target_file)
        return target_file
    except Exception as exc:
        LOGGER.error("Denoise model download failed: %s", exc)
        raise RuntimeError(f"Failed to download denoise model: {exc}") from exc


def _copy_tokenizer_from_snapshot(tmp_dir: Path, model_path: Path) -> bool:
    """Copy tokenizer assets from repository root tokenizer directory."""
    candidate = tmp_dir / "tokenizer"
    vocab = candidate / "vocab.json"
    merges = candidate / "merges.txt"
    tokenizer_config = candidate / "tokenizer_config.json"
    if not (vocab.exists() and merges.exists() and tokenizer_config.exists()):
        return False

    dst_dir = model_path / "tokenizer"
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vocab, dst_dir / "vocab.json")
    shutil.copy2(merges, dst_dir / "merges.txt")
    shutil.copy2(tokenizer_config, dst_dir / "tokenizer_config.json")
    LOGGER.info("Tokenizer assets copied from snapshot root path: %s", candidate)
    return True


def _download_qwen3_model(model_path: Path, spec: AsrModelSpec, model_name: str = "") -> Path:
    from modelscope.hub.snapshot_download import snapshot_download

    profile_subdir = spec.modelscope_profile or MODEL_PROFILES[
        select_model_profile_key(model_dir=model_path, model_name=model_name)
    ]
    core_patterns = [f"{profile_subdir}/{name}" for name in QWEN3_CORE_REQUIRED_FILES]
    LOGGER.info(
        "Downloading Qwen3-ASR files from ModelScope: repo=%s profile=%s target=%s",
        MODEL_REPO_ID,
        profile_subdir,
        model_path,
    )
    LOGGER.debug("ModelScope core allow_patterns=%s", core_patterns)

    with tempfile.TemporaryDirectory(prefix="qwen3-asr-ms-") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        snapshot_download(
            model_id=MODEL_REPO_ID,
            revision="master",
            allow_patterns=core_patterns,
            local_dir=str(tmp_dir),
        )

        source_root = tmp_dir / profile_subdir
        if not source_root.exists():
            raise RuntimeError(f"Missing downloaded source directory: {source_root}")

        for rel in QWEN3_CORE_REQUIRED_FILES:
            src = source_root / rel
            dst = model_path / rel
            if not src.exists():
                raise RuntimeError(f"Required file missing from ModelScope snapshot: {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        tokenizer_patterns = [
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "tokenizer/tokenizer_config.json",
        ]
        LOGGER.debug("ModelScope tokenizer allow_patterns=%s", tokenizer_patterns)
        snapshot_download(
            model_id=MODEL_REPO_ID,
            revision="master",
            allow_patterns=tokenizer_patterns,
            local_dir=str(tmp_dir),
        )

        if not _copy_tokenizer_from_snapshot(tmp_dir=tmp_dir, model_path=model_path):
            raise RuntimeError(
                "Tokenizer files not found in snapshot root tokenizer directory"
            )

    if not check_model_exists(model_path, model_spec=spec):
        raise RuntimeError("Model verification failed after extraction")

    LOGGER.info("Model downloaded to: %s", model_path)
    return model_path


def _download_sense_voice_model(
    model_path: Path,
    spec: AsrModelSpec,
    model_url: str = "",
) -> Path:
    archive_url = str(model_url or "").strip() or spec.default_url
    LOGGER.info(
        "Downloading SenseVoice archive: url=%s target=%s",
        archive_url,
        model_path,
    )

    with tempfile.TemporaryDirectory(prefix="sense-voice-dl-") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        archive_path = tmp_dir / "model.tar.bz2"
        downloaded_bytes = _stream_download_file(archive_url, archive_path, timeout=300)
        LOGGER.info(
            "Archive downloaded (%s), extracting...",
            format_size(downloaded_bytes),
        )

        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar(archive_path, extract_dir)

        source_dir = _locate_sense_voice_extracted_dir(extract_dir)
        if source_dir is None:
            raise RuntimeError(
                "Downloaded SenseVoice archive does not contain model(.int8).onnx and tokens.txt"
            )

        src_model = resolve_sense_voice_model_file(source_dir)
        assert src_model is not None
        shutil.copy2(src_model, model_path / src_model.name)
        shutil.copy2(source_dir / "tokens.txt", model_path / "tokens.txt")

    if not check_model_exists(model_path, model_spec=spec):
        raise RuntimeError("SenseVoice model verification failed after extraction")

    LOGGER.info("SenseVoice model downloaded to: %s", model_path)
    return model_path


def download_model(
    model_dir: Path,
    model_name: str = "",
    model_spec: AsrModelSpec | None = None,
    model_url: str = "",
) -> Path:
    """Download required files for the selected ASR model."""
    spec = _infer_spec(model_dir=model_dir, model_name=model_name, model_spec=model_spec)
    model_path = model_dir.resolve()
    model_path.mkdir(parents=True, exist_ok=True)

    if spec.download_type == "hf-fourier":
        from . import fourier

        subdir = model_path / fourier.SUBDIRECTORY
        if fourier.complete(subdir):
            LOGGER.info("Model already exists, skipping download: %s", subdir)
            return subdir
        if fourier.complete(model_path):
            LOGGER.info("Model already exists, skipping download: %s", model_path)
            return model_path
    elif check_model_exists(model_path, model_spec=spec):
        LOGGER.info("Model already exists, skipping download: %s", model_path)
        return model_path

    try:
        if spec.download_type == "hf-fourier":
            from . import fourier

            return fourier.download(model_path)
        if spec.download_type == "tar-bz2":
            return _download_sense_voice_model(
                model_path=model_path,
                spec=spec,
                model_url=model_url,
            )
        return _download_qwen3_model(
            model_path=model_path,
            spec=spec,
            model_name=model_name,
        )
    except Exception as exc:
        LOGGER.error("Download failed: %s", exc)
        raise RuntimeError(f"Failed to download model: {exc}") from exc


def format_size(size_bytes: int | float) -> str:
    size = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"
