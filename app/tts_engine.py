"""High-level MOSS-TTS-Nano engine managing built-in voices, custom voice cloning, and PCM streaming."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .tts_audio import StreamingAudioConverter, load_reference_audio_for_codec
from .tts_models import (
    BUILTIN_VOICE_DESCRIPTIONS,
    DEFAULT_TTS_VOICE_NAME,
    MOSS_TTS_SUPPORTED_LANGUAGES,
    TtsVoiceInfo,
)
from .tts_runtime import MossOnnxRuntime, SAMPLE_MODE_FIXED
from .tts_text import has_cjk, normalize_tts_text, split_text_for_synthesis

LOGGER = logging.getLogger("wyoming-moss-tts")

_VOICE_CACHE_SCHEMA_VERSION = 1
_INTER_CHUNK_PAUSE_SHORT_SECONDS = 0.35
_INTER_CHUNK_PAUSE_LONG_SECONDS = 0.22
_CODEC_FRAME_RATE_HZ = 12.5


def estimate_max_frames_for_text(text: str, configured_max_frames: int) -> int:
    """Compute a generous per-chunk frame ceiling to cap rare missed-EOS runaways."""
    cjk_count = sum(1 for ch in text if has_cjk(ch))
    other_count = sum(1 for ch in text if not ch.isspace() and not has_cjk(ch))
    # Generous slow-speech envelope (>2.5x normal speaking duration) + 3.5s margin
    max_seconds = 3.5 + cjk_count * 0.65 + other_count * 0.22
    estimated = max(25, int(math.ceil(max_seconds * _CODEC_FRAME_RATE_HZ)))
    return min(max(1, int(configured_max_frames)), estimated)


@dataclass(slots=True)
class _CustomVoiceEntry:
    info: TtsVoiceInfo
    wav_path: Path
    size: int
    mtime_ns: int
    prompt_codes: list[list[int]] | None = None


@dataclass(slots=True)
class SynthesisStats:
    voice_name: str
    is_custom_voice: bool
    input_chars: int
    normalized_text: str
    chunk_count: int
    ttfa_seconds: float
    total_seconds: float
    audio_seconds: float
    total_bytes: int

    @property
    def rtf(self) -> float:
        return self.total_seconds / self.audio_seconds if self.audio_seconds > 0 else 0.0


def scan_custom_voice_wavs(voices_dir: Path) -> dict[str, Path]:
    """Discover user-added reference WAV files under ``voices_dir``.

    Supports two user-friendly layouts:
    - ``<voices_dir>/<voice_name>.wav``
    - ``<voices_dir>/<voice_name>/*.wav`` (uses the first sorted WAV in the folder)
    """
    if not voices_dir.exists() or not voices_dir.is_dir():
        return {}

    discovered: dict[str, Path] = {}
    for entry in sorted(voices_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix.lower() == ".wav":
            voice_name = entry.stem.strip()
            if voice_name:
                discovered[voice_name] = entry.resolve()
        elif entry.is_dir():
            wavs = sorted(
                (p for p in entry.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".wav"),
                key=lambda p: p.name.lower(),
            )
            if not wavs:
                continue
            voice_name = entry.name.strip()
            if not voice_name:
                continue
            if len(wavs) > 1:
                LOGGER.debug(
                    "Multiple WAV files under custom voice directory %s; using %s",
                    entry,
                    wavs[0].name,
                )
            discovered[voice_name] = wavs[0].resolve()
    return discovered


class MossTtsEngine:
    """Thread-safe MOSS-TTS-Nano engine with hot custom voice cloning and mono/resampled streaming."""

    def __init__(
        self,
        *,
        model_dir: Path,
        voices_dir: Path | None = None,
        cache_dir: Path | None = None,
        default_voice: str = "",
        output_sample_rate: int = 24000,
        output_channels: int = 1,
        num_threads: int = 2,
        allow_spinning: bool = False,
        sample_mode: str = SAMPLE_MODE_FIXED,
        execution_provider: str = "cpu",
        max_new_frames: int = 375,
        max_text_tokens: int = 75,
        max_ref_seconds: float = 12.0,
        normalize_text: bool = True,
        preload_custom_voices: bool = True,
        warmup: bool = True,
        seed: int | None = None,
        runtime: Any | None = None,
        sp_model: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.voices_dir = Path(voices_dir).expanduser().resolve() if voices_dir else None
        self.cache_dir = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir
            else (self.model_dir / ".voice_cache").resolve()
        )
        self.configured_default_voice = str(default_voice or "").strip()
        self.output_sample_rate = int(output_sample_rate)
        self.output_channels = int(output_channels)
        self.max_new_frames = max(1, int(max_new_frames))
        self.max_text_tokens = max(8, int(max_text_tokens))
        self.max_ref_seconds = max(1.0, float(max_ref_seconds))
        self.normalize_text = bool(normalize_text)

        # Lock hierarchy: _infer_lock (outer, heavy ONNX/encode) -> _voices_lock (inner, fast metadata only).
        # list_voices() ONLY acquires _voices_lock and never computes file hashes or touches ONNX runtime,
        # so concurrent Wyoming `describe` probes never stall behind active synthesis.
        self._voices_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._runtime = (
            runtime
            if runtime is not None
            else MossOnnxRuntime(
                model_dir=self.model_dir,
                thread_count=num_threads,
                allow_spinning=allow_spinning,
                max_new_frames=max_new_frames,
                sample_mode=sample_mode,
                execution_provider=execution_provider,
                seed=seed,
            )
        )
        if sp_model is not None:
            self._sp_model = sp_model
        else:
            try:
                import sentencepiece as spm
            except ImportError as exc:
                raise ImportError(
                    "sentencepiece is required for MOSS-TTS-Nano tokenization. "
                    "Install dependencies with: pip install -r requirements-tts.txt"
                ) from exc
            self._sp_model = spm.SentencePieceProcessor(model_file=str(self._runtime.tokenizer_path))

        self._builtin_voices: dict[str, TtsVoiceInfo] = {}
        self._builtin_codes: dict[str, list[list[int]]] = {}
        self._load_builtin_voices()

        self._custom_voices: dict[str, _CustomVoiceEntry] = {}
        self._custom_dir_sig: tuple[tuple[str, str, int, int], ...] = ()
        self.refresh_custom_voices(encode_missing=preload_custom_voices)

        if warmup:
            t0 = time.perf_counter()
            self._runtime.warmup()
            LOGGER.info("MOSS-TTS-Nano warmup completed in %.2fs", time.perf_counter() - t0)

    def _load_builtin_voices(self) -> None:
        for item in self._runtime.list_builtin_voices():
            name = str(item.get("voice") or "").strip()
            codes = item.get("prompt_audio_codes")
            if not name or not codes:
                continue
            desc = BUILTIN_VOICE_DESCRIPTIONS.get(
                name, f"MOSS-TTS-Nano built-in voice ({name})"
            )
            self._builtin_voices[name] = TtsVoiceInfo(
                name=name,
                description=desc,
                languages=MOSS_TTS_SUPPORTED_LANGUAGES,
                is_custom=False,
                source_path=None,
                prompt_frames=len(codes),
            )
            self._builtin_codes[name] = [list(row) for row in codes]

    def _compute_file_sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                buf = f.read(65536)
                if not buf:
                    break
                digest.update(buf)
        return digest.hexdigest()

    def _cache_file_for_hash(self, file_sha256: str) -> Path:
        return self.cache_dir / f"{file_sha256[:24]}_v{_VOICE_CACHE_SCHEMA_VERSION}_s{int(round(self.max_ref_seconds * 10))}.json"

    def _try_load_cached_codes(self, wav_path: Path) -> tuple[list[list[int]] | None, str]:
        file_hash = self._compute_file_sha256(wav_path)
        cache_path = self._cache_file_for_hash(file_hash)
        if not cache_path.is_file():
            return None, file_hash
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                payload.get("schema_version") == _VOICE_CACHE_SCHEMA_VERSION
                and payload.get("sha256") == file_hash
                and payload.get("codec_sample_rate") == self._runtime.sample_rate
                and payload.get("num_quantizers") == self._runtime.num_quantizers
                and isinstance(payload.get("prompt_audio_codes"), list)
                and payload["prompt_audio_codes"]
            ):
                return payload["prompt_audio_codes"], file_hash
        except Exception as exc:
            LOGGER.warning("Ignoring invalid voice cache %s: %s", cache_path, exc)
        return None, file_hash

    def _save_cached_codes(
        self,
        *,
        voice_name: str,
        wav_path: Path,
        file_hash: str,
        codes: list[list[int]],
    ) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = self._cache_file_for_hash(file_hash)
            payload = {
                "schema_version": _VOICE_CACHE_SCHEMA_VERSION,
                "voice_name": voice_name,
                "source_file": wav_path.name,
                "sha256": file_hash,
                "codec_sample_rate": self._runtime.sample_rate,
                "num_quantizers": self._runtime.num_quantizers,
                "prompt_audio_codes": codes,
            }
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            tmp_path.replace(cache_path)
        except OSError as exc:
            LOGGER.warning("Failed to persist voice code cache for %s: %s", voice_name, exc)

    def refresh_custom_voices(self, *, encode_missing: bool = False) -> list[TtsVoiceInfo]:
        """Rescan custom voice WAV directory; optionally load cache / pre-encode uncached files."""
        if not encode_missing:
            with self._voices_lock:
                self._scan_custom_voices_locked()
                return [entry.info for entry in self._custom_voices.values()]

        with self._infer_lock:
            with self._voices_lock:
                self._scan_custom_voices_locked()
                pending = [
                    (name, entry.wav_path, entry.size, entry.mtime_ns)
                    for name, entry in self._custom_voices.items()
                    if entry.prompt_codes is None
                ]
            if pending:
                self._resolve_or_encode_custom_entries_under_infer_lock(pending)
            with self._voices_lock:
                return [entry.info for entry in self._custom_voices.values()]

    def _scan_custom_voices_locked(self) -> None:
        """Fast stat-only directory scan under ``_voices_lock`` (no SHA-256, no ONNX calls)."""
        if self.voices_dir is None:
            return

        discovered = scan_custom_voice_wavs(self.voices_dir)
        sig_items: list[tuple[str, str, int, int]] = []
        valid_discovered: dict[str, tuple[Path, int, int]] = {}
        for name, wav_path in discovered.items():
            try:
                st = wav_path.stat()
                sig_items.append((name, str(wav_path), st.st_size, st.st_mtime_ns))
                valid_discovered[name] = (wav_path, st.st_size, st.st_mtime_ns)
            except OSError as exc:
                LOGGER.warning("Skipping unreadable custom voice file %s: %s", wav_path, exc)

        sig = tuple(sig_items)
        if sig == self._custom_dir_sig:
            return

        new_map: dict[str, _CustomVoiceEntry] = {}
        for name, (wav_path, size, mtime_ns) in valid_discovered.items():
            existing = self._custom_voices.get(name)
            if (
                existing is not None
                and existing.wav_path == wav_path
                and existing.size == size
                and existing.mtime_ns == mtime_ns
            ):
                new_map[name] = existing
                continue

            info = TtsVoiceInfo(
                name=name,
                description=f"Custom reference voice ({wav_path.name})",
                languages=MOSS_TTS_SUPPORTED_LANGUAGES,
                is_custom=True,
                source_path=wav_path,
                prompt_frames=0,
            )
            new_map[name] = _CustomVoiceEntry(
                info=info,
                wav_path=wav_path,
                size=size,
                mtime_ns=mtime_ns,
                prompt_codes=None,
            )
        self._custom_voices = new_map
        self._custom_dir_sig = sig
        if new_map:
            LOGGER.info(
                "Discovered %d custom voice(s) under %s: %s",
                len(new_map),
                self.voices_dir,
                ", ".join(sorted(new_map.keys())),
            )

    def _apply_custom_codes_locked(
        self,
        *,
        name: str,
        wav_path: Path,
        size: int,
        mtime_ns: int,
        codes: list[list[int]] | None,
    ) -> None:
        """Update cached prompt codes if the entry still matches the scanned file version."""
        entry = self._custom_voices.get(name)
        if (
            entry is None
            or entry.wav_path != wav_path
            or entry.size != size
            or entry.mtime_ns != mtime_ns
        ):
            return
        if codes is None:
            self._custom_voices.pop(name, None)
            return
        entry.prompt_codes = codes
        entry.info = TtsVoiceInfo(
            name=entry.info.name,
            description=entry.info.description,
            languages=entry.info.languages,
            is_custom=True,
            source_path=entry.wav_path,
            prompt_frames=len(codes),
        )

    def _resolve_or_encode_custom_entries_under_infer_lock(
        self,
        entries: list[tuple[str, Path, int, int]],
    ) -> None:
        """Load cached prompt codes from disk or transiently encode missing WAVs (caller holds _infer_lock)."""
        if not entries:
            return

        to_encode: list[tuple[str, Path, int, int, str]] = []
        for name, wav_path, size, mtime_ns in entries:
            try:
                cached_codes, file_hash = self._try_load_cached_codes(wav_path)
            except OSError as exc:
                LOGGER.error("Failed to read custom voice '%s' from %s: %s", name, wav_path, exc)
                with self._voices_lock:
                    self._apply_custom_codes_locked(
                        name=name,
                        wav_path=wav_path,
                        size=size,
                        mtime_ns=mtime_ns,
                        codes=None,
                    )
                continue

            if cached_codes is not None:
                with self._voices_lock:
                    self._apply_custom_codes_locked(
                        name=name,
                        wav_path=wav_path,
                        size=size,
                        mtime_ns=mtime_ns,
                        codes=cached_codes,
                    )
                LOGGER.debug("Loaded cached voice codes for '%s' (%d frames)", name, len(cached_codes))
            else:
                to_encode.append((name, wav_path, size, mtime_ns, file_hash))

        if not to_encode:
            return

        try:
            with self._runtime.transient_encoder() as encode_fn:
                for name, wav_path, size, mtime_ns, file_hash in to_encode:
                    try:
                        t0 = time.perf_counter()
                        waveform = load_reference_audio_for_codec(
                            wav_path,
                            target_sample_rate=self._runtime.sample_rate,
                            target_channels=self._runtime.channels,
                            max_seconds=self.max_ref_seconds,
                        )
                        codes = encode_fn(waveform)
                        if not codes:
                            raise ValueError("Codec encoder returned zero frames")
                        with self._voices_lock:
                            self._apply_custom_codes_locked(
                                name=name,
                                wav_path=wav_path,
                                size=size,
                                mtime_ns=mtime_ns,
                                codes=codes,
                            )
                        self._save_cached_codes(
                            voice_name=name,
                            wav_path=wav_path,
                            file_hash=file_hash,
                            codes=codes,
                        )
                        LOGGER.info(
                            "Encoded custom voice '%s' (%s -> %d frames in %.2fs)",
                            name,
                            wav_path.name,
                            len(codes),
                            time.perf_counter() - t0,
                        )
                    except Exception as exc:
                        LOGGER.error(
                            "Failed to encode custom voice '%s' from %s: %s",
                            name,
                            wav_path,
                            exc,
                        )
                        with self._voices_lock:
                            self._apply_custom_codes_locked(
                                name=name,
                                wav_path=wav_path,
                                size=size,
                                mtime_ns=mtime_ns,
                                codes=None,
                            )
        except Exception as exc:
            LOGGER.error("Unable to initialize codec encoder for custom voices: %s", exc)

    def _resolve_default_voice_name_locked(self, language: str | None = None) -> str:
        # 1. Explicit user-configured default voice
        if self.configured_default_voice:
            matched = self._find_voice_key_locked(self.configured_default_voice)
            if matched is not None:
                return matched
            LOGGER.warning(
                "Configured default voice '%s' not found; falling back automatically",
                self.configured_default_voice,
            )

        # 2. If user dropped custom voice(s) in voices_dir, prefer the first custom voice
        if self._custom_voices:
            return next(iter(self._custom_voices.keys()))

        # 3. Language-aware built-in default when caller only specifies language (e.g. "en")
        lang = str(language or "").strip().lower().replace("_", "-")
        if lang.startswith("en"):
            for preferred_en in ("Ava", "Bella", "Adam", "Nathan"):
                if preferred_en in self._builtin_voices:
                    return preferred_en

        if DEFAULT_TTS_VOICE_NAME in self._builtin_voices:
            return DEFAULT_TTS_VOICE_NAME
        if self._builtin_voices:
            return next(iter(self._builtin_voices.keys()))
        raise RuntimeError("No TTS voices are available (neither custom nor built-in)")

    def _find_voice_key_locked(self, requested: str) -> str | None:
        target = requested.strip().lower()
        if not target:
            return None
        for key in self._custom_voices:
            if key.lower() == target:
                return key
        for key in self._builtin_voices:
            if key.lower() == target:
                return key
        return None

    def list_voices(self) -> list[TtsVoiceInfo]:
        """Return all available voices (custom voices first, followed by built-in voices).

        Only acquires ``_voices_lock`` (stat-only scan, no SHA-256 or ONNX work), so it never
        blocks behind active synthesis.
        """
        with self._voices_lock:
            self._scan_custom_voices_locked()
            default_name = self._resolve_default_voice_name_locked()
            ordered: list[TtsVoiceInfo] = []
            seen: set[str] = set()

            # Put the default voice first so Home Assistant pre-selects it cleanly.
            if default_name in self._custom_voices:
                ordered.append(self._custom_voices[default_name].info)
                seen.add(default_name)
            elif default_name in self._builtin_voices:
                ordered.append(self._builtin_voices[default_name])
                seen.add(default_name)

            for name, entry in self._custom_voices.items():
                if name not in seen:
                    ordered.append(entry.info)
                    seen.add(name)
            for name, info in self._builtin_voices.items():
                if name not in seen:
                    ordered.append(info)
                    seen.add(name)
            return ordered

    def _resolve_prompt_codes_under_infer_lock(
        self,
        voice_name: str | None,
        language: str | None,
    ) -> tuple[str, bool, list[list[int]]]:
        """Resolve voice prompt codes while holding ``_infer_lock`` (minimizing ``_voices_lock`` hold)."""
        pending_entry: tuple[str, Path, int, int] | None = None
        with self._voices_lock:
            self._scan_custom_voices_locked()

            resolved_key: str | None = None
            if voice_name and str(voice_name).strip():
                resolved_key = self._find_voice_key_locked(str(voice_name))
                if resolved_key is None:
                    LOGGER.warning(
                        "Requested voice '%s' not found; falling back to default voice",
                        voice_name,
                    )

            if resolved_key is None:
                resolved_key = self._resolve_default_voice_name_locked(language=language)

            if resolved_key in self._custom_voices:
                entry = self._custom_voices[resolved_key]
                if entry.prompt_codes is not None:
                    return resolved_key, True, entry.prompt_codes
                pending_entry = (resolved_key, entry.wav_path, entry.size, entry.mtime_ns)
            else:
                return resolved_key, False, self._builtin_codes[resolved_key]

        # Encode or load cached custom voice outside _voices_lock (still under _infer_lock)
        assert pending_entry is not None
        self._resolve_or_encode_custom_entries_under_infer_lock([pending_entry])

        with self._voices_lock:
            entry = self._custom_voices.get(pending_entry[0])
            if entry is not None and entry.prompt_codes:
                return pending_entry[0], True, entry.prompt_codes
            LOGGER.warning(
                "Custom voice '%s' could not be encoded; falling back to built-in voice",
                pending_entry[0],
            )
            fallback = (
                DEFAULT_TTS_VOICE_NAME
                if DEFAULT_TTS_VOICE_NAME in self._builtin_codes
                else next(iter(self._builtin_codes.keys()))
            )
            return fallback, False, self._builtin_codes[fallback]

    def encode_text(self, text: str) -> list[int]:
        return [int(tok) for tok in self._sp_model.encode(str(text or ""), out_type=int)]

    def count_text_tokens(self, text: str) -> int:
        return len(self.encode_text(text))

    def synthesize_pcm_stream(
        self,
        text: str,
        *,
        voice_name: str | None = None,
        language: str | None = None,
        cancel_event: threading.Event | None = None,
        add_trailing_silence: float = 0.0,
    ) -> Iterator[tuple[bytes, SynthesisStats | None]]:
        """Stream synthesized PCM16 bytes for ``text``.

        Yields ``(pcm_bytes, None)`` during streaming and a final ``(b"", SynthesisStats)``
        item once synthesis finishes (or cancels).
        """
        raw_text = str(text or "").strip()
        prepared = (
            normalize_tts_text(raw_text, enable_semantic_tn=True)
            if self.normalize_text
            else raw_text
        )

        with self._infer_lock:
            resolved_voice, is_custom, prompt_codes = self._resolve_prompt_codes_under_infer_lock(
                voice_name=voice_name,
                language=language,
            )
            if not prepared:
                yield b"", SynthesisStats(
                    voice_name=resolved_voice,
                    is_custom_voice=is_custom,
                    input_chars=len(raw_text),
                    normalized_text="",
                    chunk_count=0,
                    ttfa_seconds=0.0,
                    total_seconds=0.0,
                    audio_seconds=0.0,
                    total_bytes=0,
                )
                return

            chunks = split_text_for_synthesis(
                prepared,
                count_tokens=self.count_text_tokens,
                max_tokens=self.max_text_tokens,
            )
            converter = StreamingAudioConverter(
                input_sample_rate=self._runtime.sample_rate,
                output_sample_rate=self.output_sample_rate,
                output_channels=self.output_channels,
            )

            t0 = time.perf_counter()
            ttfa: float | None = None
            total_bytes = 0
            bytes_per_second = self.output_sample_rate * self.output_channels * 2

            for idx, text_chunk in enumerate(chunks):
                if cancel_event is not None and cancel_event.is_set():
                    break

                token_ids = self.encode_text(text_chunk)
                if not token_ids:
                    continue

                chunk_max_frames = estimate_max_frames_for_text(text_chunk, self.max_new_frames)
                for audio_chunk in self._runtime.stream_synthesize_chunk(
                    prompt_codes,
                    token_ids,
                    cancel_event=cancel_event,
                    max_frames=chunk_max_frames,
                ):
                    pcm = converter.process_chunk(audio_chunk)
                    if pcm:
                        if ttfa is None:
                            ttfa = time.perf_counter() - t0
                        total_bytes += len(pcm)
                        yield pcm, None

                if idx < len(chunks) - 1 and (cancel_event is None or not cancel_event.is_set()):
                    pause_s = (
                        _INTER_CHUNK_PAUSE_SHORT_SECONDS
                        if len(text_chunk) <= 8
                        else _INTER_CHUNK_PAUSE_LONG_SECONDS
                    )
                    silence = converter.silence_bytes(pause_s)
                    if silence:
                        total_bytes += len(silence)
                        yield silence, None

            if add_trailing_silence > 0 and total_bytes > 0 and (cancel_event is None or not cancel_event.is_set()):
                tail_silence = converter.silence_bytes(add_trailing_silence)
                if tail_silence:
                    total_bytes += len(tail_silence)
                    yield tail_silence, None

            total_s = time.perf_counter() - t0
            audio_s = total_bytes / float(bytes_per_second) if bytes_per_second > 0 else 0.0
            stats = SynthesisStats(
                voice_name=resolved_voice,
                is_custom_voice=is_custom,
                input_chars=len(raw_text),
                normalized_text=prepared,
                chunk_count=len(chunks),
                ttfa_seconds=ttfa if ttfa is not None else total_s,
                total_seconds=total_s,
                audio_seconds=audio_s,
                total_bytes=total_bytes,
            )
            yield b"", stats
