from __future__ import annotations

import inspect
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sherpa_onnx

from .downloader import resolve_sense_voice_model_file
from .models import AsrModelSpec, DEFAULT_MODEL_NAME, resolve_asr_model_spec

LOGGER = logging.getLogger("wyoming-sherpa-onnx")
_TRANSCRIPT_MARKER_RE = re.compile(r"<asr_text>", flags=re.IGNORECASE)
_DUPLICATED_PHRASE_RE = re.compile(r"(.{2,8})\1")
_SENTENCE_RE = re.compile(r"[^。！？!?]+[。！？!?]?")
_SENSE_VOICE_TAG_RE = re.compile(r"<\|[^|]+\|>")
# Conservative digital-silence floor (-80 dBFS, ~3/32768 in int16) to avoid
# spurious single-token hallucinations on all-zero / muted buffers without
# filtering out quiet or far-field whispers.
_DIGITAL_SILENCE_PEAK = 1e-4


@dataclass(slots=True)
class AudioFormat:
    rate: int
    width: int
    channels: int


@dataclass(slots=True)
class AsrStream:
    pcm_buffer: bytearray = field(default_factory=bytearray)


# Backward-compatible alias
Qwen3AsrStream = AsrStream


class AsrEngine:
    def __init__(
        self,
        model_dir: Path,
        sample_rate: int,
        num_threads: int,
        hotwords: str = "",
        model_spec: AsrModelSpec | None = None,
        sense_voice_language: str = "",
        sense_voice_use_itn: bool = True,
        preserve_repetitions: bool = False,
    ) -> None:
        self.model_dir = model_dir
        self.sample_rate = sample_rate
        self.num_threads = num_threads
        self.hotwords = hotwords.strip()
        self.model_spec = (
            model_spec
            or resolve_asr_model_spec(model_dir.name)
            or resolve_asr_model_spec(DEFAULT_MODEL_NAME)
        )
        assert self.model_spec is not None
        self.sense_voice_language = sense_voice_language.strip().lower()
        if self.sense_voice_language == "auto":
            self.sense_voice_language = ""
        self.sense_voice_use_itn = bool(sense_voice_use_itn)
        self.preserve_repetitions = preserve_repetitions or self.model_spec.preserve_repetitions
        self.recognizer = self._build_recognizer()

        hotwords_count = len([x for x in self.hotwords.split(",") if x.strip()])
        LOGGER.info(
            "Initialized ASR engine: model=%s family=%s model_dir=%s sample_rate=%s num_threads=%s",
            self.model_spec.canonical_name,
            self.model_spec.family,
            self.model_dir,
            self.sample_rate,
            self.num_threads,
        )
        LOGGER.debug(
            "ASR engine options: hotwords_count=%s sense_voice_language=%r sense_voice_use_itn=%s",
            hotwords_count,
            self.sense_voice_language,
            self.sense_voice_use_itn,
        )

        self._width_divisors = {
            2: 32768.0,
            4: 2147483648.0,
            1: 128.0,
        }
        self._dtype_map = {2: np.int16, 4: np.int32, 1: np.uint8}

    def _build_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        if self.model_spec.family == "sense-voice":
            return self._build_sense_voice_recognizer()
        return self._build_qwen3_recognizer()

    def _build_qwen3_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        factory = getattr(sherpa_onnx.OfflineRecognizer, "from_qwen3_asr", None)
        if not callable(factory):
            raise RuntimeError(
                "Current sherpa-onnx build does not expose OfflineRecognizer.from_qwen3_asr."
            )

        kwargs = {
            "conv_frontend": str(self.model_dir / "conv_frontend.onnx"),
            "encoder": str(self.model_dir / "encoder.int8.onnx"),
            "decoder": str(self.model_dir / "decoder.int8.onnx"),
            "tokenizer": str(self.model_dir / "tokenizer"),
            "num_threads": self.num_threads,
            "sample_rate": self.sample_rate,
            "debug": False,
        }
        if self.hotwords:
            supports_hotwords = False
            try:
                supports_hotwords = "hotwords" in inspect.signature(factory).parameters
            except (TypeError, ValueError):
                supports_hotwords = False

            if supports_hotwords:
                kwargs["hotwords"] = self.hotwords
                LOGGER.info("Global hotwords enabled: %s", self.hotwords)
            else:
                LOGGER.warning(
                    "Installed sherpa-onnx does not expose hotwords in from_qwen3_asr; ignore global hotwords."
                )

        LOGGER.debug("Qwen3-ASR factory kwargs resolved: %s", sorted(kwargs.keys()))
        return factory(**kwargs)

    def _build_sense_voice_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        factory = getattr(sherpa_onnx.OfflineRecognizer, "from_sense_voice", None)
        if not callable(factory):
            raise RuntimeError(
                "Current sherpa-onnx build does not expose OfflineRecognizer.from_sense_voice."
            )

        model_file = resolve_sense_voice_model_file(self.model_dir)
        if model_file is None:
            raise FileNotFoundError(
                f"SenseVoice ONNX model not found under {self.model_dir}"
            )
        tokens_file = self.model_dir / "tokens.txt"
        if not tokens_file.exists():
            raise FileNotFoundError(f"SenseVoice tokens.txt not found: {tokens_file}")

        if self.hotwords:
            LOGGER.warning(
                "Hotwords are not natively supported by SenseVoice models; ignoring global hotwords."
            )

        kwargs = {
            "model": str(model_file),
            "tokens": str(tokens_file),
            "num_threads": self.num_threads,
            "sample_rate": self.sample_rate,
            "language": self.sense_voice_language,
            "use_itn": self.sense_voice_use_itn,
            "debug": False,
        }
        LOGGER.debug("SenseVoice factory kwargs resolved: %s", sorted(kwargs.keys()))
        return factory(**kwargs)

    def create_stream(self) -> AsrStream:
        LOGGER.debug("Created offline ASR stream")
        return AsrStream()

    def pcm_chunk_to_model_waveform(self, pcm_bytes: bytes, fmt: AudioFormat) -> np.ndarray:
        waveform = self._pcm_to_float32(pcm_bytes, fmt.width, fmt.channels)
        if fmt.rate != self.sample_rate:
            waveform = self._resample_linear(waveform, fmt.rate, self.sample_rate)
        return waveform

    def feed_waveform_to_stream(self, stream: AsrStream, waveform: np.ndarray) -> None:
        if waveform.size == 0:
            return
        stream.pcm_buffer.extend(
            (np.clip(waveform, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        )
        LOGGER.debug(
            "Accepted waveform: waveform_samples=%s buffered_pcm=%s",
            waveform.size,
            len(stream.pcm_buffer),
        )

    def finish_stream(self, stream: AsrStream) -> str:
        if not stream.pcm_buffer:
            return ""

        waveform = (
            np.frombuffer(bytes(stream.pcm_buffer), dtype=np.int16).astype(np.float32)
            / 32768.0
        )
        if waveform.size == 0 or float(np.max(np.abs(waveform))) < _DIGITAL_SILENCE_PEAK:
            LOGGER.debug("Skipping ASR decode for digitally silent buffer")
            return ""

        recognizer_stream = self.recognizer.create_stream()
        recognizer_stream.accept_waveform(self.sample_rate, waveform)
        self.recognizer.decode_stream(recognizer_stream)
        final_text = self._sanitize_text(self._extract_text(recognizer_stream))
        LOGGER.debug("Final transcript text: %r", final_text)
        return final_text

    def _extract_text(self, stream) -> str:
        stream_result = getattr(stream, "result", None)
        if stream_result is not None:
            if self.model_spec.family == "sense-voice":
                lang = str(getattr(stream_result, "lang", "") or "").strip().lower()
                if lang in ("<|nospeech|>", "nospeech"):
                    LOGGER.debug("SenseVoice classified audio as nospeech; returning empty transcript")
                    return ""
            text = getattr(stream_result, "text", "")
            if text:
                return str(text)

        get_result = getattr(self.recognizer, "get_result", None)
        if callable(get_result):
            result = get_result(stream)
            if isinstance(result, str):
                return result
            if isinstance(result, dict):
                return str(result.get("text", ""))

        return ""

    def _sanitize_text(self, text: str) -> str:
        spec = getattr(self, "model_spec", None)
        if spec is not None and spec.family == "sense-voice":
            return _SENSE_VOICE_TAG_RE.sub("", text or "").strip()

        # sherpa may return the raw Qwen language header before this delimiter.
        cleaned = _TRANSCRIPT_MARKER_RE.split(text or "", maxsplit=1)[-1].strip()
        if getattr(self, "preserve_repetitions", False):
            return cleaned
        # Collapse accidental repeated phrases caused by segmented decoding.
        for _ in range(2):
            next_cleaned = _DUPLICATED_PHRASE_RE.sub(r"\1", cleaned)
            if next_cleaned == cleaned:
                break
            cleaned = next_cleaned
        return self._collapse_prefix_sentences(cleaned)

    def _collapse_prefix_sentences(self, text: str) -> str:
        parts = [m.group(0).strip() for m in _SENTENCE_RE.finditer(text) if m.group(0).strip()]
        if len(parts) < 2:
            return text

        reduced: list[str] = []
        for part in parts:
            core = part.rstrip("。！？!?").strip()
            if not core:
                continue
            if reduced:
                prev = reduced[-1]
                prev_core = prev.rstrip("。！？!?").strip()
                # Prefer longer sentence when adjacent sentences are prefix-related.
                if core.startswith(prev_core) and len(core) > len(prev_core):
                    reduced[-1] = part
                    continue
                if prev_core.startswith(core):
                    continue
            reduced.append(part)

        return "".join(reduced).strip() if reduced else text

    def _pcm_to_float32(self, pcm: bytes, width: int, channels: int) -> np.ndarray:
        dtype = self._dtype_map.get(width)
        if dtype is None:
            raise ValueError(f"Unsupported sample width: {width}")

        divisor = self._width_divisors[width]
        data = np.frombuffer(pcm, dtype=dtype).astype(np.float32) / divisor
        if width == 1:
            data -= 128.0 / divisor

        if channels > 1:
            usable = (data.size // channels) * channels
            if usable > 0:
                data = data[:usable].reshape(-1, channels).mean(axis=1)
        return data

    def _resample_linear(self, samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
        if src_rate == dst_rate or samples.size == 0:
            return samples

        duration = samples.size / float(src_rate)
        new_size = int(round(duration * dst_rate))
        if new_size <= 1:
            return np.empty(0, dtype=np.float32)

        src_x = np.linspace(0.0, duration, num=samples.size, endpoint=False, dtype=np.float64)
        dst_x = np.linspace(0.0, duration, num=new_size, endpoint=False, dtype=np.float64)
        return np.interp(dst_x, src_x, samples).astype(np.float32)


# Backward-compatible alias
Qwen3AsrEngine = AsrEngine
