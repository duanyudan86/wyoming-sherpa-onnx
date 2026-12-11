"""Tuned pure-ONNX CPU runtime for MOSS-TTS-Nano.

Adapted from OpenMOSS/MOSS-TTS-Nano ort_cpu_runtime.py (Apache-2.0) with:
- Multi-session spin-wait disabled by default (prevents 3x+ CPU thrashing on 2-8 core CPUs).
- Lean session loading (only streaming inference graphs resident in RAM).
- Transient on-demand codec encoder context manager (frees encoder RAM after cloning).
- Streaming generator API with cancellation support for Wyoming clients.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

LOGGER = logging.getLogger("wyoming-moss-tts")


def _import_ort() -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for MOSS-TTS-Nano inference. "
            "Install dependencies with: pip install -r requirements-tts.txt"
        ) from exc
    return ort

SAMPLE_MODE_GREEDY = "greedy"
SAMPLE_MODE_FIXED = "fixed"
SAMPLE_MODE_FULL = "full"
EXECUTION_PROVIDER_CPU = "cpu"
EXECUTION_PROVIDER_CUDA = "cuda"

MANIFEST_CANDIDATE_RELATIVE_PATHS = (
    "browser_poc_manifest.json",
    "MOSS-TTS-Nano-100M-ONNX/browser_poc_manifest.json",
    "MOSS-TTS-Nano-ONNX-CPU/browser_poc_manifest.json",
)
MODEL_DIR_ALIAS_MAP = {
    "MOSS-TTS-Nano-ONNX-CPU": "MOSS-TTS-Nano-100M-ONNX",
    "MOSS-Audio-Tokenizer-Nano-ONNX-CPU": "MOSS-Audio-Tokenizer-Nano-ONNX",
}


def _argmax(values: np.ndarray) -> int:
    return int(np.argmax(values))


def normalize_execution_provider(raw_execution_provider: str | None) -> str:
    normalized = str(raw_execution_provider or EXECUTION_PROVIDER_CPU).strip().lower()
    if normalized in {EXECUTION_PROVIDER_CPU, "cpuexecutionprovider"}:
        return EXECUTION_PROVIDER_CPU
    if normalized in {EXECUTION_PROVIDER_CUDA, "gpu", "cudaexecutionprovider"}:
        return EXECUTION_PROVIDER_CUDA
    raise ValueError("execution_provider must be one of: cpu, cuda")


def normalize_sample_mode(raw_sample_mode: str | None, raw_do_sample: bool = True) -> str:
    normalized = str(raw_sample_mode or "").strip().lower()
    if normalized in {SAMPLE_MODE_GREEDY, SAMPLE_MODE_FIXED, SAMPLE_MODE_FULL}:
        return normalized
    if normalized == "mixed3":
        return SAMPLE_MODE_FIXED if raw_do_sample else SAMPLE_MODE_GREEDY
    return SAMPLE_MODE_GREEDY if not raw_do_sample else SAMPLE_MODE_FIXED


def _resolve_ort_providers(execution_provider: str) -> list[Any]:
    normalized = normalize_execution_provider(execution_provider)
    if normalized == EXECUTION_PROVIDER_CPU:
        return ["CPUExecutionProvider"]
    ort = _import_ort()
    available_providers = set(ort.get_available_providers())
    if "CUDAExecutionProvider" not in available_providers:
        available = ", ".join(ort.get_available_providers()) or "none"
        raise RuntimeError(
            "CUDAExecutionProvider was requested, but this onnxruntime build does not expose it. "
            f"Available providers: {available}"
        )
    preload_dlls = getattr(ort, "preload_dlls", None)
    if callable(preload_dlls):
        preload_dlls()
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def _extract_last_hidden(hidden_states: np.ndarray) -> np.ndarray:
    if hidden_states.ndim == 2:
        return hidden_states.astype(np.float32, copy=False)
    if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
        raise ValueError(f"Unexpected global_hidden shape: {hidden_states.shape}")
    return hidden_states[:, -1, :].astype(np.float32, copy=False)


def _apply_repetition_penalty(
    values: np.ndarray,
    previous_token_ids: list[int],
    repetition_penalty: float,
) -> np.ndarray:
    if not previous_token_ids or repetition_penalty == 1.0:
        return values
    result = values.copy()
    for token_id in set(int(item) for item in previous_token_ids):
        if 0 <= token_id < result.shape[0]:
            result[token_id] = (
                result[token_id] * repetition_penalty
                if result[token_id] < 0
                else result[token_id] / repetition_penalty
            )
    return result


def _argmax_with_repetition_penalty(
    values: np.ndarray,
    previous_token_set: set[int],
    repetition_penalty: float,
) -> int:
    if not previous_token_set or repetition_penalty == 1.0:
        return int(np.argmax(values))
    penalized = _apply_repetition_penalty(values, list(previous_token_set), repetition_penalty)
    return int(np.argmax(penalized))


def _softmax(values: np.ndarray) -> np.ndarray:
    max_value = float(np.max(values))
    shifted = np.asarray(values - max_value, dtype=np.float64)
    exps = np.exp(shifted)
    return exps / np.sum(exps, dtype=np.float64)


def _sample_from_scores(
    values: np.ndarray,
    *,
    do_sample: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    if not do_sample:
        return _argmax(values)
    if temperature <= 0:
        raise ValueError("temperature must be positive when do_sample=True")
    scores = np.asarray(values, dtype=np.float32).copy() / float(temperature)
    if 0 < top_k < scores.shape[0]:
        sorted_desc = np.sort(scores)[::-1]
        threshold = float(sorted_desc[top_k - 1])
        scores[scores < threshold] = float("-inf")
    if 0 < top_p < 1:
        order = np.argsort(scores)[::-1]
        sorted_scores = scores[order]
        sorted_probs = _softmax(sorted_scores)
        cumulative = np.cumsum(sorted_probs)
        remove = cumulative > float(top_p)
        if remove.size > 1:
            remove[1:] = remove[:-1].copy()
        if remove.size > 0:
            remove[0] = False
        scores[order[remove]] = float("-inf")
    probabilities = _softmax(scores)
    r = float(rng.random())
    cdf = np.cumsum(probabilities)
    idx = int(np.searchsorted(cdf, r, side="left"))
    if idx < probabilities.shape[0]:
        return idx
    return _argmax(scores)


def _sample_assistant_text_token(
    text_logits: np.ndarray,
    manifest: dict[str, Any],
    generation_defaults: dict[str, Any],
    rng: np.random.Generator,
) -> int:
    candidate_ids = np.asarray(
        [
            int(manifest["tts_config"]["audio_assistant_slot_token_id"]),
            int(manifest["tts_config"]["audio_end_token_id"]),
        ],
        dtype=np.int32,
    )
    candidate_scores = text_logits[candidate_ids]
    sampled_index = _sample_from_scores(
        candidate_scores,
        do_sample=bool(generation_defaults["do_sample"]),
        temperature=float(generation_defaults["text_temperature"]),
        top_k=min(int(generation_defaults["text_top_k"]), int(candidate_scores.shape[0])),
        top_p=float(generation_defaults["text_top_p"]),
        rng=rng,
    )
    return int(candidate_ids[sampled_index])


def _sample_audio_token(
    audio_logits: np.ndarray,
    previous_token_ids: list[int],
    previous_token_set: set[int],
    generation_defaults: dict[str, Any],
    rng: np.random.Generator,
) -> int:
    repetition_penalty = float(generation_defaults["audio_repetition_penalty"])
    if not bool(generation_defaults["do_sample"]):
        return _argmax_with_repetition_penalty(audio_logits, previous_token_set, repetition_penalty)
    penalized_scores = _apply_repetition_penalty(audio_logits, previous_token_ids, repetition_penalty)
    return _sample_from_scores(
        penalized_scores,
        do_sample=True,
        temperature=float(generation_defaults["audio_temperature"]),
        top_k=int(generation_defaults["audio_top_k"]),
        top_p=float(generation_defaults["audio_top_p"]),
        rng=rng,
    )


def resolve_stream_decode_frame_budget(
    emitted_samples_total: int,
    sample_rate: int,
    first_audio_emitted_at_seconds: float | None,
) -> int:
    """Adaptive streaming frame batching: decode 1 frame immediately for low TTFA,
    then batch up to 8 frames once playback buffer leads real time."""
    if not first_audio_emitted_at_seconds or sample_rate <= 0:
        return 1
    elapsed = max(0.0, time.perf_counter() - first_audio_emitted_at_seconds)
    lead = (emitted_samples_total / float(sample_rate)) - elapsed
    if lead < 0.20:
        return 1
    if lead < 0.55:
        return 2
    if lead < 1.10:
        return 4
    return 8


@dataclass
class CodecStreamingDecodeSession:
    codec_meta: dict[str, Any]
    session: Any

    def __post_init__(self) -> None:
        streaming_cfg = self.codec_meta.get("streaming_decode", {})
        self.transformer_specs = list(streaming_cfg.get("transformer_offsets", []))
        self.attention_specs = list(streaming_cfg.get("attention_caches", []))
        self.state_feeds: dict[str, np.ndarray] = {}
        self._output_names = [output.name for output in self.session.get_outputs()]
        self.reset()

    def reset(self) -> None:
        self.state_feeds = {}
        for spec in self.transformer_specs:
            self.state_feeds[str(spec["input_name"])] = np.zeros(tuple(spec["shape"]), dtype=np.int32)
        for spec in self.attention_specs:
            self.state_feeds[str(spec["offset_input_name"])] = np.zeros(
                tuple(spec["offset_shape"]), dtype=np.int32
            )
            self.state_feeds[str(spec["cached_keys_input_name"])] = np.zeros(
                tuple(spec["cache_shape"]), dtype=np.float32
            )
            self.state_feeds[str(spec["cached_values_input_name"])] = np.zeros(
                tuple(spec["cache_shape"]), dtype=np.float32
            )
            self.state_feeds[str(spec["cached_positions_input_name"])] = np.full(
                tuple(spec["positions_shape"]), -1, dtype=np.int32
            )

    def run_frames(self, frame_rows: list[list[int]]) -> tuple[np.ndarray, int] | None:
        if not frame_rows:
            return None
        num_quantizers = int(self.codec_meta["codec_config"]["num_quantizers"])
        frame_count = len(frame_rows)
        audio_codes = np.zeros((1, frame_count, num_quantizers), dtype=np.int32)
        for frame_index, frame_row in enumerate(frame_rows):
            limit = min(num_quantizers, len(frame_row))
            if limit > 0:
                audio_codes[0, frame_index, :limit] = frame_row[:limit]
        feeds: dict[str, np.ndarray] = {
            "audio_codes": audio_codes,
            "audio_code_lengths": np.asarray([frame_count], dtype=np.int32),
        }
        feeds.update(self.state_feeds)
        outputs = self.session.run(None, feeds)
        named_outputs = dict(zip(self._output_names, outputs, strict=True))
        for spec in self.transformer_specs:
            self.state_feeds[str(spec["input_name"])] = named_outputs[str(spec["output_name"])]
        for spec in self.attention_specs:
            self.state_feeds[str(spec["offset_input_name"])] = named_outputs[str(spec["offset_output_name"])]
            self.state_feeds[str(spec["cached_keys_input_name"])] = named_outputs[str(spec["cached_keys_output_name"])]
            self.state_feeds[str(spec["cached_values_input_name"])] = named_outputs[
                str(spec["cached_values_output_name"])
            ]
            self.state_feeds[str(spec["cached_positions_input_name"])] = named_outputs[
                str(spec["cached_positions_output_name"])
            ]
        return (
            named_outputs["audio"],
            int(named_outputs["audio_lengths"].reshape(-1)[0]),
        )


class MossOnnxRuntime:
    """Lean, spin-tuned ONNX Runtime inference engine for MOSS-TTS-Nano."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        thread_count: int = 2,
        allow_spinning: bool = False,
        max_new_frames: int | None = None,
        sample_mode: str = SAMPLE_MODE_FIXED,
        execution_provider: str = EXECUTION_PROVIDER_CPU,
        seed: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.thread_count = max(1, int(thread_count))
        self.allow_spinning = bool(allow_spinning)
        self.execution_provider = normalize_execution_provider(execution_provider)
        self.ort_providers = _resolve_ort_providers(self.execution_provider)

        self.manifest_path = self._resolve_manifest_path(self.model_dir)
        self.manifest_dir = self.manifest_path.parent
        self.manifest: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))

        if max_new_frames is not None:
            self.manifest["generation_defaults"]["max_new_frames"] = max(1, int(max_new_frames))

        normalized_mode = normalize_sample_mode(sample_mode, raw_do_sample=(sample_mode != SAMPLE_MODE_GREEDY))
        self.manifest["generation_defaults"]["sample_mode"] = normalized_mode
        self.manifest["generation_defaults"]["do_sample"] = normalized_mode != SAMPLE_MODE_GREEDY

        self.tts_meta_path = self.resolve_manifest_relative_path(self.manifest["model_files"]["tts_meta"])
        self.codec_meta_path = self.resolve_manifest_relative_path(self.manifest["model_files"]["codec_meta"])
        self.tts_meta: dict[str, Any] = json.loads(self.tts_meta_path.read_text(encoding="utf-8"))
        self.codec_meta: dict[str, Any] = json.loads(self.codec_meta_path.read_text(encoding="utf-8"))

        self.rng = np.random.default_rng(seed)
        self.sessions = self._create_lean_sessions()
        self.codec_streaming_session = CodecStreamingDecodeSession(
            codec_meta=self.codec_meta,
            session=self.sessions["codec_decode_step"],
        )

    @property
    def sample_rate(self) -> int:
        return int(self.codec_meta["codec_config"]["sample_rate"])

    @property
    def channels(self) -> int:
        return int(self.codec_meta["codec_config"]["channels"])

    @property
    def num_quantizers(self) -> int:
        return int(self.codec_meta["codec_config"]["num_quantizers"])

    @property
    def tokenizer_path(self) -> Path:
        rel = str(self.manifest["model_files"].get("tokenizer_model", "tokenizer.model"))
        return self.resolve_manifest_relative_path(rel)

    @property
    def codec_encoder_path(self) -> Path:
        return self.codec_meta_path.parent / self.codec_meta["files"]["encode"]

    @staticmethod
    def _resolve_manifest_path(model_dir: Path) -> Path:
        tried: list[Path] = []
        for rel in MANIFEST_CANDIDATE_RELATIVE_PATHS:
            candidate = (model_dir / rel).resolve()
            tried.append(candidate)
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            "browser_poc_manifest.json not found. Tried: " + ", ".join(str(p) for p in tried)
        )

    def resolve_manifest_relative_path(self, relative_path: str | Path) -> Path:
        relative = Path(relative_path)
        resolved = (self.manifest_dir / relative).resolve()
        if resolved.exists():
            return resolved
        relative_text = str(relative).replace("\\", "/")
        for legacy_name, canonical_name in MODEL_DIR_ALIAS_MAP.items():
            if f"/{legacy_name}/" in f"/{relative_text}/":
                rewritten = (self.manifest_dir / Path(relative_text.replace(legacy_name, canonical_name))).resolve()
                if rewritten.exists():
                    return rewritten
        return resolved

    def _create_session(self, path_value: Path) -> Any:
        ort = _import_ort()
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = self.thread_count
        options.inter_op_num_threads = 1
        if not self.allow_spinning:
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        session = ort.InferenceSession(str(path_value), sess_options=options, providers=self.ort_providers)
        if self.execution_provider == EXECUTION_PROVIDER_CUDA and "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError(
                f"CUDAExecutionProvider requested for {path_value}, got {session.get_providers()}"
            )
        return session

    def _create_lean_sessions(self) -> dict[str, Any]:
        """Load only the ONNX graphs actually needed for streaming CPU synthesis."""
        tts_dir = self.tts_meta_path.parent
        codec_dir = self.codec_meta_path.parent
        tts_files = self.tts_meta["files"]
        sample_mode = self.manifest["generation_defaults"]["sample_mode"]

        sessions: dict[str, ort.InferenceSession] = {
            "prefill": self._create_session(tts_dir / tts_files["prefill"]),
            "decode": self._create_session(tts_dir / tts_files["decode_step"]),
            "codec_decode_step": self._create_session(codec_dir / self.codec_meta["files"]["decode_step"]),
        }

        if sample_mode == SAMPLE_MODE_FIXED and tts_files.get("local_fixed_sampled_frame"):
            sessions["local_fixed_sampled_frame"] = self._create_session(
                tts_dir / tts_files["local_fixed_sampled_frame"]
            )
        elif sample_mode == SAMPLE_MODE_GREEDY and tts_files.get("local_greedy_frame"):
            sessions["local_greedy_frame"] = self._create_session(tts_dir / tts_files["local_greedy_frame"])
        elif tts_files.get("local_cached_step"):
            sessions["local_cached_step"] = self._create_session(tts_dir / tts_files["local_cached_step"])
        else:
            sessions["local_decoder"] = self._create_session(tts_dir / tts_files["local_decoder"])

        return sessions

    def list_builtin_voices(self) -> list[dict[str, Any]]:
        return list(self.manifest.get("builtin_voices", []))

    @contextlib.contextmanager
    def transient_encoder(self) -> Iterator[Callable[[np.ndarray], list[list[int]]]]:
        """Temporarily load codec_encode ONNX graph to encode reference WAV(s), then release RAM."""
        encoder_path = self.codec_encoder_path
        if not encoder_path.is_file():
            raise FileNotFoundError(
                f"Codec encoder model not found for custom voice cloning: {encoder_path}"
            )
        LOGGER.info("Loading transient codec encoder for custom voice cloning: %s", encoder_path.name)
        session = self._create_session(encoder_path)
        output_names = [output.name for output in session.get_outputs()]
        num_quantizers = self.num_quantizers

        def _encode(waveform: np.ndarray) -> list[list[int]]:
            waveform_f32 = np.ascontiguousarray(waveform, dtype=np.float32)
            waveform_length = int(waveform_f32.shape[-1])
            outputs = session.run(
                None,
                {
                    "waveform": waveform_f32,
                    "input_lengths": np.asarray([waveform_length], dtype=np.int32),
                },
            )
            named = dict(zip(output_names, outputs, strict=True))
            audio_codes = np.asarray(named["audio_codes"], dtype=np.int32)
            code_length = int(np.asarray(named["audio_code_lengths"]).reshape(-1)[0])
            return [
                [int(audio_codes[0, frame_idx, q]) for q in range(num_quantizers)]
                for frame_idx in range(code_length)
            ]

        try:
            yield _encode
        finally:
            del session
            gc.collect()
            LOGGER.info("Released transient codec encoder session")

    def build_text_rows(self, token_ids: list[int]) -> list[list[int]]:
        n_vq = int(self.manifest["tts_config"]["n_vq"])
        pad_id = int(self.manifest["tts_config"]["audio_pad_token_id"])
        row_width = n_vq + 1
        rows: list[list[int]] = []
        for token_id in token_ids:
            row = [pad_id] * row_width
            row[0] = int(token_id)
            rows.append(row)
        return rows

    def build_audio_prefix_rows(
        self,
        prompt_audio_codes: list[list[int]],
        slot_token_id: int | None = None,
    ) -> list[list[int]]:
        n_vq = int(self.manifest["tts_config"]["n_vq"])
        pad_id = int(self.manifest["tts_config"]["audio_pad_token_id"])
        row_width = n_vq + 1
        resolved_slot = int(
            self.manifest["tts_config"]["audio_user_slot_token_id"]
            if slot_token_id is None
            else slot_token_id
        )
        rows: list[list[int]] = []
        for code_row in prompt_audio_codes:
            row = [pad_id] * row_width
            row[0] = resolved_slot
            for idx in range(min(len(code_row), n_vq)):
                row[idx + 1] = int(code_row[idx])
            rows.append(row)
        return rows

    def build_voice_clone_request_rows(
        self,
        prompt_audio_codes: list[list[int]],
        text_token_ids: list[int],
    ) -> dict[str, list[list[int]]]:
        tts_cfg = self.manifest["tts_config"]
        tpl = self.manifest["prompt_templates"]
        prefix_ids = [
            *tpl["user_prompt_prefix_token_ids"],
            int(tts_cfg["audio_start_token_id"]),
        ]
        suffix_ids = [
            int(tts_cfg["audio_end_token_id"]),
            *tpl["user_prompt_after_reference_token_ids"],
            *text_token_ids,
            *tpl["assistant_prompt_prefix_token_ids"],
            int(tts_cfg["audio_start_token_id"]),
        ]
        rows = [
            *self.build_text_rows(prefix_ids),
            *self.build_audio_prefix_rows(prompt_audio_codes),
            *self.build_text_rows(suffix_ids),
        ]
        return {
            "inputIds": rows,
            "attentionMask": [[1 for _ in rows]],
        }

    def _run_local_step(
        self,
        global_hidden: np.ndarray,
        previous_tokens_by_channel: list[list[int]],
        previous_token_sets_by_channel: list[set[int]],
    ) -> tuple[bool, list[int]]:
        generation_defaults = self.manifest["generation_defaults"]
        n_vq = int(self.manifest["tts_config"]["n_vq"])
        audio_codebook_size = int(self.tts_meta["model_config"]["audio_codebook_sizes"][0])

        if "local_fixed_sampled_frame" in self.sessions and generation_defaults["sample_mode"] == SAMPLE_MODE_FIXED:
            mask = np.zeros((1, n_vq, audio_codebook_size), dtype=np.int32)
            for ch, token_ids in enumerate(previous_token_sets_by_channel):
                for tok in token_ids:
                    if 0 <= tok < audio_codebook_size:
                        mask[0, ch, tok] = 1
            assistant_u = np.asarray([min(0.99999994, max(0.0, float(self.rng.random())))], dtype=np.float32)
            audio_u = np.asarray(
                [[min(0.99999994, max(0.0, float(self.rng.random()))) for _ in range(n_vq)]],
                dtype=np.float32,
            )
            sess = self.sessions["local_fixed_sampled_frame"]
            outputs = sess.run(
                None,
                {
                    "global_hidden": global_hidden.astype(np.float32, copy=False),
                    "repetition_seen_mask": mask,
                    "assistant_random_u": assistant_u,
                    "audio_random_u": audio_u,
                },
            )
            named = dict(zip([o.name for o in sess.get_outputs()], outputs, strict=True))
            should_continue = bool(int(np.asarray(named["should_continue"]).reshape(-1)[0]))
            frame = np.asarray(named["frame_token_ids"]).reshape(-1).astype(np.int32, copy=False).tolist()
            return should_continue, [int(x) for x in frame]

        if "local_greedy_frame" in self.sessions and not bool(generation_defaults["do_sample"]):
            mask = np.zeros((1, n_vq, audio_codebook_size), dtype=np.int32)
            for ch, token_ids in enumerate(previous_token_sets_by_channel):
                for tok in token_ids:
                    if 0 <= tok < audio_codebook_size:
                        mask[0, ch, tok] = 1
            sess = self.sessions["local_greedy_frame"]
            outputs = sess.run(
                None,
                {
                    "global_hidden": global_hidden.astype(np.float32, copy=False),
                    "repetition_seen_mask": mask,
                    "repetition_penalty": np.asarray(
                        [float(generation_defaults["audio_repetition_penalty"])], dtype=np.float32
                    ),
                },
            )
            named = dict(zip([o.name for o in sess.get_outputs()], outputs, strict=True))
            should_continue = bool(int(np.asarray(named["should_continue"]).reshape(-1)[0]))
            frame = np.asarray(named["frame_token_ids"]).reshape(-1).astype(np.int32, copy=False).tolist()
            return should_continue, [int(x) for x in frame]

        if "local_cached_step" in self.sessions:
            return self._run_local_cached_frame(
                global_hidden,
                previous_tokens_by_channel,
                previous_token_sets_by_channel,
            )

        return self._run_local_decoder_frame(
            global_hidden,
            previous_tokens_by_channel,
            previous_token_sets_by_channel,
        )

    def _run_local_cached_frame(
        self,
        global_hidden: np.ndarray,
        previous_tokens_by_channel: list[list[int]],
        previous_token_sets_by_channel: list[set[int]],
    ) -> tuple[bool, list[int]]:
        generation_defaults = self.manifest["generation_defaults"]
        n_vq = int(self.manifest["tts_config"]["n_vq"])
        sess = self.sessions["local_cached_step"]
        out_names = [o.name for o in sess.get_outputs()]
        local_layers = int(self.tts_meta["model_config"]["local_layers"])
        local_heads = int(self.tts_meta["model_config"]["local_heads"])
        local_head_dim = int(self.tts_meta["model_config"]["local_head_dim"])
        local_past = {
            name: np.zeros((1, 0, local_heads, local_head_dim), dtype=np.float32)
            for layer_index in range(local_layers)
            for name in (f"local_past_key_{layer_index}", f"local_past_value_{layer_index}")
        }

        def _step(
            *,
            text_token_id: int,
            audio_token_id: int,
            channel_index: int,
            step_type: int,
            past_len: int,
            past: dict[str, np.ndarray],
        ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
            outputs = sess.run(
                None,
                {
                    "global_hidden": global_hidden.astype(np.float32, copy=False),
                    "text_token_id": np.asarray([int(text_token_id)], dtype=np.int32),
                    "audio_token_id": np.asarray([int(audio_token_id)], dtype=np.int32),
                    "channel_index": np.asarray([int(channel_index)], dtype=np.int32),
                    "step_type": np.asarray([int(step_type)], dtype=np.int32),
                    "past_valid_lengths": np.asarray([int(past_len)], dtype=np.int32),
                    **past,
                },
            )
            named = dict(zip(out_names, outputs, strict=True))
            next_past = {
                name.replace("local_present_", "local_past_"): named[name]
                for name in self.tts_meta["onnx"]["local_cached_output_names"][2:]
            }
            return named["text_logits"].reshape(-1), named["audio_logits"], next_past

        text_logits, _, local_past = _step(
            text_token_id=0,
            audio_token_id=0,
            channel_index=0,
            step_type=0,
            past_len=0,
            past=local_past,
        )
        next_text_token = _sample_assistant_text_token(text_logits, self.manifest, generation_defaults, self.rng)
        if next_text_token != int(self.manifest["tts_config"]["audio_assistant_slot_token_id"]):
            return False, []

        _, audio_logits, local_past = _step(
            text_token_id=next_text_token,
            audio_token_id=0,
            channel_index=0,
            step_type=1,
            past_len=1,
            past=local_past,
        )
        per_channel = int(audio_logits.shape[-1])
        flat_logits = audio_logits.reshape(-1)
        ch0 = flat_logits[0:per_channel].astype(np.float32, copy=False)
        tok0 = _sample_audio_token(
            ch0,
            previous_tokens_by_channel[0],
            previous_token_sets_by_channel[0],
            generation_defaults,
            self.rng,
        )
        frame = [tok0]
        prev_tok = tok0
        past_len = 2
        for ch_idx in range(1, n_vq):
            _, audio_logits, local_past = _step(
                text_token_id=0,
                audio_token_id=prev_tok,
                channel_index=ch_idx - 1,
                step_type=2,
                past_len=past_len,
                past=local_past,
            )
            past_len += 1
            flat_logits = audio_logits.reshape(-1)
            ch_logits = flat_logits[ch_idx * per_channel : (ch_idx + 1) * per_channel].astype(
                np.float32, copy=False
            )
            tok = _sample_audio_token(
                ch_logits,
                previous_tokens_by_channel[ch_idx],
                previous_token_sets_by_channel[ch_idx],
                generation_defaults,
                self.rng,
            )
            frame.append(tok)
            prev_tok = tok
        return True, frame

    def _run_local_decoder_frame(
        self,
        global_hidden: np.ndarray,
        previous_tokens_by_channel: list[list[int]],
        previous_token_sets_by_channel: list[set[int]],
    ) -> tuple[bool, list[int]]:
        generation_defaults = self.manifest["generation_defaults"]
        n_vq = int(self.manifest["tts_config"]["n_vq"])
        audio_pad = int(self.manifest["tts_config"]["audio_pad_token_id"])
        sess = self.sessions["local_decoder"]
        out_names = [o.name for o in sess.get_outputs()]

        def _call(text_token_id: int, prefix: list[int]) -> tuple[np.ndarray, np.ndarray]:
            padded = np.full((1, n_vq - 1), audio_pad, dtype=np.int32)
            for idx, val in enumerate(prefix[: n_vq - 1]):
                padded[0, idx] = int(val)
            outputs = sess.run(
                None,
                {
                    "global_hidden": global_hidden.astype(np.float32, copy=False),
                    "text_token_id": np.asarray([int(text_token_id)], dtype=np.int32),
                    "audio_prefix_token_ids": padded,
                },
            )
            named = dict(zip(out_names, outputs, strict=True))
            return named["text_logits"].reshape(-1), named["audio_logits"]

        text_logits, _ = _call(0, [])
        next_text_token = _sample_assistant_text_token(text_logits, self.manifest, generation_defaults, self.rng)
        if next_text_token != int(self.manifest["tts_config"]["audio_assistant_slot_token_id"]):
            return False, []

        frame: list[int] = []
        for ch_idx in range(n_vq):
            _, audio_logits = _call(next_text_token, frame)
            per_channel = int(audio_logits.shape[-1])
            flat = audio_logits.reshape(-1)
            ch_logits = flat[ch_idx * per_channel : (ch_idx + 1) * per_channel].astype(np.float32, copy=False)
            tok = _sample_audio_token(
                ch_logits,
                previous_tokens_by_channel[ch_idx],
                previous_token_sets_by_channel[ch_idx],
                generation_defaults,
                self.rng,
            )
            frame.append(tok)
        return True, frame

    def warmup(self) -> None:
        """Warm up loaded lean ONNX sessions to prime CPU caches before first live request."""
        voices = self.list_builtin_voices()
        if not voices:
            return
        voice = voices[0]
        text_samples = self.manifest.get("text_samples") or []
        token_ids = list(text_samples[0]["text_token_ids"][:4]) if text_samples else [1, 2]
        request_rows = self.build_voice_clone_request_rows(voice["prompt_audio_codes"][:8], token_ids)

        prefill_ids = np.asarray([request_rows["inputIds"]], dtype=np.int32)
        prefill_mask = np.asarray(request_rows["attentionMask"], dtype=np.int32)
        prefill_sess = self.sessions["prefill"]
        outputs = prefill_sess.run(None, {"input_ids": prefill_ids, "attention_mask": prefill_mask})
        named = dict(zip([o.name for o in prefill_sess.get_outputs()], outputs, strict=True))
        global_hidden = _extract_last_hidden(named["global_hidden"])

        n_vq = int(self.manifest["tts_config"]["n_vq"])
        self._run_local_step(
            global_hidden,
            previous_tokens_by_channel=[[] for _ in range(n_vq)],
            previous_token_sets_by_channel=[set() for _ in range(n_vq)],
        )
        self.codec_streaming_session.reset()
        self.codec_streaming_session.run_frames([[0] * n_vq])
        self.codec_streaming_session.reset()

    def stream_synthesize_chunk(
        self,
        prompt_audio_codes: list[list[int]],
        text_token_ids: list[int],
        *,
        cancel_event: threading.Event | None = None,
        max_frames: int | None = None,
        trailing_silence_stop_seconds: float = 1.2,
    ) -> Iterator[np.ndarray]:
        """Generate and yield channel-major float32 (channels, samples) audio chunks in real time.

        Includes general EOS runaway protection: once speech has been emitted, if consecutive
        near-silent audio persists beyond ``trailing_silence_stop_seconds``, generation halts
        cleanly before the autoregressive LM can drift into hallucinations.
        """
        if not text_token_ids:
            return

        request_rows = self.build_voice_clone_request_rows(prompt_audio_codes, text_token_ids)
        prefill_ids = np.asarray([request_rows["inputIds"]], dtype=np.int32)
        prefill_mask = np.asarray(request_rows["attentionMask"], dtype=np.int32)

        prefill_sess = self.sessions["prefill"]
        prefill_out_names = [o.name for o in prefill_sess.get_outputs()]
        outputs = prefill_sess.run(None, {"input_ids": prefill_ids, "attention_mask": prefill_mask})
        named_outputs = dict(zip(prefill_out_names, outputs, strict=True))
        global_hidden = _extract_last_hidden(named_outputs["global_hidden"])
        past_valid_length = int(np.sum(prefill_mask[0]))
        past_by_name = {
            output_name.replace("present_", "past_"): named_outputs[output_name]
            for output_name in self.tts_meta["onnx"]["prefill_output_names"][1:]
        }

        generation_defaults = self.manifest["generation_defaults"]
        configured_max = int(generation_defaults["max_new_frames"])
        max_new_frames = (
            min(configured_max, max(1, int(max_frames)))
            if max_frames is not None
            else configured_max
        )
        n_vq = int(self.manifest["tts_config"]["n_vq"])
        row_width = n_vq + 1
        audio_pad_id = int(self.manifest["tts_config"]["audio_pad_token_id"])
        assistant_slot_id = int(self.manifest["tts_config"]["audio_assistant_slot_token_id"])

        decode_sess = self.sessions["decode"]
        decode_out_names = [o.name for o in decode_sess.get_outputs()]
        decode_past_input_names = self.tts_meta["onnx"]["decode_input_names"][2:]
        decode_present_output_names = self.tts_meta["onnx"]["decode_output_names"][1:]

        previous_tokens_by_channel: list[list[int]] = [[] for _ in range(n_vq)]
        previous_token_sets_by_channel: list[set[int]] = [set() for _ in range(n_vq)]
        pending_decode_frames: list[list[int]] = []
        emitted_samples_total = 0
        first_audio_emitted_at: float | None = None
        sample_rate = self.sample_rate

        # Trailing silence guard state (preserves natural pauses, cuts missed-EOS silence/hallucination)
        speech_seen = False
        trailing_silence_s = 0.0
        held_silence_chunks: list[np.ndarray] = []
        silence_rms_threshold = 0.008
        speech_rms_threshold = 0.015
        holdback_after_s = 0.28
        stopped_by_silence = False

        self.codec_streaming_session.reset()

        def _flush_pending(force: bool) -> np.ndarray | None:
            nonlocal emitted_samples_total, first_audio_emitted_at
            pending_count = len(pending_decode_frames)
            if pending_count <= 0:
                return None
            budget = resolve_stream_decode_frame_budget(
                emitted_samples_total,
                sample_rate,
                first_audio_emitted_at,
            )
            if not force and pending_count < max(1, budget):
                return None
            take = pending_count if force else min(pending_count, max(1, budget))
            frame_chunk = pending_decode_frames[:take]
            del pending_decode_frames[:take]
            decoded = self.codec_streaming_session.run_frames(frame_chunk)
            if decoded is None:
                return None
            audio, audio_length = decoded
            if audio_length <= 0:
                return None
            if first_audio_emitted_at is None:
                first_audio_emitted_at = time.perf_counter()
            emitted_samples_total += audio_length
            return np.ascontiguousarray(audio[0, :, :audio_length], dtype=np.float32)

        def _filter_chunk_for_silence(chunk: np.ndarray) -> tuple[list[np.ndarray], bool]:
            """Return (chunks_to_emit, should_stop_early)."""
            nonlocal speech_seen, trailing_silence_s
            if trailing_silence_stop_seconds <= 0 or chunk.shape[1] == 0:
                return [chunk], False

            chunk_rms = float(np.sqrt(np.mean(chunk * chunk)))
            chunk_dur = chunk.shape[1] / float(sample_rate)

            if chunk_rms >= speech_rms_threshold:
                speech_seen = True
                trailing_silence_s = 0.0
                if held_silence_chunks:
                    to_emit = [*held_silence_chunks, chunk]
                    held_silence_chunks.clear()
                    return to_emit, False
                return [chunk], False

            if not speech_seen:
                return [chunk], False

            if chunk_rms < silence_rms_threshold:
                trailing_silence_s += chunk_dur
                if trailing_silence_s >= trailing_silence_stop_seconds:
                    held_silence_chunks.clear()
                    LOGGER.info(
                        "Early-stopping TTS chunk after %.2fs trailing silence (missed-EOS guard)",
                        trailing_silence_s,
                    )
                    return [], True
                if trailing_silence_s > holdback_after_s:
                    held_silence_chunks.append(chunk)
                    return [], False
                return [chunk], False

            # Mid-level soft tail/breath sound: reset silence counter and release any brief holdback
            trailing_silence_s = 0.0
            if held_silence_chunks:
                to_emit = [*held_silence_chunks, chunk]
                held_silence_chunks.clear()
                return to_emit, False
            return [chunk], False

        try:
            for _step_index in range(max_new_frames):
                if cancel_event is not None and cancel_event.is_set():
                    LOGGER.info("TTS generation cancelled mid-stream")
                    return

                should_continue, frame = self._run_local_step(
                    global_hidden,
                    previous_tokens_by_channel,
                    previous_token_sets_by_channel,
                )
                if not should_continue:
                    break

                for ch_idx, sampled_token in enumerate(frame):
                    previous_tokens_by_channel[ch_idx].append(sampled_token)
                    previous_token_sets_by_channel[ch_idx].add(sampled_token)

                pending_decode_frames.append(frame)
                chunk = _flush_pending(force=False)
                if chunk is not None:
                    to_emit, stop_early = _filter_chunk_for_silence(chunk)
                    for ready_chunk in to_emit:
                        yield ready_chunk
                    if stop_early:
                        stopped_by_silence = True
                        break

                next_row = np.full((1, 1, row_width), audio_pad_id, dtype=np.int32)
                next_row[0, 0, 0] = assistant_slot_id
                for idx, tok in enumerate(frame):
                    next_row[0, 0, idx + 1] = int(tok)

                decode_feeds: dict[str, np.ndarray] = {
                    "input_ids": next_row,
                    "past_valid_lengths": np.asarray([past_valid_length], dtype=np.int32),
                }
                for input_name in decode_past_input_names:
                    decode_feeds[input_name] = past_by_name[input_name]

                decode_outputs = decode_sess.run(None, decode_feeds)
                named_decode = dict(zip(decode_out_names, decode_outputs, strict=True))
                global_hidden = _extract_last_hidden(named_decode["global_hidden"])
                past_valid_length += 1
                past_by_name = {
                    output_name.replace("present_", "past_"): named_decode[output_name]
                    for output_name in decode_present_output_names
                }

            if not stopped_by_silence and (cancel_event is None or not cancel_event.is_set()):
                tail = _flush_pending(force=True)
                if tail is not None:
                    to_emit, _ = _filter_chunk_for_silence(tail)
                    for ready_chunk in to_emit:
                        yield ready_chunk
        finally:
            self.codec_streaming_session.reset()
