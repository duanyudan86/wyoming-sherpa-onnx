"""Torch-free, pure-NumPy WAV loading, mono downmixing, peak protection, and streaming resampling."""

from __future__ import annotations

import logging
import struct
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger("wyoming-moss-tts")

_MIN_REFERENCE_SECONDS = 0.3


def _design_lowpass_fir(numtaps: int, normalized_cutoff: float) -> np.ndarray:
    """Design a linear-phase Hann-windowed lowpass FIR kernel (cutoff in (0, 1), Nyquist=1)."""
    taps = int(numtaps) | 1
    fc = min(0.98, max(0.01, float(normalized_cutoff)))
    m = (taps - 1) / 2.0
    n = np.arange(taps, dtype=np.float64) - m
    # np.sinc(x) = sin(pi * x) / (pi * x)
    h = fc * np.sinc(fc * n) * np.hanning(taps)
    total = float(np.sum(h))
    if total != 0.0:
        h /= total
    return h


def _read_wav_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read PCM (8/16/24/32-bit) or IEEE float (32/64-bit) WAV into (channels, samples) float32.

    Avoids external native dependencies such as libsndfile, scipy, or torchaudio.
    """
    raw = wav_path.read_bytes()
    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Unsupported or corrupt WAV file (missing RIFF/WAVE header): {wav_path}")

    offset = 12
    audio_format: int | None = None
    num_channels: int | None = None
    sample_rate: int | None = None
    bits_per_sample: int | None = None
    data_chunks: list[bytes] = []

    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", raw, offset + 4)[0]
        chunk_start = offset + 8
        chunk_end = min(len(raw), chunk_start + chunk_size)
        chunk_bytes = raw[chunk_start:chunk_end]

        if chunk_id == b"fmt " and len(chunk_bytes) >= 16:
            audio_format, num_channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", chunk_bytes, 0
            )
            # WAVE_FORMAT_EXTENSIBLE (0xFFFE): read real subformat GUID first 2 bytes
            if audio_format == 0xFFFE and len(chunk_bytes) >= 26:
                audio_format = struct.unpack_from("<H", chunk_bytes, 24)[0]
        elif chunk_id == b"data":
            data_chunks.append(chunk_bytes)

        offset = chunk_start + chunk_size + (chunk_size & 1)

    if (
        audio_format is None
        or num_channels is None
        or sample_rate is None
        or bits_per_sample is None
        or not data_chunks
    ):
        raise ValueError(f"Incomplete WAV file (missing fmt or data chunk): {wav_path}")
    if num_channels <= 0 or sample_rate <= 0:
        raise ValueError(f"Invalid WAV metadata (channels={num_channels}, rate={sample_rate}): {wav_path}")

    payload = b"".join(data_chunks)
    if audio_format == 1:  # PCM
        if bits_per_sample == 8:
            samples = (np.frombuffer(payload, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif bits_per_sample == 16:
            usable = (len(payload) // 2) * 2
            samples = np.frombuffer(payload[:usable], dtype="<i2").astype(np.float32) / 32768.0
        elif bits_per_sample == 24:
            usable = (len(payload) // 3) * 3
            raw_u8 = np.frombuffer(payload[:usable], dtype=np.uint8).reshape(-1, 3)
            signed = (
                raw_u8[:, 0].astype(np.int32)
                | (raw_u8[:, 1].astype(np.int32) << 8)
                | (raw_u8[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
            samples = signed.astype(np.float32) / 8388608.0
        elif bits_per_sample == 32:
            usable = (len(payload) // 4) * 4
            samples = np.frombuffer(payload[:usable], dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported PCM bit depth {bits_per_sample} in {wav_path}")
    elif audio_format == 3:  # IEEE float
        if bits_per_sample == 32:
            usable = (len(payload) // 4) * 4
            samples = np.frombuffer(payload[:usable], dtype="<f4").astype(np.float32)
        elif bits_per_sample == 64:
            usable = (len(payload) // 8) * 8
            samples = np.frombuffer(payload[:usable], dtype="<f8").astype(np.float32)
        else:
            raise ValueError(f"Unsupported IEEE float bit depth {bits_per_sample} in {wav_path}")
    else:
        raise ValueError(
            f"Unsupported WAV encoding format={audio_format} in {wav_path} "
            "(please provide uncompressed PCM or float WAV)"
        )

    total_frames = samples.size // num_channels
    if total_frames <= 0:
        raise ValueError(f"WAV file contains no audio frames: {wav_path}")

    channel_major = samples[: total_frames * num_channels].reshape(total_frames, num_channels).T
    return np.ascontiguousarray(channel_major, dtype=np.float32), int(sample_rate)


def resample_channel_major(
    waveform: np.ndarray,
    orig_rate: int,
    target_rate: int,
) -> np.ndarray:
    """Band-limited FFT resampling for offline (channels, samples) float32 waveforms."""
    if orig_rate == target_rate or waveform.shape[1] == 0:
        return np.ascontiguousarray(waveform, dtype=np.float32)

    orig_len = int(waveform.shape[1])
    target_len = max(1, int(round(orig_len * float(target_rate) / float(orig_rate))))
    if target_len == orig_len:
        return np.ascontiguousarray(waveform, dtype=np.float32)

    # Edge-reflect pad slightly to suppress periodic boundary ringing in FFT resampling
    pad = min(256, max(1, orig_len - 1))
    padded = np.pad(waveform.astype(np.float64, copy=False), ((0, 0), (pad, pad)), mode="reflect")
    padded_in_len = padded.shape[1]
    padded_out_len = max(1, int(round(padded_in_len * float(target_rate) / float(orig_rate))))

    spec = np.fft.rfft(padded, axis=1)
    out_bins = padded_out_len // 2 + 1
    out_spec = np.zeros((waveform.shape[0], out_bins), dtype=np.complex128)
    copy_bins = min(spec.shape[1], out_bins)
    out_spec[:, :copy_bins] = spec[:, :copy_bins]
    if padded_out_len % 2 == 0 and copy_bins == out_bins and padded_in_len < padded_out_len:
        out_spec[:, -1] *= 0.5
    elif padded_in_len % 2 == 0 and copy_bins == spec.shape[1] and padded_in_len < padded_out_len:
        out_spec[:, copy_bins - 1] *= 0.5

    scale = float(padded_out_len) / float(padded_in_len)
    resampled_padded = np.fft.irfft(out_spec, n=padded_out_len, axis=1) * scale

    pad_out = int(round(pad * float(target_rate) / float(orig_rate)))
    cropped = resampled_padded[:, pad_out : pad_out + target_len]
    return np.ascontiguousarray(cropped, dtype=np.float32)


def trim_edge_silence(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    rms_threshold: float = 0.008,
    pad_seconds: float = 0.08,
) -> np.ndarray:
    """Trim dead silence at the start and end of a reference clip while keeping a short margin."""
    if waveform.shape[1] == 0 or sample_rate <= 0:
        return waveform
    win = max(1, int(round(sample_rate * 0.02)))  # 20ms analysis window
    mono = np.mean(waveform, axis=0, dtype=np.float32)
    n_wins = mono.size // win
    if n_wins <= 2:
        return waveform
    framed = mono[: n_wins * win].reshape(n_wins, win)
    win_rms = np.sqrt(np.mean(framed * framed, axis=1))
    active = np.flatnonzero(win_rms >= rms_threshold)
    if active.size == 0:
        return waveform
    pad = int(round(sample_rate * pad_seconds))
    start = max(0, int(active[0]) * win - pad)
    end = min(waveform.shape[1], int(active[-1] + 1) * win + pad)
    if end - start < int(round(sample_rate * _MIN_REFERENCE_SECONDS)):
        return waveform
    return np.ascontiguousarray(waveform[:, start:end], dtype=np.float32)


def load_reference_audio_for_codec(
    wav_path: Path,
    *,
    target_sample_rate: int = 48000,
    target_channels: int = 2,
    max_seconds: float = 12.0,
) -> np.ndarray:
    """Load, trim dead edges, channel-adapt, resample, and bound a user reference WAV.

    Returns array of shape ``(1, target_channels, num_samples)`` in float32.
    """
    waveform, sample_rate = _read_wav_float32(wav_path)
    duration = waveform.shape[1] / float(sample_rate)
    if duration < _MIN_REFERENCE_SECONDS:
        raise ValueError(
            f"Reference WAV {wav_path} is too short ({duration:.2f}s < {_MIN_REFERENCE_SECONDS:.1f}s)"
        )

    waveform = trim_edge_silence(waveform, sample_rate)
    duration = waveform.shape[1] / float(sample_rate)

    if max_seconds > 0 and duration > max_seconds:
        max_samples = int(round(sample_rate * max_seconds))
        LOGGER.warning(
            "Reference WAV %s is %.2fs (> %.1fs limit); trimming to first %.1fs to keep latency low",
            wav_path.name,
            duration,
            max_seconds,
            max_seconds,
        )
        waveform = waveform[:, :max_samples]

    if sample_rate != target_sample_rate:
        waveform = resample_channel_major(waveform, sample_rate, target_sample_rate)

    cur_ch = int(waveform.shape[0])
    if cur_ch == target_channels:
        adapted = waveform
    elif cur_ch == 1 and target_channels > 1:
        adapted = np.repeat(waveform, target_channels, axis=0)
    elif cur_ch > 1 and target_channels == 1:
        adapted = np.mean(waveform, axis=0, keepdims=True, dtype=np.float32)
    elif cur_ch > target_channels:
        mono = np.mean(waveform, axis=0, keepdims=True, dtype=np.float32)
        adapted = np.repeat(mono, target_channels, axis=0)
    else:
        raise ValueError(f"Unsupported reference channel conversion: {cur_ch} -> {target_channels}")

    adapted = np.clip(adapted, -1.0, 1.0).astype(np.float32, copy=False)
    return np.ascontiguousarray(adapted[np.newaxis, :, :], dtype=np.float32)


def soft_limit_audio(audio: np.ndarray, threshold: float = 0.95) -> np.ndarray:
    """Soft-knee peak limiter preventing harsh int16 clipping while preserving loudness."""
    if audio.size == 0:
        return audio
    out = np.asarray(audio, dtype=np.float32)
    abs_x = np.abs(out)
    over = abs_x > threshold
    if not np.any(over):
        return out
    out = out.copy()
    headroom = max(1e-4, 1.0 - threshold)
    excess = (abs_x[over] - threshold) / headroom
    out[over] = np.sign(out[over]) * (threshold + headroom * np.tanh(excess))
    return np.clip(out, -1.0, 1.0)


class StreamingAudioConverter:
    """Stateful streaming converter from MOSS native 48 kHz stereo float32 to Wyoming PCM16.

    Uses pure-NumPy stateful FIR anti-aliasing + decimation/interpolation so streamed chunks
    have zero click/pop boundary artifacts without requiring scipy.
    """

    def __init__(
        self,
        *,
        input_sample_rate: int = 48000,
        output_sample_rate: int = 24000,
        output_channels: int = 1,
    ) -> None:
        if output_channels not in (1, 2):
            raise ValueError(f"output_channels must be 1 or 2, got {output_channels}")
        if input_sample_rate <= 0 or output_sample_rate <= 0:
            raise ValueError("Sample rates must be positive integers")

        self.input_sample_rate = int(input_sample_rate)
        self.output_sample_rate = int(output_sample_rate)
        self.output_channels = int(output_channels)

        self._decimation_factor: int | None = None
        self._fir_kernel: np.ndarray | None = None
        self._fir_tail: np.ndarray | None = None
        self._phase: int = 0
        self._frac_pos: float = 0.0
        self._last_filtered_sample: np.ndarray | None = None

        if self.output_sample_rate != self.input_sample_rate:
            ratio = float(self.output_sample_rate) / float(self.input_sample_rate)
            if self.input_sample_rate % self.output_sample_rate == 0:
                factor = self.input_sample_rate // self.output_sample_rate
                self._decimation_factor = factor
                numtaps = min(63, max(25, factor * 16 + 1)) | 1
                self._fir_kernel = _design_lowpass_fir(numtaps, 0.90 / float(factor))
            elif ratio < 1.0:
                # Non-integer downsampling (e.g. 48000 -> 22050): stateful anti-alias FIR + fractional interp
                self._fir_kernel = _design_lowpass_fir(49, 0.90 * ratio)
            self._reset_filter_state()

    def reset(self) -> None:
        self._phase = 0
        self._frac_pos = 0.0
        self._last_filtered_sample = None
        self._reset_filter_state()

    def _reset_filter_state(self) -> None:
        if self._fir_kernel is not None:
            overlap = len(self._fir_kernel) - 1
            self._fir_tail = np.zeros((self.output_channels, overlap), dtype=np.float64)
        else:
            self._fir_tail = None

    def _adapt_channels(self, channel_major: np.ndarray) -> np.ndarray:
        """Convert (in_ch, samples) -> (output_channels, samples) float32."""
        arr = np.asarray(channel_major, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        in_ch = int(arr.shape[0])
        if in_ch == self.output_channels:
            return arr
        if self.output_channels == 1:
            return np.mean(arr, axis=0, keepdims=True, dtype=np.float32)
        return np.repeat(arr, 2, axis=0)

    def _apply_stateful_fir(self, adapted: np.ndarray) -> np.ndarray:
        assert self._fir_kernel is not None and self._fir_tail is not None
        overlap = self._fir_tail.shape[1]
        padded = np.concatenate([self._fir_tail, adapted.astype(np.float64, copy=False)], axis=1)
        self._fir_tail = padded[:, -overlap:].copy()
        # Reverse kernel for causal FIR filtering (y[n] = sum_k h[k] x[n-k])
        kernel_rev = self._fir_kernel[::-1]
        filtered = np.empty((self.output_channels, adapted.shape[1]), dtype=np.float64)
        for ch in range(self.output_channels):
            filtered[ch] = np.convolve(padded[ch], kernel_rev, mode="valid")
        return filtered

    def _to_pcm16_bytes(self, channel_major: np.ndarray) -> bytes:
        if channel_major.shape[1] == 0:
            return b""
        limited = soft_limit_audio(channel_major)
        # Wyoming PCM is interleaved frames: (samples, channels)
        interleaved = np.ascontiguousarray(limited.T)
        pcm16 = np.round(interleaved * 32767.0).astype("<i2")
        return pcm16.tobytes()

    def process_chunk(self, channel_major_audio: np.ndarray) -> bytes:
        """Convert one streamed (in_ch, samples) float32 chunk into PCM16 bytes."""
        adapted = self._adapt_channels(channel_major_audio)
        if adapted.shape[1] == 0:
            return b""

        if self.output_sample_rate == self.input_sample_rate:
            return self._to_pcm16_bytes(adapted)

        if self._decimation_factor is not None and self._fir_kernel is not None:
            filtered = self._apply_stateful_fir(adapted)
            factor = self._decimation_factor
            start = (factor - self._phase) % factor
            decimated = filtered[:, start::factor].astype(np.float32, copy=False)
            self._phase = (self._phase + filtered.shape[1]) % factor
            return self._to_pcm16_bytes(decimated)

        # General streaming fractional rate conversion (e.g. 48000 -> 22050)
        source = (
            self._apply_stateful_fir(adapted)
            if self._fir_kernel is not None
            else adapted.astype(np.float64, copy=False)
        )
        if self._last_filtered_sample is not None:
            extended = np.concatenate([self._last_filtered_sample, source], axis=1)
            pos_offset = 1.0
        else:
            extended = source
            pos_offset = 0.0
        self._last_filtered_sample = source[:, -1:].copy()

        step = float(self.input_sample_rate) / float(self.output_sample_rate)
        n_in = source.shape[1]
        if self._frac_pos >= n_in:
            self._frac_pos -= n_in
            return b""

        positions = np.arange(self._frac_pos, float(n_in), step, dtype=np.float64)
        if positions.size == 0:
            return b""
        self._frac_pos = float(positions[-1] + step - n_in)

        shifted = positions + pos_offset
        idx0 = np.floor(shifted).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, extended.shape[1] - 1)
        frac = (shifted - idx0)[np.newaxis, :]
        out = ((1.0 - frac) * extended[:, idx0] + frac * extended[:, idx1]).astype(np.float32)
        return self._to_pcm16_bytes(out)

    def silence_bytes(self, duration_seconds: float) -> bytes:
        """Return PCM16 zero bytes for an inter-chunk pause."""
        num_frames = max(0, int(round(self.output_sample_rate * duration_seconds)))
        return bytes(num_frames * self.output_channels * 2)
