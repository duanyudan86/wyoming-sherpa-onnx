from __future__ import annotations

import asyncio
import contextlib
import math
import os
import struct
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from app.discovery import WyomingDiscovery
from app.protocol import read_message, write_message
from app.tts_audio import (
    StreamingAudioConverter,
    load_reference_audio_for_codec,
    soft_limit_audio,
    trim_edge_silence,
)
from app.tts_config import TtsAppConfig, parse_tts_args
from app.tts_downloader import (
    CODEC_DECODE_REQUIRED_FILES,
    CODEC_ENCODE_REQUIRED_FILES,
    TTS_CORE_REQUIRED_FILES,
    check_tts_model_exists,
    download_tts_model,
)
from app.tts_engine import MossTtsEngine, estimate_max_frames_for_text, scan_custom_voice_wavs
from app.tts_models import DEFAULT_TTS_MODEL_NAME, resolve_tts_model_spec
from app.tts_server import WyomingTtsServer
from app.tts_text import (
    StreamingSentenceSplitter,
    normalize_tts_text,
    split_text_for_synthesis,
)


def _write_pcm16_wav(path: Path, sample_rate: int, channels: int, duration_s: float, freq: float = 440.0) -> None:
    n_frames = int(round(sample_rate * duration_s))
    t = np.arange(n_frames, dtype=np.float32) / float(sample_rate)
    tone = 0.4 * np.sin(2.0 * math.pi * freq * t)
    if channels == 1:
        data = tone
    else:
        data = np.stack([tone, 0.5 * tone], axis=1).reshape(-1)
    pcm = np.round(data * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _write_float32_wav(path: Path, sample_rate: int, channels: int, duration_s: float) -> None:
    n_frames = int(round(sample_rate * duration_s))
    t = np.arange(n_frames, dtype=np.float32) / float(sample_rate)
    tone = (0.3 * np.sin(2.0 * math.pi * 330.0 * t)).astype("<f4")
    if channels > 1:
        tone = np.repeat(tone[:, None], channels, axis=1).reshape(-1)
    payload = tone.tobytes()
    byte_rate = sample_rate * channels * 4
    block_align = channels * 4
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, channels, sample_rate, byte_rate, block_align, 32)
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(riff + fmt_chunk + data_chunk)


class _FakeSpModel:
    def encode(self, text: str, out_type=int) -> list[int]:
        return [ord(ch) % 250 + 1 for ch in text]


class _FakeMossRuntime:
    def __init__(self, sample_rate: int = 48000, channels: int = 2, num_quantizers: int = 16) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.num_quantizers = num_quantizers
        self.encode_calls = 0
        self.encoder_active = False
        self.warmup_calls = 0
        self.stream_calls: list[tuple[int, int]] = []

    def list_builtin_voices(self) -> list[dict]:
        return [
            {"voice": "Junhao", "prompt_audio_codes": [[1] * self.num_quantizers for _ in range(10)]},
            {"voice": "Ava", "prompt_audio_codes": [[2] * self.num_quantizers for _ in range(12)]},
        ]

    def warmup(self) -> None:
        self.warmup_calls += 1

    @contextlib.contextmanager
    def transient_encoder(self):
        self.encoder_active = True

        def _encode(waveform: np.ndarray) -> list[list[int]]:
            self.encode_calls += 1
            frames = max(2, int(waveform.shape[-1] // 3840))
            return [[(i + q) % 1024 for q in range(self.num_quantizers)] for i in range(frames)]

        try:
            yield _encode
        finally:
            self.encoder_active = False

    def stream_synthesize_chunk(self, prompt_audio_codes, text_token_ids, *, cancel_event=None, max_frames=None, **_kwargs):
        self.stream_calls.append((len(prompt_audio_codes), len(text_token_ids)))
        # Yield 3 chunks of 3840 stereo samples each (80ms @ 48kHz = 240ms total)
        for chunk_idx in range(3):
            if cancel_event is not None and cancel_event.is_set():
                return
            t = np.arange(3840, dtype=np.float32) / float(self.sample_rate)
            left = 0.25 * np.sin(2.0 * math.pi * (440.0 + chunk_idx * 40.0) * t)
            right = 0.25 * np.sin(2.0 * math.pi * (440.0 + chunk_idx * 40.0) * t)
            yield np.stack([left, right], axis=0).astype(np.float32)


class TtsModelAndConfigTest(unittest.TestCase):
    def test_model_aliases(self) -> None:
        for alias in ("moss-tts-nano", "moss-tts-nano-onnx", "moss-tts-nano-100m-onnx", "MOSS_TTS"):
            spec = resolve_tts_model_spec(alias)
            self.assertIsNotNone(spec)
            assert spec is not None
            self.assertEqual(spec.canonical_name, DEFAULT_TTS_MODEL_NAME)
        self.assertIsNone(resolve_tts_model_spec("unknown-tts"))

    def test_parse_defaults_and_overrides(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = parse_tts_args([])
        self.assertEqual(cfg.port, 10200)
        self.assertEqual(cfg.output_sample_rate, 24000)
        self.assertEqual(cfg.output_channels, 1)
        self.assertFalse(cfg.allow_spinning)
        self.assertTrue(cfg.streaming_enabled)
        self.assertTrue(cfg.normalize_text)

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(os.environ, {}, clear=True):
                cfg2 = parse_tts_args(
                    [
                        "--port",
                        "10250",
                        "--model-dir",
                        tmpdir,
                        "--output-sample-rate",
                        "16000",
                        "--output-channels",
                        "2",
                        "--num-threads",
                        "4",
                        "--no-streaming",
                        "--no-normalize-text",
                    ]
                )
        self.assertEqual(cfg2.port, 10250)
        self.assertEqual(cfg2.model_dir, Path(tmpdir).resolve())
        self.assertEqual(cfg2.output_sample_rate, 16000)
        self.assertEqual(cfg2.output_channels, 2)
        self.assertEqual(cfg2.num_threads, 4)
        self.assertFalse(cfg2.streaming_enabled)
        self.assertFalse(cfg2.normalize_text)

    def test_invalid_sample_rate_rejected(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as ctx:
                parse_tts_args(["--output-sample-rate", "12345"])
        self.assertEqual(ctx.exception.code, 2)


class TtsDownloaderTest(unittest.TestCase):
    def test_check_tts_model_exists_and_encoder_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tts_dir = root / "MOSS-TTS-Nano-100M-ONNX"
            codec_dir = root / "MOSS-Audio-Tokenizer-Nano-ONNX"
            tts_dir.mkdir()
            codec_dir.mkdir()

            self.assertFalse(check_tts_model_exists(root, require_encoder=False))
            for rel in TTS_CORE_REQUIRED_FILES:
                (tts_dir / rel).write_bytes(b"ok")
            for rel in CODEC_DECODE_REQUIRED_FILES:
                (codec_dir / rel).write_bytes(b"ok")

            self.assertTrue(check_tts_model_exists(root, require_encoder=False))
            self.assertFalse(check_tts_model_exists(root, require_encoder=True))

            for rel in CODEC_ENCODE_REQUIRED_FILES:
                (codec_dir / rel).write_bytes(b"ok")
            self.assertTrue(check_tts_model_exists(root, require_encoder=True))

    def test_auto_download_falls_back_to_huggingface(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            def _fake_hf(repo_id: str, local_dir: Path) -> None:
                local_dir.mkdir(parents=True, exist_ok=True)
                files = (
                    TTS_CORE_REQUIRED_FILES
                    if "TTS" in repo_id
                    else (*CODEC_DECODE_REQUIRED_FILES, *CODEC_ENCODE_REQUIRED_FILES)
                )
                for rel in files:
                    (local_dir / rel).write_bytes(b"data")

            with mock.patch(
                "app.tts_downloader._download_repo_modelscope",
                side_effect=RuntimeError("ms unreachable"),
            ), mock.patch(
                "app.tts_downloader._download_repo_huggingface",
                side_effect=_fake_hf,
            ) as hf_mock:
                result = download_tts_model(root, source="auto", require_encoder=True)

            self.assertEqual(result, root.resolve())
            self.assertEqual(hf_mock.call_count, 2)
            self.assertTrue(check_tts_model_exists(root, require_encoder=True))


class TtsTextTest(unittest.TestCase):
    def test_chinese_ha_text_normalization(self) -> None:
        out = normalize_tts_text("**客厅**当前温度 24.5℃，湿度 65%，时间 08:05，日期 2026-12-11。")
        self.assertIn("二十四点五摄氏度", out)
        self.assertIn("百分之六十五", out)
        self.assertIn("八点零五分", out)
        self.assertIn("二零二六年十二月十一日", out)
        self.assertNotIn("**", out)

        neg = normalize_tts_text("室外温度 -3°C。")
        self.assertIn("零下三摄氏度", neg)

    def test_chinese_range_expressions_not_misread_as_negative(self) -> None:
        self.assertEqual(normalize_tts_text("今天气温18-26℃。"), "今天气温十八到二十六摄氏度。")
        self.assertEqual(normalize_tts_text("今天气温18~26°C。"), "今天气温十八到二十六摄氏度。")
        self.assertEqual(normalize_tts_text("今天气温18℃-26℃。"), "今天气温十八到二十六摄氏度。")
        self.assertEqual(normalize_tts_text("今天气温-5-3℃。"), "今天气温零下五到三摄氏度。")
        self.assertEqual(normalize_tts_text("今天气温-10--2℃。"), "今天气温零下十到零下二摄氏度。")
        self.assertEqual(normalize_tts_text("湿度50-60%。"), "湿度百分之五十到六十。")
        self.assertEqual(normalize_tts_text("风速10-20km/h。"), "风速十到二十公里每小时。")
        self.assertEqual(normalize_tts_text("预计3-5天完成。"), "预计三到五天完成。")
        self.assertEqual(normalize_tts_text("室外温度-3℃。"), "室外温度零下三摄氏度。")

    def test_english_text_kept_clean(self) -> None:
        out = normalize_tts_text("Turned on the living room light. Temperature is 24.5 degrees.")
        self.assertEqual(out, "Turned on the living room light. Temperature is 24.5 degrees.")

    def test_streaming_sentence_splitter_handles_decimals_and_chunks(self) -> None:
        sbd = StreamingSentenceSplitter()
        self.assertEqual(sbd.add_chunk("当前温度是24."), [])
        self.assertEqual(sbd.add_chunk("5度。第二句"), ["当前温度是24.5度。"])
        self.assertEqual(sbd.add_chunk("也很顺畅！尾巴"), ["第二句也很顺畅！"])
        self.assertEqual(sbd.finish(), "尾巴")

    def test_streaming_sentence_splitter_does_not_stall_on_short_prefix_dots(self) -> None:
        sbd = StreamingSentenceSplitter()
        self.assertEqual(sbd.add_chunk("1. 客厅灯已打开。"), ["1. 客厅灯已打开。"])
        self.assertEqual(sbd.add_chunk("2. 空调已设置为26度。"), ["2. 空调已设置为26度。"])
        self.assertEqual(sbd.add_chunk("3. 窗帘已关闭。"), ["3. 窗帘已关闭。"])
        self.assertEqual(sbd.finish(), "")

        # Split right after "1." and short English prefixes like "Mr." / "OK."
        sbd2 = StreamingSentenceSplitter()
        self.assertEqual(sbd2.add_chunk("1."), [])
        self.assertEqual(sbd2.add_chunk(" 客厅灯已打开。12. 窗帘已关闭。"), ["1. 客厅灯已打开。", "12. 窗帘已关闭。"])
        self.assertEqual(sbd2.add_chunk("OK. "), [])
        self.assertEqual(sbd2.add_chunk("Everything is ready."), ["OK. Everything is ready."])
        self.assertEqual(sbd2.add_chunk("Mr. "), [])
        self.assertEqual(sbd2.add_chunk("Smith is home."), ["Mr. Smith is home."])
        self.assertEqual(sbd2.finish(), "")

    def test_long_text_splitting_respects_token_budget(self) -> None:
        text = "第一句话有点长，包含很多家庭设备状态。第二句话汇报天气晴朗温度适宜。第三句话提醒按时休息。"
        chunks = split_text_for_synthesis(text, count_tokens=lambda s: len(s), max_tokens=20)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(len(c) <= 20 for c in chunks))


class TtsAudioTest(unittest.TestCase):
    def test_load_reference_audio_pcm16_and_float32(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p16 = Path(tmpdir) / "ref16k_mono.wav"
            _write_pcm16_wav(p16, sample_rate=16000, channels=1, duration_s=1.0)
            arr = load_reference_audio_for_codec(p16, target_sample_rate=48000, target_channels=2, max_seconds=12.0)
            self.assertEqual(arr.shape[0], 1)
            self.assertEqual(arr.shape[1], 2)
            self.assertAlmostEqual(arr.shape[2], 48000, delta=4)
            self.assertTrue(np.allclose(arr[0, 0], arr[0, 1], atol=1e-5))

            pf32 = Path(tmpdir) / "ref_float.wav"
            _write_float32_wav(pf32, sample_rate=24000, channels=2, duration_s=2.0)
            arr2 = load_reference_audio_for_codec(pf32, target_sample_rate=48000, target_channels=2, max_seconds=1.0)
            self.assertEqual(arr2.shape[1], 2)
            # Trimmed to 1.0s
            self.assertAlmostEqual(arr2.shape[2], 48000, delta=4)

            p_short = Path(tmpdir) / "too_short.wav"
            _write_pcm16_wav(p_short, sample_rate=16000, channels=1, duration_s=0.1)
            with self.assertRaises(ValueError):
                load_reference_audio_for_codec(p_short)

    def test_streaming_mono_and_decimation_continuity(self) -> None:
        # Verify 48k stereo -> 24k mono produces identical samples when streamed vs single-shot
        t = np.arange(9600, dtype=np.float32) / 48000.0
        stereo = np.stack([0.4 * np.sin(2 * math.pi * 500 * t), 0.2 * np.sin(2 * math.pi * 500 * t)], axis=0)

        conv_one = StreamingAudioConverter(input_sample_rate=48000, output_sample_rate=24000, output_channels=1)
        pcm_one = conv_one.process_chunk(stereo)

        conv_stream = StreamingAudioConverter(input_sample_rate=48000, output_sample_rate=24000, output_channels=1)
        pcm_stream = b"".join(
            conv_stream.process_chunk(stereo[:, start : start + 1920])
            for start in range(0, stereo.shape[1], 1920)
        )
        self.assertEqual(len(pcm_one), 4800 * 2)  # 4800 mono int16 samples
        self.assertEqual(pcm_one, pcm_stream)

        # Also test 48k -> 16k mono and 48k -> 22050 mono
        conv_16k = StreamingAudioConverter(input_sample_rate=48000, output_sample_rate=16000, output_channels=1)
        self.assertEqual(len(conv_16k.process_chunk(stereo)), 3200 * 2)

        conv_22k = StreamingAudioConverter(input_sample_rate=48000, output_sample_rate=22050, output_channels=1)
        out_22k = conv_22k.process_chunk(stereo)
        self.assertAlmostEqual(len(out_22k) // 2, 4410, delta=2)

    def test_soft_limiter_bounds_peaks(self) -> None:
        x = np.asarray([-2.0, -1.0, 0.5, 1.0, 2.5], dtype=np.float32)
        y = soft_limit_audio(x)
        self.assertLessEqual(float(np.max(np.abs(y))), 1.0)
        self.assertAlmostEqual(float(y[2]), 0.5, places=6)

    def test_trim_edge_silence_and_dynamic_frame_cap(self) -> None:
        sr = 16000
        silence = np.zeros((1, sr), dtype=np.float32)
        t = np.arange(sr, dtype=np.float32) / float(sr)
        speech = (0.3 * np.sin(2.0 * math.pi * 440.0 * t))[None, :].astype(np.float32)
        clip = np.concatenate([silence, speech, silence], axis=1)  # 3.0s with 1s silence on each side
        trimmed = trim_edge_silence(clip, sr)
        trimmed_s = trimmed.shape[1] / float(sr)
        self.assertGreater(trimmed_s, 0.95)
        self.assertLess(trimmed_s, 1.35)

        self.assertLess(estimate_max_frames_for_text("当前输出为单声道。", 375), 130)
        self.assertEqual(estimate_max_frames_for_text("一" * 80, 375), 375)


class TtsEngineCustomVoiceTest(unittest.TestCase):
    def test_custom_voice_discovery_caching_and_hot_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "model"
            voices_dir = root / "tts_voices"
            cache_dir = root / "cache"
            model_dir.mkdir()
            voices_dir.mkdir()

            _write_pcm16_wav(voices_dir / "alice.wav", sample_rate=16000, channels=1, duration_s=1.0)
            _write_pcm16_wav(voices_dir / "bob" / "sample.wav", sample_rate=24000, channels=2, duration_s=1.0)
            (voices_dir / ".hidden.wav").write_bytes(b"ignore")

            scanned = scan_custom_voice_wavs(voices_dir)
            self.assertEqual(sorted(scanned.keys()), ["alice", "bob"])

            rt1 = _FakeMossRuntime()
            engine1 = MossTtsEngine(
                model_dir=model_dir,
                voices_dir=voices_dir,
                cache_dir=cache_dir,
                output_sample_rate=24000,
                output_channels=1,
                preload_custom_voices=True,
                warmup=True,
                runtime=rt1,
                sp_model=_FakeSpModel(),
            )
            self.assertEqual(rt1.warmup_calls, 1)
            self.assertEqual(rt1.encode_calls, 2)
            self.assertFalse(rt1.encoder_active)  # Released immediately after batch encode!

            voices = engine1.list_voices()
            self.assertEqual(voices[0].name, "alice")
            self.assertTrue(voices[0].is_custom)

            # Second startup hits disk cache: 0 encoder calls!
            rt2 = _FakeMossRuntime()
            engine2 = MossTtsEngine(
                model_dir=model_dir,
                voices_dir=voices_dir,
                cache_dir=cache_dir,
                output_sample_rate=24000,
                output_channels=1,
                preload_custom_voices=True,
                warmup=False,
                runtime=rt2,
                sp_model=_FakeSpModel(),
            )
            self.assertEqual(rt2.encode_calls, 0)

            # Hot-add a new custom voice (distinct audio waveform) while running
            _write_pcm16_wav(
                voices_dir / "charlie.wav",
                sample_rate=16000,
                channels=1,
                duration_s=1.0,
                freq=660.0,
            )
            # list_voices() must discover charlie via fast stat() without hashing WAV bytes
            with mock.patch.object(
                engine2, "_compute_file_sha256", wraps=engine2._compute_file_sha256
            ) as hash_spy:
                names_after = [v.name for v in engine2.list_voices()]
                self.assertIn("charlie", names_after)
                self.assertEqual(hash_spy.call_count, 0)

            # Synthesizing with newly added voice lazily encodes it once and releases encoder
            pcm_parts: list[bytes] = []
            stats = None
            for chunk, st in engine2.synthesize_pcm_stream("你好世界。", voice_name="charlie"):
                if st is not None:
                    stats = st
                else:
                    pcm_parts.append(chunk)
            self.assertEqual(rt2.encode_calls, 1)
            self.assertFalse(rt2.encoder_active)
            assert stats is not None
            self.assertEqual(stats.voice_name, "charlie")
            self.assertTrue(stats.is_custom_voice)
            self.assertGreater(len(b"".join(pcm_parts)), 0)


class WyomingTtsProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def test_describe_synthesize_and_streaming_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            voices_dir = root / "voices"
            _write_pcm16_wav(voices_dir / "home_voice.wav", sample_rate=16000, channels=1, duration_s=1.0)

            rt = _FakeMossRuntime()
            engine = MossTtsEngine(
                model_dir=root / "model",
                voices_dir=voices_dir,
                cache_dir=root / "cache",
                output_sample_rate=24000,
                output_channels=1,
                preload_custom_voices=True,
                warmup=False,
                runtime=rt,
                sp_model=_FakeSpModel(),
            )
            spec = resolve_tts_model_spec(DEFAULT_TTS_MODEL_NAME)
            assert spec is not None
            cfg = TtsAppConfig(
                host="127.0.0.1",
                port=0,
                service_name="wyoming-moss-tts-test",
                enable_zeroconf=False,
                model_name=spec.canonical_name,
                model_spec=spec,
                model_dir=root / "model",
                download_source="auto",
                auto_download=False,
                voices_dir=voices_dir,
                voice_cache_dir=root / "cache",
                default_voice="",
                output_sample_rate=24000,
                output_channels=1,
                num_threads=2,
                allow_spinning=False,
                sample_mode="fixed",
                execution_provider="cpu",
                max_new_frames=375,
                max_text_tokens=75,
                max_ref_seconds=12.0,
                normalize_text=True,
                preload_custom_voices=True,
                warmup=False,
                streaming_enabled=True,
                debug=False,
            )

            server = WyomingTtsServer(cfg, engine=engine)
            tcp_server = await asyncio.start_server(server.handle_client, "127.0.0.1", 0)
            port = tcp_server.sockets[0].getsockname()[1]

            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                try:
                    # 1. Describe
                    await write_message(writer, "describe", {})
                    info = await read_message(reader)
                    self.assertEqual(info.msg_type, "info")
                    tts_list = info.data["tts"]
                    self.assertEqual(len(tts_list), 1)
                    self.assertTrue(tts_list[0]["supports_synthesize_streaming"])
                    voice_names = [v["name"] for v in tts_list[0]["voices"]]
                    self.assertEqual(voice_names[0], "home_voice")
                    self.assertIn("Junhao", voice_names)

                    # 2. Classic synthesize
                    await write_message(writer, "synthesize", {"text": "客厅温度25℃。", "voice": {"name": "home_voice"}})
                    start_msg = await read_message(reader)
                    self.assertEqual(start_msg.msg_type, "audio-start")
                    self.assertEqual(start_msg.data["rate"], 24000)
                    self.assertEqual(start_msg.data["width"], 2)
                    self.assertEqual(start_msg.data["channels"], 1)

                    pcm = bytearray()
                    while True:
                        ev = await read_message(reader)
                        if ev.msg_type == "audio-chunk":
                            self.assertEqual(ev.data["channels"], 1)
                            self.assertEqual(ev.data["rate"], 24000)
                            pcm.extend(ev.payload)
                        elif ev.msg_type == "audio-stop":
                            break
                        else:
                            self.fail(f"Unexpected event: {ev.msg_type}")
                    # 240ms @ 24kHz mono 16-bit = 5760 samples * 2 bytes = 11520 bytes
                    self.assertEqual(len(pcm), 5760 * 2)

                    # 3. Streaming text synthesis (with ignored legacy synthesize)
                    await write_message(writer, "synthesize-start", {"voice": {"name": "Junhao"}})
                    await write_message(writer, "synthesize-chunk", {"text": "第一句完成了。"})
                    await write_message(writer, "synthesize", {"text": "should be ignored while streaming"})
                    await write_message(writer, "synthesize-chunk", {"text": "第二句结束"})
                    await write_message(writer, "synthesize-stop", {})

                    events_seen: list[str] = []
                    stream_pcm = bytearray()
                    while True:
                        ev = await read_message(reader)
                        events_seen.append(ev.msg_type)
                        if ev.msg_type == "audio-chunk":
                            stream_pcm.extend(ev.payload)
                        elif ev.msg_type == "synthesize-stopped":
                            break
                    self.assertEqual(events_seen.count("audio-start"), 2)
                    self.assertEqual(events_seen.count("audio-stop"), 2)
                    self.assertEqual(events_seen[-1], "synthesize-stopped")
                    self.assertGreater(len(stream_pcm), 0)
                finally:
                    writer.close()
                    await writer.wait_closed()
            finally:
                tcp_server.close()
                await tcp_server.wait_closed()

    async def test_describe_returns_immediately_during_active_synthesis(self) -> None:
        synth_entered = threading.Event()
        release_synth = threading.Event()

        class _BlockingRuntime(_FakeMossRuntime):
            def stream_synthesize_chunk(self, prompt_audio_codes, text_token_ids, *, cancel_event=None, max_frames=None, **_kwargs):
                synth_entered.set()
                release_synth.wait(timeout=5.0)
                yield from super().stream_synthesize_chunk(
                    prompt_audio_codes,
                    text_token_ids,
                    cancel_event=cancel_event,
                    max_frames=max_frames,
                )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            voices_dir = root / "voices"
            voices_dir.mkdir()
            engine = MossTtsEngine(
                model_dir=root / "model",
                voices_dir=voices_dir,
                cache_dir=root / "cache",
                output_sample_rate=24000,
                output_channels=1,
                preload_custom_voices=False,
                warmup=False,
                runtime=_BlockingRuntime(),
                sp_model=_FakeSpModel(),
            )
            spec = resolve_tts_model_spec(DEFAULT_TTS_MODEL_NAME)
            assert spec is not None
            cfg = TtsAppConfig(
                host="127.0.0.1",
                port=0,
                service_name="wyoming-moss-tts-test",
                enable_zeroconf=False,
                model_name=spec.canonical_name,
                model_spec=spec,
                model_dir=root / "model",
                download_source="auto",
                auto_download=False,
                voices_dir=voices_dir,
                voice_cache_dir=root / "cache",
                default_voice="",
                output_sample_rate=24000,
                output_channels=1,
                num_threads=2,
                allow_spinning=False,
                sample_mode="fixed",
                execution_provider="cpu",
                max_new_frames=375,
                max_text_tokens=75,
                max_ref_seconds=12.0,
                normalize_text=True,
                preload_custom_voices=False,
                warmup=False,
                streaming_enabled=True,
                debug=False,
            )

            server = WyomingTtsServer(cfg, engine=engine)
            tcp_server = await asyncio.start_server(server.handle_client, "127.0.0.1", 0)
            port = tcp_server.sockets[0].getsockname()[1]

            try:
                r1, w1 = await asyncio.open_connection("127.0.0.1", port)
                r2, w2 = await asyncio.open_connection("127.0.0.1", port)
                try:
                    # Start synthesis on client 1 and wait until worker thread holds _infer_lock
                    await write_message(w1, "synthesize", {"text": "测试并发探测不阻塞。"})
                    start_ev = await asyncio.wait_for(read_message(r1), timeout=2.0)
                    self.assertEqual(start_ev.msg_type, "audio-start")
                    self.assertTrue(await asyncio.to_thread(synth_entered.wait, 2.0))

                    # While synthesis is blocked inside _infer_lock, client 2 sends describe
                    await write_message(w2, "describe", {})
                    info_ev = await asyncio.wait_for(read_message(r2), timeout=1.0)
                    self.assertEqual(info_ev.msg_type, "info")
                    self.assertEqual(len(info_ev.data["tts"]), 1)

                    # Release synthesis and verify client 1 finishes cleanly
                    release_synth.set()
                    got_chunks = 0
                    while True:
                        ev = await asyncio.wait_for(read_message(r1), timeout=2.0)
                        if ev.msg_type == "audio-chunk":
                            got_chunks += 1
                        elif ev.msg_type == "audio-stop":
                            break
                    self.assertGreater(got_chunks, 0)
                finally:
                    release_synth.set()
                    w1.close()
                    w2.close()
                    await w1.wait_closed()
                    await w2.wait_closed()
            finally:
                tcp_server.close()
                await tcp_server.wait_closed()


class DiscoveryCapabilityTest(unittest.TestCase):
    def test_discovery_defaults_to_asr_and_supports_tts(self) -> None:
        d_asr = WyomingDiscovery("svc-asr", "127.0.0.1", 10300, "qwen3")
        self.assertEqual(d_asr.capabilities, ("asr",))
        d_tts = WyomingDiscovery("svc-tts", "127.0.0.1", 10200, "moss-tts", capabilities=("tts",))
        self.assertEqual(d_tts.capabilities, ("tts",))


if __name__ == "__main__":
    unittest.main()
