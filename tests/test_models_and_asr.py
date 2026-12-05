from __future__ import annotations

import io
import os
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from app.asr_engine import AsrEngine
from app.config import parse_args
from app.downloader import (
    _safe_extract_tar,
    check_model_exists,
    download_model,
    get_model_hint_url,
    resolve_sense_voice_model_file,
)
from app.models import (
    DEFAULT_MODEL_NAME,
    SENSE_VOICE_ARCHIVE_URL,
    resolve_asr_model_spec,
)


class ModelCatalogTest(unittest.TestCase):
    def test_resolve_qwen3_aliases(self) -> None:
        spec_06 = resolve_asr_model_spec("sherpa-onnx-qwen3-asr-0.6B-int8")
        self.assertIsNotNone(spec_06)
        assert spec_06 is not None
        self.assertEqual(spec_06.family, "qwen3-asr")
        self.assertEqual(spec_06.canonical_name, "sherpa-onnx-qwen3-asr-0.6B-int8")
        self.assertEqual(resolve_asr_model_spec("qwen3-asr-0.6b"), spec_06)

        spec_17 = resolve_asr_model_spec("qwen3_asr_1.7B")
        self.assertIsNotNone(spec_17)
        assert spec_17 is not None
        self.assertEqual(spec_17.canonical_name, "sherpa-onnx-qwen3-asr-1.7B-int8")

    def test_resolve_sense_voice_aliases(self) -> None:
        expected = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
        for alias in (
            expected,
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8",
            "sense-voice-small",
            "sense_voice_small",
            "SenseVoice",
            "sense-voice",
        ):
            spec = resolve_asr_model_spec(alias)
            self.assertIsNotNone(spec, f"alias failed: {alias}")
            assert spec is not None
            self.assertEqual(spec.family, "sense-voice")
            self.assertEqual(spec.canonical_name, expected)
            self.assertEqual(spec.languages, ("zh", "en", "ja", "ko", "yue"))
            self.assertFalse(spec.supports_hotwords)

    def test_unknown_model_returns_none(self) -> None:
        self.assertIsNone(resolve_asr_model_spec("nonexistent-model-xyz"))


class ConfigParsingTest(unittest.TestCase):
    def test_parse_sense_voice_cli_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            argv = [
                "run_server.py",
                "--model-name",
                "sense-voice-small",
                "--model-dir",
                tmpdir,
                "--model-url",
                "https://mirror.example.com/sv.tar.bz2",
                "--sense-voice-language",
                "auto",
                "--no-sense-voice-itn",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ, {}, clear=True):
                cfg = parse_args()

        self.assertEqual(
            cfg.model_name,
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
        )
        self.assertEqual(cfg.model_spec.family, "sense-voice")
        self.assertEqual(cfg.model_dir, Path(tmpdir).resolve())
        self.assertEqual(cfg.model_url, "https://mirror.example.com/sv.tar.bz2")
        self.assertEqual(cfg.sense_voice_language, "")
        self.assertFalse(cfg.sense_voice_use_itn)

    def test_parse_default_config_preserves_qwen3(self) -> None:
        with mock.patch.object(sys, "argv", ["run_server.py"]), mock.patch.dict(
            os.environ, {}, clear=True
        ):
            cfg = parse_args()

        self.assertEqual(cfg.model_name, DEFAULT_MODEL_NAME)
        self.assertEqual(cfg.model_spec.family, "qwen3-asr")
        self.assertTrue(cfg.sense_voice_use_itn)

    def test_unknown_model_name_fails(self) -> None:
        with mock.patch.object(
            sys, "argv", ["run_server.py", "--model-name", "bad-model"]
        ), mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as ctx:
                parse_args()
        self.assertEqual(ctx.exception.code, 2)

    def test_unknown_sense_voice_language_fails(self) -> None:
        with mock.patch.object(
            sys, "argv", ["run_server.py", "--sense-voice-language", "fr"]
        ), mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as ctx:
                parse_args()
        self.assertEqual(ctx.exception.code, 2)


class DownloaderTest(unittest.TestCase):
    def test_sense_voice_check_prefers_int8_and_accepts_fp32(self) -> None:
        spec = resolve_asr_model_spec("sense-voice-small")
        assert spec is not None
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            self.assertFalse(check_model_exists(d, model_spec=spec))
            (d / "tokens.txt").write_text("<blk> 0\n", encoding="utf-8")
            self.assertFalse(check_model_exists(d, model_spec=spec))
            (d / "model.onnx").write_bytes(b"fp32")
            self.assertTrue(check_model_exists(d, model_spec=spec))
            self.assertEqual(resolve_sense_voice_model_file(d), d / "model.onnx")
            (d / "model.int8.onnx").write_bytes(b"int8")
            self.assertEqual(resolve_sense_voice_model_file(d), d / "model.int8.onnx")

    def test_safe_extract_blocks_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bad_tar = root / "bad.tar.bz2"
            with tarfile.open(bad_tar, "w:bz2") as tf:
                info = tarfile.TarInfo(name="../escape.txt")
                data = b"pwn"
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))

            with self.assertRaises(RuntimeError):
                _safe_extract_tar(bad_tar, root / "out")

    def test_download_sense_voice_extracts_nested_archive(self) -> None:
        spec = resolve_asr_model_spec("sense-voice-small")
        assert spec is not None
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "sv.tar.bz2"
            with tarfile.open(archive, "w:bz2") as tf:
                for rel, payload in (
                    ("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx", b"onnx-bytes"),
                    ("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt", b"<blk> 0\n"),
                ):
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))

            target_dir = root / "dest"
            archive_url = archive.resolve().as_uri()
            out_dir = download_model(target_dir, model_spec=spec, model_url=archive_url)
            self.assertEqual(out_dir, target_dir.resolve())
            self.assertTrue(check_model_exists(target_dir, model_spec=spec))
            self.assertEqual((target_dir / "model.int8.onnx").read_bytes(), b"onnx-bytes")
            self.assertEqual((target_dir / "tokens.txt").read_bytes(), b"<blk> 0\n")

    def test_hint_url_for_sense_voice(self) -> None:
        spec = resolve_asr_model_spec("sense-voice-small")
        self.assertEqual(get_model_hint_url(model_spec=spec), SENSE_VOICE_ARCHIVE_URL)
        self.assertEqual(
            get_model_hint_url(model_spec=spec, model_url="https://custom.local/a.tar.bz2"),
            "https://custom.local/a.tar.bz2",
        )


class AsrEngineDispatchTest(unittest.TestCase):
    def test_sense_voice_engine_calls_from_sense_voice_and_sanitizes(self) -> None:
        spec = resolve_asr_model_spec("sense-voice-small")
        assert spec is not None
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "model.int8.onnx").write_bytes(b"fake-onnx")
            (d / "tokens.txt").write_text("<blk> 0\n", encoding="utf-8")

            fake_recognizer = mock.MagicMock()
            with mock.patch(
                "app.asr_engine.sherpa_onnx.OfflineRecognizer.from_sense_voice",
                return_value=fake_recognizer,
            ) as mock_factory:
                engine = AsrEngine(
                    model_dir=d,
                    sample_rate=16000,
                    num_threads=2,
                    hotwords="儿童房,台灯",
                    model_spec=spec,
                    sense_voice_language="zh",
                    sense_voice_use_itn=True,
                )

            mock_factory.assert_called_once_with(
                model=str(d / "model.int8.onnx"),
                tokens=str(d / "tokens.txt"),
                num_threads=2,
                sample_rate=16000,
                language="zh",
                use_itn=True,
                debug=False,
            )
            self.assertEqual(
                engine._sanitize_text("<|zh|><|NEUTRAL|><|Speech|><|withitn|>打开客厅空调。"),
                "打开客厅空调。",
            )
            # Ensure normal repeated Chinese words are NOT collapsed by Qwen3 dedup
            self.assertEqual(engine._sanitize_text("谢谢谢谢，帮我看看。"), "谢谢谢谢，帮我看看。")

            # Digital silence should return empty without calling decode_stream
            import numpy as np

            stream = engine.create_stream()
            engine.feed_waveform_to_stream(stream, np.zeros(16000, dtype=np.float32))
            self.assertEqual(engine.finish_stream(stream), "")
            fake_recognizer.decode_stream.assert_not_called()

            # SenseVoice <|nospeech|> classification should return empty
            nospeech_stream = mock.MagicMock()
            nospeech_stream.result = types.SimpleNamespace(text="嗯", lang="<|nospeech|>")
            self.assertEqual(engine._extract_text(nospeech_stream), "")

    def test_qwen3_sanitize_still_collapses_scaffold_and_duplicates(self) -> None:
        spec = resolve_asr_model_spec("qwen3-asr-0.6b")
        assert spec is not None
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            with mock.patch(
                "app.asr_engine.sherpa_onnx.OfflineRecognizer.from_qwen3_asr",
                return_value=mock.MagicMock(),
            ):
                engine = AsrEngine(
                    model_dir=d,
                    sample_rate=16000,
                    num_threads=2,
                    model_spec=spec,
                )

        self.assertEqual(
            engine._sanitize_text("language Chinese<asr_text>打开台灯打开台灯"),
            "打开台灯",
        )


if __name__ == "__main__":
    unittest.main()
