"""Async Wyoming TTS TCP server powered by MOSS-TTS-Nano ONNX."""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass
from typing import Any

from .protocol import read_message, write_message
from .tts_config import TtsAppConfig
from .tts_engine import MossTtsEngine, SynthesisStats
from .tts_text import StreamingSentenceSplitter

LOGGER = logging.getLogger("wyoming-moss-tts")

_PCM_CHUNK_MAX_BYTES = 4096
_SENTINEL = object()


def _is_disconnect_error(exc: BaseException) -> bool:
    return isinstance(exc, (BrokenPipeError, ConnectionResetError))


@dataclass(slots=True)
class TtsSessionState:
    is_streaming: bool = False
    voice_name: str | None = None
    voice_language: str | None = None
    splitter: StreamingSentenceSplitter | None = None


def _extract_voice_selection(data: dict[str, Any]) -> tuple[str | None, str | None]:
    voice = data.get("voice")
    if not isinstance(voice, dict):
        return None, None
    name = voice.get("speaker") or voice.get("name")
    language = voice.get("language")
    return (
        str(name).strip() if name else None,
        str(language).strip() if language else None,
    )


class WyomingTtsServer:
    """Wyoming protocol TTS server supporting both standard and streaming synthesis."""

    def __init__(self, cfg: TtsAppConfig, engine: Any | None = None) -> None:
        self.cfg = cfg
        self.engine = (
            engine
            if engine is not None
            else MossTtsEngine(
                model_dir=cfg.model_dir,
                voices_dir=cfg.voices_dir,
                cache_dir=cfg.voice_cache_dir,
                default_voice=cfg.default_voice,
                output_sample_rate=cfg.output_sample_rate,
                output_channels=cfg.output_channels,
                num_threads=cfg.num_threads,
                allow_spinning=cfg.allow_spinning,
                sample_mode=cfg.sample_mode,
                execution_provider=cfg.execution_provider,
                max_new_frames=cfg.max_new_frames,
                max_text_tokens=cfg.max_text_tokens,
                max_ref_seconds=cfg.max_ref_seconds,
                normalize_text=cfg.normalize_text,
                preload_custom_voices=cfg.preload_custom_voices,
                warmup=cfg.warmup,
            )
        )
        self._synth_lock = asyncio.Lock()
        self._server: asyncio.AbstractServer | None = None

    def _build_info(self) -> dict[str, Any]:
        """Build Wyoming info payload dynamically so newly added custom WAVs appear immediately."""
        voices_payload = [
            {
                "name": v.name,
                "description": v.description,
                "attribution": {
                    "name": self.cfg.model_spec.attribution_name,
                    "url": self.cfg.model_spec.attribution_url,
                },
                "installed": True,
                "version": None,
                "languages": list(v.languages),
            }
            for v in self.engine.list_voices()
        ]
        return {
            "tts": [
                {
                    "name": self.cfg.model_name,
                    "description": self.cfg.model_spec.description,
                    "attribution": {
                        "name": self.cfg.model_spec.attribution_name,
                        "url": self.cfg.model_spec.attribution_url,
                    },
                    "installed": True,
                    "version": None,
                    "supports_synthesize_streaming": bool(self.cfg.streaming_enabled),
                    "voices": voices_payload,
                }
            ]
        }

    async def handle_client(self, reader, writer) -> None:
        peer = self._get_peername(writer)
        LOGGER.info("Client connected: %s", peer)
        state = TtsSessionState()

        try:
            while True:
                msg = await read_message(reader)
                data = {**msg.data, **msg.extra_data}
                LOGGER.debug(
                    "[%s] Received message type=%s data_keys=%s payload_bytes=%s",
                    peer,
                    msg.msg_type,
                    sorted(data.keys()),
                    len(msg.payload),
                )

                if msg.msg_type == "describe":
                    info = await asyncio.to_thread(self._build_info)
                    await write_message(writer, "info", info)
                elif msg.msg_type == "synthesize":
                    if state.is_streaming:
                        # Home Assistant may send a legacy synthesize event alongside a stream; ignore it.
                        LOGGER.debug("[%s] Ignoring redundant synthesize event while streaming", peer)
                        continue
                    text = str(data.get("text") or "")
                    voice_name, voice_lang = _extract_voice_selection(data)
                    await self._synthesize_and_stream(
                        peer=peer,
                        writer=writer,
                        text=text,
                        voice_name=voice_name,
                        voice_language=voice_lang,
                        add_trailing_silence=0.0,
                    )
                elif msg.msg_type == "synthesize-start":
                    if not self.cfg.streaming_enabled:
                        LOGGER.debug("[%s] Ignoring synthesize-start because streaming is disabled", peer)
                        continue
                    voice_name, voice_lang = _extract_voice_selection(data)
                    state.is_streaming = True
                    state.voice_name = voice_name
                    state.voice_language = voice_lang
                    state.splitter = StreamingSentenceSplitter()
                    LOGGER.debug(
                        "[%s] Text stream started: voice=%s lang=%s",
                        peer,
                        voice_name or "(default)",
                        voice_lang or "-",
                    )
                elif msg.msg_type == "synthesize-chunk":
                    if not state.is_streaming or state.splitter is None:
                        continue
                    chunk_text = str(data.get("text") or "")
                    for sentence in state.splitter.add_chunk(chunk_text):
                        await self._synthesize_and_stream(
                            peer=peer,
                            writer=writer,
                            text=sentence,
                            voice_name=state.voice_name,
                            voice_language=state.voice_language,
                            add_trailing_silence=0.18,
                        )
                elif msg.msg_type == "synthesize-stop":
                    if not state.is_streaming:
                        continue
                    tail_text = state.splitter.finish() if state.splitter is not None else ""
                    if tail_text:
                        await self._synthesize_and_stream(
                            peer=peer,
                            writer=writer,
                            text=tail_text,
                            voice_name=state.voice_name,
                            voice_language=state.voice_language,
                            add_trailing_silence=0.0,
                        )
                    await write_message(writer, "synthesize-stopped", {})
                    state.is_streaming = False
                    state.splitter = None
                    LOGGER.debug("[%s] Text stream stopped", peer)
                else:
                    LOGGER.debug("[%s] Ignoring unsupported message type: %s", peer, msg.msg_type)
        except EOFError:
            LOGGER.info("Client disconnected: %s", peer)
        except (BrokenPipeError, ConnectionResetError) as exc:
            LOGGER.info("Client connection closed while streaming: %s (%s)", peer, exc)
        except asyncio.CancelledError:
            LOGGER.info("Client session cancelled: %s", peer)
            raise
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Client session error: %s", exc)
            try:
                await write_message(
                    writer,
                    "error",
                    {"code": exc.__class__.__name__, "text": str(exc)},
                )
            except Exception:
                pass
        finally:
            try:
                writer.close()
            except Exception:
                pass
            try:
                await writer.wait_closed()
            except Exception as exc:
                if not _is_disconnect_error(exc):
                    LOGGER.debug("Error while closing client stream %s: %s", peer, exc)

    async def _synthesize_and_stream(
        self,
        *,
        peer: str,
        writer,
        text: str,
        voice_name: str | None,
        voice_language: str | None,
        add_trailing_silence: float,
    ) -> None:
        audio_header = {
            "rate": self.cfg.output_sample_rate,
            "width": 2,
            "channels": self.cfg.output_channels,
        }
        await write_message(writer, "audio-start", audio_header)

        if not str(text or "").strip():
            await write_message(writer, "audio-stop", {})
            return

        async with self._synth_lock:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[object] = asyncio.Queue()
            cancel_event = threading.Event()
            worker_error: list[BaseException] = []
            final_stats: list[SynthesisStats] = []

            def _producer() -> None:
                try:
                    for pcm_bytes, stats in self.engine.synthesize_pcm_stream(
                        text,
                        voice_name=voice_name,
                        language=voice_language,
                        cancel_event=cancel_event,
                        add_trailing_silence=add_trailing_silence,
                    ):
                        if stats is not None:
                            final_stats.append(stats)
                        elif pcm_bytes:
                            loop.call_soon_threadsafe(queue.put_nowait, pcm_bytes)
                except BaseException as exc:  # noqa: BLE001
                    worker_error.append(exc)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, _SENTINEL)

            producer_future = loop.run_in_executor(None, _producer)
            try:
                while True:
                    item = await queue.get()
                    if item is _SENTINEL:
                        break
                    assert isinstance(item, bytes)
                    for offset in range(0, len(item), _PCM_CHUNK_MAX_BYTES):
                        piece = item[offset : offset + _PCM_CHUNK_MAX_BYTES]
                        await write_message(writer, "audio-chunk", audio_header, piece)
            except BaseException:
                cancel_event.set()
                raise
            finally:
                await producer_future

            if worker_error:
                raise worker_error[0]

            await write_message(writer, "audio-stop", {})

            if final_stats:
                st = final_stats[0]
                LOGGER.info(
                    "[%s] Synthesis completed: voice=%s(%s), rate=%dHz, ch=%d, "
                    "audio=%.2fs, ttfa=%.3fs, total=%.3fs, RTF=%.2f, chunks=%d, text=\"%s\"",
                    peer,
                    st.voice_name,
                    "custom" if st.is_custom_voice else "builtin",
                    self.cfg.output_sample_rate,
                    self.cfg.output_channels,
                    st.audio_seconds,
                    st.ttfa_seconds,
                    st.total_seconds,
                    st.rtf,
                    st.chunk_count,
                    st.normalized_text[:80],
                )

    def _get_peername(self, writer) -> str:
        try:
            peer = writer.get_extra_info("peername")
            return str(peer) if peer else "unknown"
        except Exception:
            return "unknown"

    async def run(self) -> None:
        self._server = await asyncio.start_server(self.handle_client, self.cfg.host, self.cfg.port)
        addrs = ", ".join(str(sock.getsockname()) for sock in self._server.sockets or [])
        LOGGER.info("Wyoming TTS server listening on %s", addrs)
        LOGGER.info(
            "Wyoming TTS service started (model=%s, rate=%dHz, channels=%d, threads=%d, allow_spinning=%s)",
            self.cfg.model_name,
            self.cfg.output_sample_rate,
            self.cfg.output_channels,
            self.cfg.num_threads,
            self.cfg.allow_spinning,
        )
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        await self._server.wait_closed()
        self._server = None
        LOGGER.info("Wyoming TTS server stopped")
