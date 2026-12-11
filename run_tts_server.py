from __future__ import annotations

import asyncio
import logging
import signal
import socket
import sys

from app.discovery import WyomingDiscovery
from app.tts_config import parse_tts_args
from app.tts_downloader import (
    check_tts_model_exists,
    download_tts_model,
    get_tts_model_hint_url,
)
from app.tts_engine import scan_custom_voice_wavs
from app.tts_server import WyomingTtsServer


def _resolve_advertise_host(bind_host: str) -> str:
    if bind_host not in ("0.0.0.0", "::"):
        return bind_host
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("8.8.8.8", 80))
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


async def main() -> None:
    cfg = parse_tts_args()
    logging.basicConfig(
        level=logging.DEBUG if cfg.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("wyoming-moss-tts")

    try:
        cfg.voices_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.debug("Custom voices directory not writable or already mounted read-only: %s", cfg.voices_dir)

    custom_wavs = scan_custom_voice_wavs(cfg.voices_dir)
    if custom_wavs:
        logger.info(
            "Found %d custom reference voice(s) under %s: %s",
            len(custom_wavs),
            cfg.voices_dir,
            ", ".join(sorted(custom_wavs.keys())),
        )
    else:
        logger.info(
            "Custom voice directory ready (empty): %s (drop <voice_name>.wav to clone a voice)",
            cfg.voices_dir,
        )

    require_encoder = bool(custom_wavs) or cfg.auto_download
    if not check_tts_model_exists(cfg.model_dir, model_spec=cfg.model_spec, require_encoder=require_encoder):
        if cfg.auto_download:
            logger.info(
                "TTS model not found (%s), starting auto-download (source=%s)...",
                cfg.model_name,
                cfg.download_source,
            )
            try:
                model_path = download_tts_model(
                    model_dir=cfg.model_dir,
                    model_spec=cfg.model_spec,
                    source=cfg.download_source,
                    require_encoder=True,
                )
                logger.info("TTS model downloaded to: %s", model_path)
                cfg.model_dir = model_path
            except Exception as exc:
                logger.error("Failed to download TTS model: %s", exc)
                logger.error(
                    "Please download TTS ONNX weights manually from:\n%s",
                    get_tts_model_hint_url(model_spec=cfg.model_spec, source=cfg.download_source),
                )
                sys.exit(1)
        else:
            logger.error("TTS model directory is invalid (%s): %s", cfg.model_name, cfg.model_dir)
            logger.error(
                "Download URLs:\n%s",
                get_tts_model_hint_url(model_spec=cfg.model_spec, source=cfg.download_source),
            )
            sys.exit(1)
    else:
        logger.info("TTS model verified (%s): %s", cfg.model_name, cfg.model_dir)

    discovery = None
    if cfg.enable_zeroconf:
        discovery = WyomingDiscovery(
            service_name=cfg.service_name,
            host=_resolve_advertise_host(cfg.host),
            port=cfg.port,
            model_name=cfg.model_name,
            capabilities=("tts",),
        )
        await discovery.start()

    server = WyomingTtsServer(cfg)
    shutdown_event = asyncio.Event()
    server_task: asyncio.Task[None] | None = None

    def _signal_handler() -> None:
        logger.info("Shutdown signal received")
        shutdown_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            pass

    try:
        server_task = asyncio.create_task(server.run())
        await asyncio.sleep(0)
        logger.info("TTS service ready at %s:%s", cfg.host, cfg.port)
        await shutdown_event.wait()
    except asyncio.CancelledError:
        logger.info("TTS server cancelled")
    finally:
        await server.stop()
        if server_task is not None:
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
        if discovery is not None:
            await discovery.stop()
        logger.info("TTS server shutdown complete")


if __name__ == "__main__":
    asyncio.run(main())
