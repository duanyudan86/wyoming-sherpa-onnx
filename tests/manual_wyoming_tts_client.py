"""Manual Wyoming TTS client for verifying a running MOSS-TTS-Nano server."""

from __future__ import annotations

import argparse
import asyncio
import time
import wave
from pathlib import Path

from app.protocol import read_message, write_message


async def run_client(
    *,
    host: str,
    port: int,
    text: str,
    voice: str,
    output_wav: Path,
    stream_text: bool,
) -> None:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        await write_message(writer, "describe", {})
        info_msg = await read_message(reader)
        tts_programs = info_msg.data.get("tts") or []
        if tts_programs:
            voices = [v["name"] for v in tts_programs[0].get("voices", [])]
            print(
                f"Connected to {tts_programs[0].get('name')} "
                f"(streaming={tts_programs[0].get('supports_synthesize_streaming')}), "
                f"voices({len(voices)}): {', '.join(voices[:10])}"
            )

        voice_dict = {"name": voice} if voice else None
        t0 = time.perf_counter()
        ttfa: float | None = None
        sample_rate = 24000
        width = 2
        channels = 1
        pcm_chunks: list[bytes] = []

        if stream_text:
            start_data = {"voice": voice_dict} if voice_dict else {}
            await write_message(writer, "synthesize-start", start_data)
            step = max(1, len(text) // 4)
            for idx in range(0, len(text), step):
                await write_message(writer, "synthesize-chunk", {"text": text[idx : idx + step]})
            await write_message(writer, "synthesize-stop", {})

            while True:
                msg = await read_message(reader)
                if msg.msg_type == "audio-start":
                    sample_rate = int(msg.data.get("rate", sample_rate))
                    width = int(msg.data.get("width", width))
                    channels = int(msg.data.get("channels", channels))
                elif msg.msg_type == "audio-chunk":
                    if ttfa is None:
                        ttfa = time.perf_counter() - t0
                    pcm_chunks.append(msg.payload)
                elif msg.msg_type == "synthesize-stopped":
                    break
                elif msg.msg_type == "error":
                    raise RuntimeError(f"Server error: {msg.data}")
        else:
            req: dict[str, object] = {"text": text}
            if voice_dict:
                req["voice"] = voice_dict
            await write_message(writer, "synthesize", req)

            while True:
                msg = await read_message(reader)
                if msg.msg_type == "audio-start":
                    sample_rate = int(msg.data.get("rate", sample_rate))
                    width = int(msg.data.get("width", width))
                    channels = int(msg.data.get("channels", channels))
                elif msg.msg_type == "audio-chunk":
                    if ttfa is None:
                        ttfa = time.perf_counter() - t0
                    pcm_chunks.append(msg.payload)
                elif msg.msg_type == "audio-stop":
                    break
                elif msg.msg_type == "error":
                    raise RuntimeError(f"Server error: {msg.data}")

        total_s = time.perf_counter() - t0
        pcm = b"".join(pcm_chunks)
        audio_s = len(pcm) / float(sample_rate * width * channels) if pcm else 0.0
        rtf = total_s / audio_s if audio_s > 0 else 0.0

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_wav), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(width)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)

        print(
            f"Saved {output_wav} ({sample_rate}Hz, {channels}ch, {audio_s:.2f}s) | "
            f"TTFA={(ttfa or total_s):.3f}s, total={total_s:.3f}s, RTF={rtf:.2f}"
        )
    finally:
        writer.close()
        await writer.wait_closed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual Wyoming TTS test client")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10200)
    parser.add_argument("--text", default="客厅的灯已经打开了，当前室内温度24.5℃。")
    parser.add_argument("--voice", default="")
    parser.add_argument("--output", type=Path, default=Path("tts_test_output.wav"))
    parser.add_argument("--stream-text", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        run_client(
            host=args.host,
            port=args.port,
            text=args.text,
            voice=args.voice,
            output_wav=args.output,
            stream_text=args.stream_text,
        )
    )


if __name__ == "__main__":
    main()
