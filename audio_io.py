"""Low-latency Windows WASAPI microphone capture with mute toggle and Push-to-Talk support."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import List, Optional

logger = logging.getLogger(__name__)

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
CHANNELS = 1
INPUT_CHUNK_SAMPLES = 1600  # 100 ms chunks at 16 kHz
ECHO_TAIL_SEC = 0.45


def _microphones() -> List[tuple]:
    """(index, name) of every microphone, as Windows' own sound system lists them (it converts any of them to 16 kHz)."""
    import sounddevice as sd  # type: ignore

    api = int(sd.default.hostapi)
    return [(i, str(d["name"])) for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0 and int(d["hostapi"]) == api]


def list_microphones() -> List[str]:
    try:
        return list(dict.fromkeys(name for _, name in _microphones()))
    except Exception as exc:  # noqa: BLE001 - no sound system at all
        logger.debug("No microphones: %s", exc)
        return []


def find_microphone(name: str) -> Optional[int]:
    """Its index, or None for the one Windows uses (also when the named one is not plugged in)."""
    return next((i for i, n in _microphones() if n == name), None) if name else None


class AudioIO:
    """Async microphone capture (muted speaker by default for text-bubble-only replies)."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        speaker_enabled: bool = False,
        ptt_mode: bool = False,
        echo_tail_sec: float = ECHO_TAIL_SEC,
        microphone: str = "",
    ) -> None:
        import sounddevice as sd  # type: ignore

        self._sd = sd
        self._loop = loop
        self.speaker_enabled = speaker_enabled
        self.ptt_mode = ptt_mode
        self.microphone = microphone
        self.muted: bool = False
        self.ptt_active: bool = False
        self._echo_tail_sec = echo_tail_sec
        self.mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)
        self._play_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=128)
        self._in_stream = None
        self._out_stream = None
        self._playback_task: Optional[asyncio.Task] = None
        self._running = False
        self._playback_end: float = 0.0
        self._mute_until: float = 0.0

    def is_mic_gated(self) -> bool:
        if self.muted:
            return True
        if self.ptt_mode and not self.ptt_active:
            return True
        if self.speaker_enabled and (time.monotonic() < self._mute_until or not self._play_queue.empty()):
            return True
        return False

    def set_muted(self, muted: bool) -> bool:
        self.muted = muted
        return self.muted

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def set_ptt_active(self, active: bool) -> None:
        self.ptt_active = active

    def start(self) -> None:
        self._running = True

        def _mic_callback(indata, frames, time_info, status):
            if status:
                logger.debug("Mic stream status: %s", status)
            if self.is_mic_gated():
                pcm_bytes = bytes(frames * CHANNELS * 2)
            else:
                pcm_bytes = indata.tobytes()
            self._loop.call_soon_threadsafe(self._enqueue_mic, pcm_bytes)

        self._in_stream = self._sd.InputStream(
            device=find_microphone(self.microphone),
            samplerate=INPUT_SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=INPUT_CHUNK_SAMPLES,
            callback=_mic_callback,
        )
        self._in_stream.start()

        if self.speaker_enabled:
            self._out_stream = self._sd.RawOutputStream(
                samplerate=OUTPUT_SAMPLE_RATE,
                channels=CHANNELS,
                dtype="int16",
            )
            self._out_stream.start()
            self._playback_task = asyncio.create_task(self._playback_loop())

    def _enqueue_mic(self, data: bytes) -> None:
        if self.mic_queue.full():
            try:
                self.mic_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.mic_queue.put_nowait(data)
        except asyncio.QueueFull:
            pass

    async def play_pcm(self, pcm_bytes: bytes) -> None:
        if not self.speaker_enabled or not self._running or not pcm_bytes:
            return
        now = time.monotonic()
        chunk_dur = len(pcm_bytes) / float(OUTPUT_SAMPLE_RATE * CHANNELS * 2)
        self._playback_end = max(self._playback_end, now) + chunk_dur
        self._mute_until = self._playback_end + self._echo_tail_sec
        await self._play_queue.put(pcm_bytes)

    def clear_playback(self) -> None:
        while not self._play_queue.empty():
            try:
                self._play_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._playback_end = 0.0
        self._mute_until = 0.0

    async def _playback_loop(self) -> None:
        while self._running:
            try:
                chunk = await asyncio.wait_for(self._play_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            if self._out_stream is not None:
                await asyncio.to_thread(self._out_stream.write, chunk)
                self._mute_until = max(self._mute_until, time.monotonic() + self._echo_tail_sec)

    async def stop(self) -> None:
        self._running = False
        self.clear_playback()
        if self._playback_task:
            self._playback_task.cancel()
            try:
                await self._playback_task
            except asyncio.CancelledError:
                pass
        for stream in (self._in_stream, self._out_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass