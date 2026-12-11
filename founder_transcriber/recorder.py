import os
import time
import wave
import threading
from datetime import datetime
from typing import Callable, Optional

import pyaudio


class MicrophoneRecorder:
    """
    Continuously records audio from the microphone and writes
    temporary WAV chunks every 30–60 seconds into temp_audio/.
    """

    def __init__(
        self,
        output_dir: str = "temp_audio",
        chunk_interval: float = 30.0,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 1024,
        audio_format: int = pyaudio.paInt16,
        on_chunk_ready: Optional[Callable[[str], None]] = None,
    ):
        self.output_dir = output_dir
        self.chunk_interval = chunk_interval
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.audio_format = audio_format

        # Called with the path of each chunk the moment it is closed. It runs
        # on the recording thread, so it must return immediately — hand the
        # path to a queue and do the real work elsewhere.
        self.on_chunk_ready = on_chunk_ready

        os.makedirs(self.output_dir, exist_ok=True)

        self._audio = pyaudio.PyAudio()
        self._stream: Optional[pyaudio.Stream] = None
        self._recording = False
        self._thread: Optional[threading.Thread] = None
        self._frames: list[bytes] = []
        self._error: Optional[BaseException] = None
        # Set once the recording thread has finished opening the stream,
        # successfully or not, so callers can wait for a definite answer.
        self._started = threading.Event()

    def _get_next_filename(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return os.path.join(self.output_dir, f"chunk_{timestamp}.wav")

    def _write_chunk(self) -> Optional[str]:
        """
        Close the current chunk to disk and start collecting the next one.

        Returns the path written, or None if there was nothing buffered.
        """
        if not self._frames:
            return None

        filename = self._get_next_filename()
        with wave.open(filename, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self._audio.get_sample_size(self.audio_format))
            wf.setframerate(self.sample_rate)
            wf.writeframes(b"".join(self._frames))

        # Next chunk starts accumulating right away.
        self._frames = []

        if self.on_chunk_ready is not None:
            # A failing consumer must never take the microphone down with it.
            try:
                self.on_chunk_ready(filename)
            except Exception as e:
                print(f"on_chunk_ready failed for {filename}: {e}")

        return filename

    def _record_loop(self) -> None:
        # The stream is opened here rather than in start() so it belongs to the
        # recording thread. A failure (no input device, permission denied) is
        # recorded so callers can see it instead of the thread dying silently.
        try:
            self._stream = self._audio.open(
                format=self.audio_format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
            )
        except Exception as e:
            self._error = e
            self._recording = False
            print(f"Failed to open the microphone: {e}")
            return
        finally:
            self._started.set()

        last_write = time.time()

        while self._recording:
            try:
                data = self._stream.read(self.chunk_size, exception_on_overflow=False)
                self._frames.append(data)
            except Exception:
                continue

            now = time.time()
            if now - last_write >= self.chunk_interval:
                self._write_chunk()
                last_write = now

        # Write any remaining audio
        self._write_chunk()

        if self._stream is not None:
            self._stream.stop_stream()
            self._stream.close()
            self._stream = None

    def wait_until_started(self, timeout: Optional[float] = 10.0) -> bool:
        """
        Block until the recording thread has opened the microphone.

        Returns False on timeout. Opening a capture device can take seconds
        (device init, a first-run OS permission prompt), so callers should
        wait here rather than assume start() means audio is flowing. A True
        result only means the attempt finished — check is_active() to learn
        whether it succeeded.
        """
        return self._started.wait(timeout=timeout)

    def is_active(self) -> bool:
        """True while audio is being captured. Goes False if the recording
        thread failed to open the microphone; see .error for the cause."""
        return self._recording

    @property
    def error(self) -> Optional[BaseException]:
        """The exception that stopped the recording thread, if any."""
        return self._error

    def start(self) -> None:
        if self._recording:
            return
        self._error = None
        self._started.clear()
        self._recording = True
        self._frames = []
        self._thread = threading.Thread(target=self._record_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._recording:
            return
        self._recording = False
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def terminate(self) -> None:
        self.stop()
        if self._audio is not None:
            self._audio.terminate()
            self._audio = None
