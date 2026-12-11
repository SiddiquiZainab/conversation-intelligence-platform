"""
Tests the main.py processing loop.

Everything runs against throwaway temp directories, so your real
temp_audio/, transcripts/ and Google Drive are never touched.

    python test_main.py           # stubbed wiring test: no mic, no Drive, ~2s
    python test_main.py --real    # stubbed mic, real Whisper over your chunks
    python test_main.py --mic     # live microphone, real Whisper, ~13s
"""

import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import wave

from founder_transcriber import main as pipeline_main

# Use whichever config module main.py actually bound. main.py falls back
# between "from founder_transcriber import config" and a bare "import config"
# depending on how it was launched, and the two are distinct module objects —
# overriding the wrong one would send test output to the real directories.
config = pipeline_main.config


def _redirect_config_to_temp():
    """Point the pipeline at a scratch directory and return its path."""
    work = tempfile.mkdtemp(prefix="founder_transcriber_test_")
    config.TEMP_AUDIO_DIR = os.path.join(work, "temp_audio")
    config.TRANSCRIPTS_DIR = os.path.join(work, "transcripts")
    os.makedirs(config.TEMP_AUDIO_DIR, exist_ok=True)
    return work


def _make_silent_wav(path, seconds=0.1):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * int(16000 * seconds))


class FakeTranscriber:
    """Stands in for Whisper: fast, deterministic, chunk 2 returns silence."""

    def __init__(self):
        self.seen = []

    def transcribe_chunk(self, audio_path):
        self.seen.append(os.path.basename(audio_path))
        time.sleep(0.3)  # pretend Whisper is slow
        n = len(self.seen)
        return "" if n == 2 else f"text of chunk {n}"


class FakeUploader:
    """Records how Drive was called; the 3rd call fails on purpose."""

    def __init__(self):
        self.calls = []
        self._id = None

    def upload_or_update(self, file_path, file_id=None, folder_id=None,
                         mime_type="text/plain"):
        self.calls.append({
            "file_id": file_id,
            "folder_id": folder_id,
            "bytes": os.path.getsize(file_path),
        })
        if len(self.calls) == 3:
            return None
        self._id = self._id or "drive-file-123"
        return self._id


def test_wiring():
    """
    Drives the real queue, worker thread, transcript manager and cleanup
    with the microphone and Whisper stubbed out.
    """
    work = _redirect_config_to_temp()
    try:
        p = pipeline_main.TranscriptionPipeline()
        p.transcriber = FakeTranscriber()
        p.uploader = FakeUploader()
        p._drive_folder_id = "folder-abc"
        p._open_session()
        p._start_worker()

        paths = []
        for i in range(4):
            path = os.path.join(
                config.TEMP_AUDIO_DIR, f"chunk_20260908_1410{55 + i}_00000{i}.wav"
            )
            _make_silent_wav(path)
            paths.append(path)

        # Hand the chunks over exactly as the recording thread does, and time
        # it: this is the recording thread's critical path and must be ~free.
        started = time.monotonic()
        for path in paths:
            p._on_chunk_ready(path)
        handoff = time.monotonic() - started
        print(f"\n  handoff of 4 chunks: {handoff * 1000:.1f}ms")

        p.shutdown()

        print("  transcribed in order:", p.transcriber.seen)
        assert p.transcriber.seen == [os.path.basename(x) for x in paths], \
            "chunks were not transcribed in chronological order"
        assert handoff < 0.05, \
            f"recording thread blocked for {handoff:.2f}s — transcription is not decoupled"

        leftover = os.listdir(config.TEMP_AUDIO_DIR)
        assert leftover == [], f"chunk audio was not cleaned up: {leftover}"

        left = os.listdir(config.TRANSCRIPTS_DIR)
        assert len(left) == 1 and left[0].startswith("session_"), \
            f"expected only the session transcript, found {left}"

        body = p.transcripts.read_session()
        print("\n  --- session transcript ---")
        for line in body.splitlines():
            print("   ", line)
        for n in (1, 3, 4):
            assert f"text of chunk {n}" in body, f"chunk {n} missing from transcript"
        assert "text of chunk 2" not in body, "silent chunk should not be appended"
        assert p.transcripts.chunks_appended == 3

        print("\n  --- drive calls ---")
        for i, c in enumerate(p.uploader.calls, 1):
            print(f"    {i}: file_id={c['file_id']!r} bytes={c['bytes']}")
        assert len(p.uploader.calls) == 3, "expected one sync per non-silent chunk"
        assert p.uploader.calls[0]["file_id"] is None, \
            "first sync should create the Drive file"
        assert p.uploader.calls[1]["file_id"] == "drive-file-123", \
            "later syncs should update the same file, not create a new one"
        assert p.uploader.calls[0]["bytes"] < p.uploader.calls[-1]["bytes"], \
            "the session transcript should grow with each append"
        assert p._chunks_done == 4, "a failed Drive sync must not abort the chunk"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_real_model():
    """
    Real Whisper over copies of whatever chunks are in temp_audio/, exercising
    the crash-recovery path. Originals are left untouched.
    """
    source = "founder_transcriber/temp_audio"
    chunks = [f for f in os.listdir(source)] if os.path.isdir(source) else []
    if not chunks:
        print("  SKIPPED: no chunks in founder_transcriber/temp_audio to replay.")
        print("  Record some first:  python test_recorder.py")
        return

    work = _redirect_config_to_temp()
    try:
        config.DRIVE_ENABLED = False
        shutil.rmtree(config.TEMP_AUDIO_DIR)
        shutil.copytree(source, config.TEMP_AUDIO_DIR)
        print(f"  replaying {len(chunks)} chunk(s) through the real model")

        p = pipeline_main.TranscriptionPipeline()
        p._load_model()
        p._connect_drive()
        p._open_session()
        p._start_worker()
        p._queue_pending_chunks()
        p.shutdown()

        print("\n  --- session transcript ---")
        for line in p.transcripts.read_session().splitlines():
            print("   ", line)

        assert os.listdir(config.TEMP_AUDIO_DIR) == [], "audio was not cleaned up"
        assert len(os.listdir(config.TRANSCRIPTS_DIR)) == 1, \
            "expected only the session transcript"
        assert p._chunks_done == len(chunks)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_live_mic(seconds=13.0):
    """
    Full pipeline against the real microphone with 5s chunks. Drive stays off
    so nothing is uploaded. Say something while this runs.
    """
    work = _redirect_config_to_temp()
    try:
        config.DRIVE_ENABLED = False
        config.CHUNK_INTERVAL_SECONDS = 5.0
        config.RESUME_PENDING_CHUNKS = False

        p = pipeline_main.TranscriptionPipeline()
        p.start()
        print(f"\n  microphone active: {p.recorder.is_active()}")
        print(f"  say something — recording for {seconds:.0f}s...\n")

        threading.Timer(seconds, p.request_stop).start()
        p.wait()
        p.shutdown()

        print("\n  --- session transcript ---")
        for line in p.transcripts.read_session().splitlines():
            print("   ", line)

        leftover = os.listdir(config.TEMP_AUDIO_DIR)
        assert p._chunks_done >= 2, \
            f"expected at least 2 chunks in {seconds:.0f}s, got {p._chunks_done}"
        assert leftover == [], f"chunk audio was not cleaned up: {leftover}"
        assert len(os.listdir(config.TRANSCRIPTS_DIR)) == 1, \
            "expected only the session transcript"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(threadName)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    # faster-whisper and googleapiclient are chatty at INFO.
    for noisy in ("httpx", "faster_whisper", "googleapiclient"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if "--mic" in sys.argv:
        name, test = "live microphone", test_live_mic
    elif "--real" in sys.argv:
        name, test = "real Whisper model", test_real_model
    else:
        name, test = "pipeline wiring", test_wiring

    print(f"\n=== {name} ===")
    test()
    print(f"\n=== PASSED: {name} ===\n")


if __name__ == "__main__":
    main()
