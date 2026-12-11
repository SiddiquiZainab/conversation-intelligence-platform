"""
Founder Transcriber — continuous microphone capture, chunked transcription and
incremental Google Drive sync.

    [recording thread]     mic -> 30-60s WAV chunk -> close -> hand off ->
                           next chunk starts immediately
    [transcription thread] queue -> transcribe -> append session transcript
                           -> upload/update Drive -> delete local chunk files
    [main thread]          start up, idle until Ctrl+C, then drain the backlog

The two worker threads are deliberately independent: transcribing a closed
chunk never blocks capture of the next one. The only thing on the recording
thread's critical path is a queue.put(), so Whisper can take as long as it
likes without dropping audio.

Run:
    python -m founder_transcriber.main
"""

import logging
import os
import queue
import signal
import threading
import time
from typing import List, Optional

try:  # run as a package from the repo root
    from founder_transcriber import config
    from founder_transcriber.drive_uploader import DriveUploader
    from founder_transcriber.recorder import MicrophoneRecorder
    from founder_transcriber.transcriber import AudioTranscriber
    from founder_transcriber.transcript_manager import TranscriptManager
except ImportError:  # run directly from inside the package directory
    import config
    from drive_uploader import DriveUploader
    from recorder import MicrophoneRecorder
    from transcriber import AudioTranscriber
    from transcript_manager import TranscriptManager


log = logging.getLogger("founder_transcriber")


def _pending_chunk_files(audio_dir: str) -> List[str]:
    """
    Chunks sitting in temp_audio/, chronologically — the timestamped filenames
    sort lexicographically. Non-empty at startup means a previous run died
    before its chunks were transcribed.
    """
    if not os.path.isdir(audio_dir):
        return []
    names = sorted(
        f for f in os.listdir(audio_dir)
        if f.startswith("chunk_") and f.endswith(".wav")
    )
    return [os.path.join(audio_dir, n) for n in names]


class TranscriptionPipeline:
    """
    Wires the recorder, transcriber, transcript manager and Drive uploader
    into one continuous loop.
    """

    def __init__(self) -> None:
        # Closed chunk paths travel recording thread -> transcription thread.
        # None is the sentinel that tells the worker to finish and exit.
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stop_requested = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self.transcriber: Optional[AudioTranscriber] = None
        self.recorder: Optional[MicrophoneRecorder] = None
        self.transcripts: Optional[TranscriptManager] = None
        self.uploader: Optional[DriveUploader] = None

        self._drive_folder_id: Optional[str] = None
        self._drive_file_id: Optional[str] = None
        self._chunks_done = 0

    # --- startup -------------------------------------------------------------

    def start(self) -> None:
        """
        Bring the pipeline up. Everything slow or interactive happens before
        the microphone opens, so no audio is lost to model loading or an
        OAuth browser prompt.
        """
        self._load_model()
        self._connect_drive()
        self._open_session()
        self._start_worker()
        self._queue_pending_chunks()
        self._start_microphone()

    def _load_model(self) -> None:
        log.info(
            "Loading Whisper model %r (%s/%s)...",
            config.WHISPER_MODEL,
            config.WHISPER_DEVICE,
            config.WHISPER_COMPUTE_TYPE,
        )
        started = time.monotonic()
        self.transcriber = AudioTranscriber(
            model_name=config.WHISPER_MODEL,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE_TYPE,
        )
        log.info("Model ready in %.1fs.", time.monotonic() - started)

    def _connect_drive(self) -> None:
        """
        Authenticate and resolve the destination folder up front. Drive being
        unreachable degrades the run to local-only rather than ending it.
        """
        if not config.DRIVE_ENABLED:
            log.warning("Drive sync disabled in config; running local-only.")
            return

        uploader = DriveUploader(credentials_dir=config.CREDENTIALS_DIR)
        try:
            uploader.authenticate()
            self._drive_folder_id = uploader.get_or_create_folder(
                config.DRIVE_FOLDER_NAME
            )
        except Exception as e:
            log.warning("Drive unavailable (%s); running local-only.", e)
            return

        if self._drive_folder_id is None:
            log.warning(
                "Could not resolve the Drive folder %r; uploading to the "
                "Drive root instead.",
                config.DRIVE_FOLDER_NAME,
            )
        self.uploader = uploader
        log.info("Drive ready (folder %r).", config.DRIVE_FOLDER_NAME)

    def _open_session(self) -> None:
        self.transcripts = TranscriptManager(
            transcripts_dir=config.TRANSCRIPTS_DIR,
            include_timestamps=config.INCLUDE_TIMESTAMPS,
        )
        log.info("Session transcript: %s", self.transcripts.session_path)

    def _start_worker(self) -> None:
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="transcribe",
            daemon=True,
        )
        self._worker.start()

    def _queue_pending_chunks(self) -> None:
        """Fold any chunks orphaned by a previous run into this session."""
        if not config.RESUME_PENDING_CHUNKS:
            return
        pending = _pending_chunk_files(config.TEMP_AUDIO_DIR)
        if not pending:
            return
        log.info(
            "Found %d pending chunk(s) from a previous run; transcribing "
            "them into this session first.",
            len(pending),
        )
        for path in pending:
            self._queue.put(path)

    def _start_microphone(self) -> None:
        self.recorder = MicrophoneRecorder(
            output_dir=config.TEMP_AUDIO_DIR,
            chunk_interval=config.CHUNK_INTERVAL_SECONDS,
            sample_rate=config.SAMPLE_RATE,
            channels=config.CHANNELS,
            chunk_size=config.FRAMES_PER_BUFFER,
            on_chunk_ready=self._on_chunk_ready,
        )
        self.recorder.start()

        # The stream is opened on the recording thread, so wait for it to
        # actually come up before declaring the pipeline live — a run that
        # silently records nothing is the failure worth catching loudest.
        if not self.recorder.wait_until_started(timeout=15.0):
            raise RuntimeError("the microphone did not start within 15s")
        if not self.recorder.is_active():
            raise RuntimeError(
                f"the microphone failed to start: {self.recorder.error}"
            )

        log.info(
            "Microphone live — %.0fs chunks at %d Hz.",
            config.CHUNK_INTERVAL_SECONDS,
            config.SAMPLE_RATE,
        )

    # --- recording thread ----------------------------------------------------

    def _on_chunk_ready(self, audio_path: str) -> None:
        """
        Called by the recorder the instant a chunk closes. Runs on the
        recording thread, so it does nothing but hand the path over.
        """
        self._queue.put(audio_path)
        backlog = self._queue.qsize()
        if backlog > 1:
            log.info(
                "Chunk closed: %s (%d waiting — transcription is behind)",
                os.path.basename(audio_path),
                backlog,
            )
        else:
            log.info("Chunk closed: %s", os.path.basename(audio_path))

    # --- transcription thread ------------------------------------------------

    def _worker_loop(self) -> None:
        while True:
            audio_path = self._queue.get()
            try:
                if audio_path is None:
                    return
                self._process_chunk(audio_path)
            except Exception:
                # One bad chunk must not end the session.
                log.exception("Failed to process %s", audio_path)
            finally:
                self._queue.task_done()

    def _process_chunk(self, audio_path: str) -> None:
        """transcribe -> append -> sync -> delete, for one closed chunk."""
        name = os.path.splitext(os.path.basename(audio_path))[0]
        started = time.monotonic()

        text = self.transcriber.transcribe_chunk(audio_path)
        elapsed = time.monotonic() - started

        if text:
            # The per-chunk file is written first so the text has landed on
            # disk before the append and upload are attempted.
            self.transcripts.write_chunk_transcript(name, text)
            self.transcripts.append(text, chunk_name=name)
            log.info(
                "Transcribed %s in %.1fs (%d chars).", name, elapsed, len(text)
            )
            self._sync_to_drive()
        else:
            log.info(
                "Transcribed %s in %.1fs — silence, nothing appended.",
                name,
                elapsed,
            )

        self._cleanup_chunk(audio_path, name)
        self._chunks_done += 1

    def _sync_to_drive(self) -> None:
        """
        Push the whole session transcript, overwriting the same Drive file
        every time so the session stays one document with a revision history.
        """
        if self.uploader is None:
            return

        first_upload = self._drive_file_id is None
        file_id = self.uploader.upload_or_update(
            self.transcripts.session_path,
            file_id=self._drive_file_id,
            folder_id=self._drive_folder_id,
        )

        if file_id:
            self._drive_file_id = file_id
            log.info(
                "Drive %s (id %s).",
                "upload complete" if first_upload else "updated",
                file_id,
            )
        else:
            # Nothing is lost: the session file holds the full transcript, so
            # the next chunk's sync re-sends everything appended so far.
            log.warning("Drive sync failed; retrying on the next chunk.")

    def _cleanup_chunk(self, audio_path: str, name: str) -> None:
        """
        Drop the local chunk files. The master session transcript is the only
        thing kept, and it already contains this chunk's text.
        """
        if config.DELETE_AUDIO_AFTER_TRANSCRIBE:
            try:
                os.remove(audio_path)
            except OSError as e:
                log.warning("Could not delete %s: %s", audio_path, e)

        if config.DELETE_CHUNK_TRANSCRIPT_AFTER_UPLOAD:
            self.transcripts.delete_chunk_transcript(name)

    # --- shutdown ------------------------------------------------------------

    def request_stop(self) -> None:
        self._stop_requested.set()

    def wait(self) -> None:
        """Idle on the main thread until a stop is requested."""
        while not self._stop_requested.wait(timeout=0.5):
            pass

    def shutdown(self) -> None:
        """
        Stop capture, then let the worker finish the backlog so the tail of
        the conversation still reaches the transcript and Drive.
        """
        log.info("Stopping...")

        # stop() flushes the partial final chunk, which reaches the queue
        # through the same callback as every other chunk.
        if self.recorder is not None:
            self.recorder.stop()

        if self._worker is not None:
            backlog = self._queue.qsize()
            if backlog:
                log.info("Draining %d queued chunk(s)...", backlog)
            self._queue.put(None)
            self._worker.join()
            self._worker = None

        if self.recorder is not None:
            self.recorder.terminate()
            self.recorder = None

        if self.transcripts is not None:
            log.info(
                "Session transcript holds %d chunk(s): %s",
                self.transcripts.chunks_appended,
                self.transcripts.session_path,
            )
        log.info("Stopped after processing %d chunk(s).", self._chunks_done)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(threadName)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    threading.current_thread().name = "main"

    pipeline = TranscriptionPipeline()

    def handle_signal(signum, _frame):
        # Restore the default handler so a second Ctrl+C aborts immediately
        # instead of waiting for the backlog to drain.
        signal.signal(signum, signal.SIG_DFL)
        log.info(
            "Stop requested (%s) — press Ctrl+C again to abort the drain.",
            signal.Signals(signum).name,
        )
        pipeline.request_stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        pipeline.start()
    except Exception:
        log.exception("Startup failed.")
        pipeline.shutdown()
        raise SystemExit(1)

    log.info("Recording. Press Ctrl+C to stop.")
    try:
        pipeline.wait()
    finally:
        pipeline.shutdown()


if __name__ == "__main__":
    main()
