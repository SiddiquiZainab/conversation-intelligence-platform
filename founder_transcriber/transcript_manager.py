"""
On-disk transcript state for a single recording session.
"""

import os
import threading
from datetime import datetime
from typing import Optional


class TranscriptManager:
    """
    Owns the transcript files for one recording session.

    Two kinds of file are produced:

      * one master session transcript, appended to as each chunk is
        transcribed. This is the source of truth: it is kept locally and
        re-uploaded to Drive after every append.
      * one small per-chunk transcript, written before the append as a
        durability step, then deleted once the chunk has been folded in.

    append() is called from the transcription worker thread, so writes are
    guarded by a lock and flushed to disk before returning — the uploader
    reads the same file immediately afterwards and must never see a
    half-written line.
    """

    def __init__(
        self,
        transcripts_dir: str = "transcripts",
        session_name: Optional[str] = None,
        include_timestamps: bool = True,
    ):
        self.transcripts_dir = transcripts_dir
        self.include_timestamps = include_timestamps

        os.makedirs(self.transcripts_dir, exist_ok=True)

        started = datetime.now()
        if session_name is None:
            session_name = f"session_{started.strftime('%Y%m%d_%H%M%S')}"
        self.session_name = session_name

        self._session_path = os.path.join(self.transcripts_dir, f"{session_name}.txt")
        self._lock = threading.Lock()
        self._chunks_appended = 0

        # Create the file up front so the first upload has something to send
        # even if the first chunk turns out to be silence.
        if not os.path.exists(self._session_path):
            header = (
                f"# Founder Transcriber session\n"
                f"# Started {started.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            )
            self._write(header, mode="w")

    # --- paths ---------------------------------------------------------------

    @property
    def session_path(self) -> str:
        """Absolute path of the master session transcript."""
        return self._session_path

    @property
    def chunks_appended(self) -> int:
        return self._chunks_appended

    def chunk_transcript_path(self, chunk_name: str) -> str:
        """Path of the per-chunk transcript for a chunk stem (no extension)."""
        return os.path.join(self.transcripts_dir, f"{chunk_name}.txt")

    # --- writing -------------------------------------------------------------

    def _write(self, text: str, mode: str = "a") -> None:
        with open(self._session_path, mode, encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

    @staticmethod
    def _chunk_timestamp(chunk_name: Optional[str]) -> datetime:
        """
        Recover the wall-clock time a chunk started from its filename
        (chunk_YYYYMMDD_HHMMSS_ffffff), falling back to now.
        """
        if chunk_name:
            parts = chunk_name.split("_")
            if len(parts) >= 3:
                try:
                    return datetime.strptime(f"{parts[1]}_{parts[2]}", "%Y%m%d_%H%M%S")
                except ValueError:
                    pass
        return datetime.now()

    def write_chunk_transcript(self, chunk_name: str, text: str) -> str:
        """Write the standalone per-chunk transcript and return its path."""
        path = self.chunk_transcript_path(chunk_name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        return path

    def append(self, text: str, chunk_name: Optional[str] = None) -> None:
        """
        Append one chunk's text to the master session transcript.

        Empty text is ignored so stretches of silence do not pad the file
        with blank timestamped lines.
        """
        text = text.strip()
        if not text:
            return

        if self.include_timestamps:
            stamp = self._chunk_timestamp(chunk_name).strftime("%H:%M:%S")
            entry = f"[{stamp}] {text}\n"
        else:
            entry = f"{text}\n"

        with self._lock:
            self._write(entry)
            self._chunks_appended += 1

    # --- cleanup -------------------------------------------------------------

    def delete_chunk_transcript(self, chunk_name: str) -> bool:
        """Remove the per-chunk transcript. True if a file was deleted."""
        path = self.chunk_transcript_path(chunk_name)
        try:
            os.remove(path)
            return True
        except FileNotFoundError:
            return False

    # --- reading -------------------------------------------------------------

    def read_session(self) -> str:
        try:
            with open(self._session_path, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            return ""
