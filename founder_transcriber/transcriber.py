
import os
from datetime import datetime
from typing import List, Optional

from faster_whisper import WhisperModel


class AudioTranscriber:
    """
    Transcribes WAV audio chunks from a directory using faster-whisper.
    Processes files in chronological order based on filename timestamps.
    """

    def __init__(
        self,
        model_name: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )

    def _get_sorted_chunk_files(self, audio_dir: str) -> List[str]:
        """
        Get all WAV files from the directory, sorted by filename timestamp.
        Filenames are expected to follow the pattern: chunk_YYYYMMDD_HHMMSS_ffffff.wav
        """
        files = [
            f for f in os.listdir(audio_dir)
            if f.startswith("chunk_") and f.endswith(".wav")
        ]
        files.sort()
        return [os.path.join(audio_dir, f) for f in files]

    def transcribe_chunk(self, audio_path: str) -> str:
        """
        Transcribe a single audio file and return the text.
        """
        segments, _ = self.model.transcribe(audio_path)
        text = " ".join(segment.text.strip() for segment in segments)
        return text.strip()

    def transcribe_directory(self, audio_dir: str, output_dir: str = "transcripts") -> List[str]:
        """
        Transcribe all WAV chunks in the directory in order.
        Returns a list of transcriptions, one per chunk.
        Optionally saves each transcript to output_dir.
        """
        chunk_files = self._get_sorted_chunk_files(audio_dir)
        transcripts = []
        os.makedirs(output_dir, exist_ok=True)

        for audio_path in chunk_files:
            text = self.transcribe_chunk(audio_path)
            transcripts.append(text)

            base_name = os.path.splitext(os.path.basename(audio_path))[0]
            transcript_path = os.path.join(output_dir, f"{base_name}.txt")
            with open(transcript_path, "w", encoding="utf-8") as f:
                f.write(text)

        return transcripts

    def transcribe_latest(self, audio_dir: str) -> Optional[str]:
        """
        Returns None if no chunks are found.
        """
        chunk_files = self._get_sorted_chunk_files(audio_dir)
        if not chunk_files:
            return None
        return self.transcribe_chunk(chunk_files[-1])
