"""
Central configuration for the Founder Transcriber pipeline.

All paths are resolved against this package directory so the pipeline behaves
the same whether it is launched from the repo root or from inside the package.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Audio capture -----------------------------------------------------------
TEMP_AUDIO_DIR = os.path.join(BASE_DIR, "temp_audio")

# Seconds of audio per chunk. The flow calls for 30-60s: shorter means the
# transcript appears sooner, longer means Whisper has more context to work with.
CHUNK_INTERVAL_SECONDS = 30.0

SAMPLE_RATE = 16000       # what Whisper expects; avoids a resample step
CHANNELS = 1
FRAMES_PER_BUFFER = 1024

# --- Transcription -----------------------------------------------------------
WHISPER_MODEL = "base"    # tiny | base | small | medium | large-v3
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

# --- Transcript storage ------------------------------------------------------
TRANSCRIPTS_DIR = os.path.join(BASE_DIR, "transcripts")

# Prefix a timestamp to each appended chunk in the master session transcript.
INCLUDE_TIMESTAMPS = True

# --- Google Drive ------------------------------------------------------------
CREDENTIALS_DIR = os.path.join(BASE_DIR, "credentials")

# Set False to run fully local (still records, transcribes and appends).
DRIVE_ENABLED = True

# Drive folder the session transcript lives in; created on first run.
DRIVE_FOLDER_NAME = "Founder Transcripts"

# --- Cleanup -----------------------------------------------------------------
# Chunk audio is bulky (~1MB per 30s) and worthless once transcribed.
DELETE_AUDIO_AFTER_TRANSCRIBE = True

# The per-chunk .txt is a durability stepping stone; the master session
# transcript is the thing that is kept and uploaded.
DELETE_CHUNK_TRANSCRIPT_AFTER_UPLOAD = True

# --- Recovery ----------------------------------------------------------------
# Pick up chunks left in temp_audio/ by a previous run that died mid-flight.
RESUME_PENDING_CHUNKS = True
