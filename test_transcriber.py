import os

from founder_transcriber.transcriber import AudioTranscriber


def main():
    audio_dir = "founder_transcriber/temp_audio"

    if not os.path.isdir(audio_dir):
        print(f"Directory not found: {audio_dir}")
        return

    transcriber = AudioTranscriber(
        model_name="base",
        device="cpu",
        compute_type="int8",
    )

    print("Transcribing all chunks in order...")
    transcripts = transcriber.transcribe_directory(
        audio_dir,
        output_dir="founder_transcriber/transcripts",
    )

    print(f"Transcribed {len(transcripts)} chunk(s):\n")
    for i, text in enumerate(transcripts, 1):
        print(f"--- Chunk {i} ---")
        print(text)
        print()

    full_text = " ".join(t.strip() for t in transcripts if t)
    print("===== Combined transcript =====")
    print(full_text)


if __name__ == "__main__":
    main()