import os
import time
import wave

from founder_transcriber.recorder import MicrophoneRecorder


def main():
    output_dir = "founder_transcriber/temp_audio"
    os.makedirs(output_dir, exist_ok=True)

    recorder = MicrophoneRecorder(
        output_dir=output_dir,
        chunk_interval=30.0,  # 30-second chunks
        sample_rate=16000,
        channels=1,
    )

    print("Starting recording for 90 seconds...")
    recorder.start()

    time.sleep(90)

    print("Stopping recording...")
    recorder.stop()
    recorder.terminate()

    files = sorted(f for f in os.listdir(output_dir) if f.endswith(".wav"))
    print(f"Generated {len(files)} WAV file(s):")
    for f in files:
        path = os.path.join(output_dir, f)
        with wave.open(path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            duration = frames / float(rate)
        print(f" - {f}: {duration:.2f}s, {rate} Hz")


if __name__ == "__main__":
    main()