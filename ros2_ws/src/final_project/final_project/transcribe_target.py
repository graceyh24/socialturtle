"""Read spoken target descriptions from the microphone with Faster Whisper."""

import argparse
import math
import sys


SAMPLE_RATE = 16_000
DEFAULT_DEVICE = "laptop_mic"
DEFAULT_SECONDS = 5.0
DEFAULT_MODEL = "base.en"


class MicrophoneTranscriber:
    """Load the model on first use and reuse it for subsequent replies."""

    def __init__(self, device=DEFAULT_DEVICE, seconds=DEFAULT_SECONDS, model=DEFAULT_MODEL):
        if not math.isfinite(seconds) or seconds < 1:
            raise ValueError("Recording length must be at least 1 second")
        self.device = device
        self.seconds = seconds
        self.model_name = model
        self._model = None

    @property
    def stream_settings(self):
        return dict(device=self.device, samplerate=SAMPLE_RATE, channels=1, dtype="float32")

    def load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name, device="cpu", compute_type="int8", cpu_threads=2
            )

    def wake_words(self, samples, phrase):
        segments, _ = self._model.transcribe(
            samples, vad_filter=True, beam_size=3, word_timestamps=True,
            condition_on_previous_text=False, temperature=0.0, hotwords=phrase,
        )
        return [word for segment in segments for word in (segment.words or [])]

    def transcribe(self, samples):
        segments, _ = self._model.transcribe(samples, vad_filter=True, beam_size=3)
        return " ".join(" ".join(segment.text for segment in segments).split())

    def record(self, on_listening):
        import sounddevice as sd

        settings = self.stream_settings
        sd.check_input_settings(**settings)
        self.load()
        with sd.InputStream(**settings) as stream:
            on_listening()
            samples, overflowed = stream.read(round(self.seconds * SAMPLE_RATE))
        if overflowed:
            raise RuntimeError("The microphone dropped audio")

        return self.transcribe(samples[:, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Audio input device")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="Recording length")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Faster Whisper model or path")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 1:
        parser.error("--seconds must be at least 1")

    def prompt():
        print(f"Speak your target description now ({args.seconds:g} seconds).",
              file=sys.stderr, flush=True)

    try:
        transcriber = MicrophoneTranscriber(args.device, args.seconds, args.model)
        print(f"Loading Faster Whisper model {args.model}…", file=sys.stderr)
        text = transcriber.record(prompt)
    except Exception as exc:
        parser.exit(1, f"Could not transcribe the target description: {exc}\n")

    if not text:
        parser.exit(1, "No speech was detected. Try again and speak after the prompt.\n")
    print(text)
