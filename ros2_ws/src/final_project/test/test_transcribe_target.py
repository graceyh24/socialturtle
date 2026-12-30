import sys
from types import SimpleNamespace

import numpy as np

from final_project.transcribe_target import MicrophoneTranscriber


def test_records_each_reply_and_reuses_whisper_model(monkeypatch):
    events = []
    replies = [" a green shirt ", ""]
    settings = dict(device="laptop_mic", samplerate=16000, channels=1, dtype="float32")

    def check_input_settings(**options):
        assert options == settings

    class InputStream:
        def __init__(self, **options):
            assert options == settings

        def __enter__(self):
            events.append("open")
            return self

        def __exit__(self, *_):
            events.append("close")

        def read(self, frames):
            assert frames == 16000
            events.append("record")
            return np.zeros((frames, 1), dtype=np.float32), False

    class WhisperModel:
        def __init__(self, *args, **options):
            events.append("load")

        def transcribe(self, samples, **options):
            assert samples.shape == (16000,)
            assert options["vad_filter"]
            events.append("transcribe")
            return [SimpleNamespace(text=replies.pop(0))], None

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        InputStream=InputStream, check_input_settings=check_input_settings
    ))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=WhisperModel))
    recorder = MicrophoneTranscriber(seconds=1)

    def notify():
        events.append("listening")

    assert recorder.record(notify) == "a green shirt"
    assert recorder.record(notify) == ""
    turn = ["open", "listening", "record", "close", "transcribe"]
    assert events == ["load", *turn, *turn]
