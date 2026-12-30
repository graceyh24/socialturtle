from threading import Thread
from types import SimpleNamespace
import sys

import numpy as np

from final_project.transcribe_target import SAMPLE_RATE
from final_project.voice_listener import (
    AudioHistory, VoiceListener, command_was_cut_off, wake_phrase_end,
)


def word(text, end):
    return SimpleNamespace(word=text, end=end)


def feed(history, count, value):
    for _ in range(count):
        history.append(np.full(SAMPLE_RATE // 4, value, dtype=np.float32))


def test_wake_phrase_accepts_word_splits_and_punctuation():
    words = [word("Hey,", 0.3), word("turtle", 0.6), word("bot!", 0.9)]
    assert wake_phrase_end(words, "HEY TurtleBot") == 0.9
    assert wake_phrase_end(words, "hey Beatrice") is None
    assert wake_phrase_end([word("Haystack", 0.7)], "hay") is None


def test_command_cut_off_requires_an_unfinished_phrase():
    assert command_was_cut_off("Hey, Turtlebot, I am the person in the...")
    assert command_was_cut_off("Follow the person wearing…")
    assert not command_was_cut_off("Follow the person in the green shirt...")
    assert not command_was_cut_off("The person holding a sign that says THE.")


def test_wake_command_and_prompted_reply_use_the_same_audio_history():
    matches = []
    recordings = []

    def wake_words(samples, phrase):
        assert phrase == "hey Beatrice"
        matches.append(len(samples))
        return [word("Hey", 0.2), word("Beatrice", 0.5)]

    def transcribe(samples):
        recordings.append(samples)
        return "green shirt"

    listener = VoiceListener(
        SimpleNamespace(seconds=1, wake_words=wake_words, transcribe=transcribe),
        "hey Beatrice",
    )
    history = AudioHistory(11)
    worker = Thread(target=listener._listen, args=(history,), daemon=True)
    listener._thread = worker
    worker.start()
    try:
        assert listener.events.get(timeout=3).kind == "ready"
        feed(history, 4, 0.2)
        assert listener.events.get(timeout=3).kind == "wake"
        feed(history, 4, 0.4)
        event = listener.events.get(timeout=3)
        assert (event.kind, event.text) == ("command", "green shirt")
        # Speech buffered between the wake phrase and its recognition is kept.
        assert len(recordings[0]) == SAMPLE_RATE * 3 // 2
        assert np.isclose(recordings[0][0], 0.2)

        listener.request_reply()
        assert listener.events.get(timeout=3).kind == "reply_listening"
        feed(history, 4, 0.6)
        event = listener.events.get(timeout=3)
        assert (event.kind, event.text) == ("reply", "green shirt")
        assert len(recordings[1]) == SAMPLE_RATE
        assert np.allclose(recordings[1], 0.6)
        assert len(matches) == 1
    finally:
        listener.close()
        worker.join(timeout=3)


def test_capture_can_use_audio_remaining_in_the_buffer():
    history = AudioHistory(0.5)
    feed(history, 2, 0.5)
    feed(history, 2, 0.8)
    assert history.read(0, SAMPLE_RATE // 4) is None
    remaining = history.read(0, SAMPLE_RATE, allow_partial=True)
    assert len(remaining) == SAMPLE_RATE // 2
    assert np.allclose(remaining, 0.8)


def test_overrun_callback_keeps_buffered_speech(monkeypatch):
    class InputStream:
        def __init__(self, **settings):
            self.callback = settings["callback"]

        def __enter__(self):
            for value, overflow in [(0.2, False), (0.7, True)]:
                samples = np.full((SAMPLE_RATE // 4, 1), value, dtype=np.float32)
                self.callback(samples, len(samples), None, SimpleNamespace(input_overflow=overflow))
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        InputStream=InputStream, check_input_settings=lambda **settings: None,
    ))
    listener = VoiceListener(
        SimpleNamespace(seconds=1, load=lambda: None, stream_settings={}), "hey turtlebot"
    )
    received = []
    monkeypatch.setattr(listener, "_listen", lambda history: received.append(
        history.read(0, SAMPLE_RATE // 2)
    ))

    listener._run()

    assert np.allclose(received[0][:SAMPLE_RATE // 4], 0.2)
    assert np.allclose(received[0][SAMPLE_RATE // 4:], 0.7)
