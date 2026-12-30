"""Continuously capture microphone audio and route wake commands and replies."""

from collections import deque
from dataclasses import dataclass
import math
from queue import SimpleQueue
import re
from threading import Event, Lock, Thread
import time

import numpy as np

from .transcribe_target import SAMPLE_RATE


DEFAULT_WAKE_PHRASE = "hey turtlebot"
BLOCK_FRAMES = SAMPLE_RATE // 4


def _compact(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def command_was_cut_off(text):
    """Identify transcripts that end mid-phrase, such as 'the person in the…'."""
    return bool(re.search(
        r"\b(?:a|an|the|in|with|wearing|and|whose|who)(?:\s*)(?:\.{3}|…)$",
        text.strip(), re.IGNORECASE,
    ))


def wake_phrase_end(words, phrase):
    """Return the detected phrase's end time, matching whole transcribed words."""
    target = _compact(phrase)
    if not target:
        return None
    tokens = [(_compact(word.word), word.end) for word in words]
    tokens = [(token, end) for token, end in tokens if token]
    for index in range(len(tokens)):
        candidate = ""
        for end_index in range(index, len(tokens)):
            token, end = tokens[end_index]
            candidate += token
            if candidate == target:
                return end
            if not target.startswith(candidate):
                break
    return None


class AudioHistory:
    """Keep a bounded in-memory window while inference runs in another thread."""

    def __init__(self, seconds):
        self._blocks = deque(maxlen=math.ceil(seconds * SAMPLE_RATE / BLOCK_FRAMES))
        self._end = 0
        self._lock = Lock()

    def append(self, samples):
        with self._lock:
            self._blocks.append((self._end, samples.copy()))
            self._end += len(samples)

    def bounds(self):
        with self._lock:
            start = self._blocks[0][0] if self._blocks else self._end
            return start, self._end

    def read(self, start, end, *, allow_partial=False):
        with self._lock:
            if not self._blocks or end > self._end:
                return None
            oldest = self._blocks[0][0]
            if start < oldest:
                if not allow_partial:
                    return None
                start = oldest
            blocks = [
                samples[max(0, start - offset):end - offset]
                for offset, samples in self._blocks
                if offset < end and offset + len(samples) > start
            ]
        return np.concatenate(blocks) if blocks else None


@dataclass(frozen=True)
class VoiceEvent:
    kind: str
    token: int
    text: str = ""


class VoiceListener:
    def __init__(self, transcriber, wake_phrase):
        self.transcriber = transcriber
        self.wake_phrase = wake_phrase.strip()
        if self.wake_phrase.casefold() == "off":
            self.wake_phrase = ""
        if self.wake_phrase and not _compact(self.wake_phrase):
            raise ValueError("wake_phrase must contain at least one word")
        self.events = SimpleQueue()
        self._state = (0, False)
        self._closed = Event()
        self._thread = None

    @property
    def token(self):
        return self._state[0]

    def _set_mode(self, clarification):
        self._state = (self.token + 1, clarification)

    def request_reply(self):
        self._set_mode(True)
        self.start()

    def cancel(self):
        self._set_mode(False)

    def start(self):
        if not self._closed.is_set() and (self._thread is None or not self._thread.is_alive()):
            self._thread = Thread(target=self._run, name="voice-listener", daemon=True)
            self._thread.start()

    def close(self):
        self._closed.set()

    def _run(self):
        history = AudioHistory(self.transcriber.seconds + 10)
        try:
            import sounddevice as sd

            self.transcriber.load()
            settings = self.transcriber.stream_settings
            sd.check_input_settings(**settings)

            def receive(indata, frames, time_info, status):
                # PortAudio can report an overrun and still deliver usable audio.
                history.append(indata[:, 0])

            with sd.InputStream(**settings, blocksize=BLOCK_FRAMES, latency=0.25, callback=receive):
                self._listen(history)
        except Exception as exc:
            if not self._closed.is_set():
                self.events.put(VoiceEvent("error", self.token, str(exc)))

    def _listen(self, history):
        previous_token = -1
        wake_after = 0
        next_check = 0
        reply_recorded = False
        while not self._closed.wait(0.1):
            token, clarification = self._state
            first, cursor = history.bounds()
            if token != previous_token:
                previous_token = token
                wake_after = cursor
                next_check = cursor + SAMPLE_RATE
                reply_recorded = False
                if not clarification:
                    self.events.put(VoiceEvent("ready", token))
            if clarification:
                if not reply_recorded:
                    reply_recorded = True
                    self.events.put(VoiceEvent("reply_listening", token))
                    self._capture(history, token, "reply", cursor, cursor)
                continue
            if not self.wake_phrase or cursor < next_check:
                continue

            next_check = cursor + SAMPLE_RATE
            start = max(first, wake_after, cursor - 3 * SAMPLE_RATE)
            samples = history.read(start, cursor)
            if samples is None or np.max(np.abs(samples)) < 0.003:
                continue
            words = self.transcriber.wake_words(samples, self.wake_phrase)
            end = wake_phrase_end(words, self.wake_phrase)
            if end is not None and token == self.token and not self._closed.is_set():
                self.events.put(VoiceEvent("wake", token))
                self._capture(history, token, "command", start + round(end * SAMPLE_RATE),
                              history.bounds()[1])
                wake_after = history.bounds()[1]
                next_check = wake_after + SAMPLE_RATE

    def _capture(self, history, token, kind, start, ready_at):
        # Include speech immediately after the phrase and allow a full response
        # window after the dashboard cue even when phrase recognition took time.
        end = max(start, ready_at) + round(self.transcriber.seconds * SAMPLE_RATE)
        deadline = time.monotonic() + self.transcriber.seconds + 3.0
        while token == self.token and not self._closed.wait(0.1):
            _, cursor = history.bounds()
            if cursor < end:
                if time.monotonic() < deadline:
                    continue
                if cursor <= ready_at:
                    self.events.put(VoiceEvent(f"{kind}_error", token, "Microphone stream timed out"))
                    return
            samples = history.read(start, min(cursor, end), allow_partial=True)
            try:
                text = self.transcriber.transcribe(samples) if samples is not None else ""
                event = VoiceEvent(kind, token, text)
            except Exception as exc:
                event = VoiceEvent(f"{kind}_error", token, str(exc))
            if token == self.token and not self._closed.is_set():
                self.events.put(event)
            return
