"""Offline wake gate: two claps, then “Hey TINT”."""
from __future__ import annotations

import importlib.util
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable

SAMPLE_RATE = 16000
MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
WAKE_PHRASES = ("hey tint", "hey tent")
_MIN_CLAP_GAP = 0.12
_MAX_CLAP_GAP = 1.5
_CLAP_DEBOUNCE = 0.10
_WAKE_WINDOW = 7.0


def model_dir() -> Path:
    override = os.environ.get("TINT_VOSK_MODEL_DIR")
    if override:
        return Path(override).expanduser()
    root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share")
    return root / "TINT" / "models" / MODEL_NAME


def is_installed() -> bool:
    try:
        return importlib.util.find_spec("vosk") is not None
    except (ImportError, ValueError):
        return False


def is_ready() -> bool:
    path = model_dir()
    return is_installed() and all((path / rel).is_file() for rel in (
        "am/final.mdl", "conf/mfcc.conf", "graph/HCLG.fst"))


class ClapGate:
    """Detect a clap pair from short local PCM frames; never stores audio."""

    def __init__(self, duration: float = _WAKE_WINDOW):
        self.duration = duration
        self._first: float | None = None
        self._last = -100.0
        self._until = -100.0
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._first = None
            self._last = self._until = -100.0

    def armed(self, at: float | None = None) -> bool:
        at = time.monotonic() if at is None else at
        with self._lock:
            if self._until > -50 and at > self._until:
                self._until = -100.0
                self._first = None
            return at <= self._until

    def feed(self, frame, at: float | None = None) -> str | None:
        at = time.monotonic() if at is None else at
        try:
            samples = [int(value) for value in frame]
        except TypeError:
            samples = [int(frame)]
        if not samples:
            return None
        absolute = [abs(value) for value in samples]
        mean_abs = sum(absolute) / len(absolute)
        peak = max(absolute)
        sharp = peak >= 1600 and peak / max(1.0, mean_abs) >= 2.2
        with self._lock:
            if self._until > -50 and at > self._until:
                self._until = -100.0
                self._first = None
            if not sharp or at - self._last < _CLAP_DEBOUNCE:
                return None
            self._last = at
            if self._first is not None and _MIN_CLAP_GAP <= at - self._first <= _MAX_CLAP_GAP:
                self._first = None
                self._until = at + self.duration
                return "armed"
            self._first = at
            return "first"


def install_and_download(logger: Callable[[str], None] = print,
                         notify: Callable[[str], None] | None = None) -> tuple[bool, str]:
    """Install Vosk and its small English model when the user enables wake."""
    tell = notify or (lambda _message: None)
    try:
        if not is_installed():
            logger("Wake: installing offline speech support.")
            tell("Installing offline wake support.")
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", "vosk"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=180,
            )
            if result.returncode:
                detail = (result.stderr or result.stdout or "Install failed.").strip().splitlines()
                return False, detail[-1][:180]

        if not is_ready():
            target = model_dir()
            target.parent.mkdir(parents=True, exist_ok=True)
            logger("Wake: downloading 40 MB offline English model.")
            tell("Downloading offline wake model (40 MB).")
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as temp:
                archive = Path(temp.name)
            try:
                request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "TINT/1.0"})
                with urllib.request.urlopen(request, timeout=90) as response, archive.open("wb") as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
                with zipfile.ZipFile(archive) as zipped:
                    root = target.parent.resolve()
                    for member in zipped.infolist():
                        name = PurePosixPath(member.filename)
                        if name.is_absolute() or ".." in name.parts:
                            return False, "Wake model archive had an unsafe path."
                        destination = (target.parent / Path(*name.parts)).resolve()
                        if root not in destination.parents and destination != root:
                            return False, "Wake model archive escaped its install folder."
                    zipped.extractall(target.parent)
            finally:
                archive.unlink(missing_ok=True)
        if not is_ready():
            return False, "Offline wake model is incomplete. Try setup again."
        return True, "Offline wake ready. Clap twice, then say Hey TINT."
    except Exception as exc:
        return False, f"Wake setup failed: {type(exc).__name__}. Try again."


class WakeWordDetector:
    """Local clap and Vosk detector. Nothing is sent over the network."""

    def __init__(self, on_detect: Callable[[], None],
                 logger: Callable[[str], None] = print,
                 notify: Callable[[str], None] | None = None):
        self._on_detect = on_detect
        self._logger = logger
        self._notify = notify or (lambda _message: None)
        self._queue: queue.Queue = queue.Queue(maxsize=8)
        self._claps = ClapGate()
        self._thread: threading.Thread | None = None
        self._running = False
        self._ready = False
        self._model = None
        self._reset_pending = False

    def start(self) -> bool:
        if self._running:
            return True
        if not is_ready():
            self._notify("Offline wake model missing. Open setup and install wake support.")
            return False
        try:
            from vosk import Model
            self._model = Model(str(model_dir()))
        except Exception as exc:
            self._logger(f"Wake model load failed: {exc}")
            self._notify("Offline wake model could not load. Reinstall wake support.")
            return False
        self._running = self._ready = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="TintWakeThread")
        self._thread.start()
        self._logger("Wake ready: clap twice, then say Hey TINT.")
        return True

    def stop(self) -> None:
        self._running = self._ready = False
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._model = None
        self._claps.reset()

    @property
    def ready(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self._reset_pending = True

    def feed(self, frame_int16) -> None:
        if not self._running:
            return
        try:
            data = frame_int16[:, 0].copy() if getattr(frame_int16, "ndim", 1) > 1 else frame_int16.copy()
            event = self._claps.feed(data)
            if event == "first":
                self._notify("One clap heard. Clap once more.")
            elif event == "armed":
                self._notify("Clap pair heard. Say Hey TINT.")
            self._queue.put_nowait((data, time.monotonic()))
        except queue.Full:
            pass
        except Exception as exc:
            self._logger(f"Wake audio frame dropped: {exc}")

    def _loop(self) -> None:
        import numpy as np
        from vosk import KaldiRecognizer

        recognizer = KaldiRecognizer(self._model, SAMPLE_RATE,
                                     json.dumps([*WAKE_PHRASES, "[unk]"]))
        while self._running:
            try:
                item = self._queue.get()
                if item is None or not self._running:
                    break
                frame, captured_at = item
                if self._reset_pending:
                    self._reset_pending = False
                    self._claps.reset()
                    recognizer = KaldiRecognizer(self._model, SAMPLE_RATE,
                                                 json.dumps([*WAKE_PHRASES, "[unk]"]))
                if not self._claps.armed(captured_at):
                    continue
                pcm = np.asarray(frame, dtype=np.int16).tobytes()
                if recognizer.AcceptWaveform(pcm):
                    heard = json.loads(recognizer.Result()).get("text", "")
                    recognizer = KaldiRecognizer(self._model, SAMPLE_RATE,
                                                 json.dumps([*WAKE_PHRASES, "[unk]"]))
                else:
                    heard = json.loads(recognizer.PartialResult()).get("partial", "")
                normalized = " ".join("".join(c.lower() if c.isalpha() else " "
                                                for c in heard).split())
                if normalized in WAKE_PHRASES:
                    self._drain()
                    self._claps.reset()
                    recognizer = KaldiRecognizer(self._model, SAMPLE_RATE,
                                                 json.dumps([*WAKE_PHRASES, "[unk]"]))
                    self._on_detect()
            except Exception as exc:
                self._logger(f"Wake recognition error: {exc}")

    def _drain(self) -> None:
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
