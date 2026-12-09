"""Small speech window for any agent terminal.

Open http://127.0.0.1:8101/ and keep the browser window narrow.
Record in the page. Whisper large-v3-turbo int8 transcribes on the NPU.
Copy the text and paste it into Grok, Claude, or Codex.
Hearing uses Whisper on the NPU, in its own process. That process stays up
while you are recording, then exits after a few quiet minutes so the NPU
memory comes back. Speaking builds one Kokoro clip on CPU
cores 12-19, then plays it straight through. When no language model holds
the graphics chip, every other piece is built there and joined back in order.
Kokoro is not compiled on the NPU: that compile stops on a missing LSTM kernel.
Clear and a new Speak drop the old clip. Building waits only at 100 C.
"""

from __future__ import annotations

import faulthandler
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import settings

if os.name == "nt" and not sys.flags.utf8_mode:      # Windows: files and pipes must be UTF-8
    os.environ["PYTHONUTF8"] = "1"
    if __name__ == "__main__":
        raise SystemExit(subprocess.call([sys.executable, *sys.argv]))

HOST = "127.0.0.1"
PORT = settings.PORT
HERE = Path(__file__).resolve().parent
HTML = (HERE / "pad.html").read_text(encoding="utf-8")
WHISPER = settings.MODELS / "whisper-large-v3-turbo-int8-ov"
# STT device switch: the NPU where Linux shows one, else the CPU. When the NPU is busy (e.g. a batch transcription),
# start the pad with PAD_STT_DEVICE=CPU to fall back to CPU. Turn off later by unsetting it.
import os as _os
STT_DEVICE = _os.environ.get("PAD_STT_DEVICE", "NPU" if _os.path.exists("/dev/accel/accel0") else "CPU").upper()

CACHE = settings.MODELS / ".npucache"
SAY = HERE / "say.py"
HOT_C = 100.0
E_CORES = "12-19"
# Host RAM that must be free before Whisper loads. The model file is 790 MB.
# Loaded, the NPU holds about 2.1 GB and the worker peaked near 3.4 GB, mostly file cache.
# 3 GB free is enough for that spike. 4 GB was a cushion, not the size of the model.
MIN_FREE_MB = 3072
MAX_SECONDS = 900
MAX_BYTES = 40_000_000

PIPE = None
LOCK = threading.Lock()
# Whisper stays in a child process. Killing that child is what gives the RAM back.
# OpenVINO does not release the NPU allocation reliably inside this process.
HEAR_IDLE_S = 300   # unload Whisper after 5 min unused (reload measured 2-6 s on xe, 2026-11-27)
HEAR_PROC: subprocess.Popen | None = None
HEAR_BUSY = False
HEAR_USED = 0.0
HEAR_STATE = threading.Lock()
# Whisper stays warm once loaded: the idle reaper is off (reloads took 17-137 s under load).
HEAR_PERSIST = False
HEAR_IO = threading.Lock()  # one conversation with the worker at a time (load or hear)
STT_READY = False
STT_LOADING = False
STT_LOAD_S: float | None = None
STT_ERROR = ""
SPEAK_GEN = 0
SPEAK_REQUEST = 0
SPOKEN_TEXT = ""
SPEAK_PROC: subprocess.Popen | None = None
SPEAK_GUARD = threading.Lock()
LAST_MP3: Path | None = None
PROGRESS = ("idle", 0, 0)


class PadError(Exception):
    pass


def _end(proc, hard: bool = False) -> None:
    """Stop a helper process. Windows has no process groups or SIGKILL."""
    if hasattr(os, "killpg"):
        os.killpg(proc.pid, signal.SIGKILL if hard else signal.SIGTERM)
    elif hard:
        proc.kill()
    else:
        proc.terminate()


def package_c() -> float | None:
    root = Path("/sys/class/hwmon")
    if not root.is_dir():
        return None
    for hw in root.iterdir():
        name = hw / "name"
        if not name.is_file() or name.read_text().strip() != "coretemp":
            continue
        for label in hw.glob("temp*_label"):
            if label.read_text().strip() != "Package id 0":
                continue
            raw = hw / label.name.replace("_label", "_input")
            return int(raw.read_text().strip()) / 1000.0
    return None


def mem_available_mb() -> int:
    if not Path("/proc/meminfo").exists():
        return 1_000_000                   # not Linux: do not block on memory
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def _speech_doc() -> dict:
    try:
        return json.loads(SPEECH_STATE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, NameError):
        return {}


def _last_tts_device() -> str:
    return str(_speech_doc().get("tts_device") or "not tried")


def _speech_state() -> str:
    return str(_speech_doc().get("state") or "idle")


SPEAK_MARK = (0, 0.0)
HEAR_AUDIO_S = 0.0


def set_mark(words: int, started: float) -> None:
    global SPEAK_MARK
    SPEAK_MARK = (words, started)


def set_hear_audio(seconds: float) -> None:
    global HEAR_AUDIO_S
    HEAR_AUDIO_S = seconds


def set_progress(phase: str, done: int, total: int) -> None:
    global PROGRESS, HEAR_AUDIO_S
    PROGRESS = (phase, done, total)
    if phase == "idle":
        set_mark(0, 0.0)
        HEAR_AUDIO_S = 0.0


def note_progress(note: str) -> None:
    phase, done, total = PROGRESS
    if note == "loading voice":
        set_progress("loading", 0, total)
    elif note.startswith("pieces "):
        try:
            total = int(note.split()[1])
        except (IndexError, ValueError):
            return
        set_progress("making", 0, total)
    elif note.startswith("made "):
        try:
            done_s, total_s = note.split()[1].split("/")
            set_progress("making", int(done_s), int(total_s))
        except (IndexError, ValueError):
            return
    elif note.startswith("paused at"):
        set_progress("paused", done, total)


def status() -> dict:
    temp = package_c()
    phase, done, total = PROGRESS
    words, started = SPEAK_MARK
    elapsed = round(time.time() - started, 2) if started else 0
    return {
        "temp_c": temp,
        "stt": "whisper-large-v3-turbo-int8",
        "stt_device": STT_DEVICE,
        "stt_loaded": _hear_alive() and STT_READY,
        "stt_ready": _hear_alive() and STT_READY,
        "stt_loading": STT_LOADING,
        "stt_load_s": STT_LOAD_S,
        "stt_error": STT_ERROR,
        "tts": "Kokoro-82M-int8",
        "tts_device": _last_tts_device(),
        "state": _speech_state(),
        "detail": str(_speech_doc().get("last_job", {}).get("detail") or ""),
        "model_on_disk": WHISPER.is_dir(),
        "hot": temp is not None and temp >= HOT_C,
        "clip": LAST_MP3 is not None and LAST_MP3.is_file(),
        "clip_id": int(LAST_MP3.stat().st_mtime) if LAST_MP3 is not None and LAST_MP3.is_file() else 0,
        "speak_gen": SPEAK_REQUEST,
        "spoken": SPOKEN_TEXT,
        "phase": phase,
        "made": done,
        "pieces": total,
        "words": words,
        "elapsed_s": elapsed,
        "audio_s": round(HEAR_AUDIO_S, 1),
        "queue": len(QUEUE),
        "busy": busy_state()[0],
    }


def _trim() -> None:
    """Hand freed heap back to the OS. Each request runs on its own thread, so glibc keeps
    per-thread arenas full of old audio buffers; without this the pad grew to 4+ GB."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def decode_audio(blob: bytes):
    import numpy as np

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
        ],
        input=blob,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        tail = detail[-1][:240] if detail else "ffmpeg produced no audio"
        try:  # debug: keep the last few undecodable blobs for diagnosis
            Path(tempfile.gettempdir(), "pad-bad-last.webm").write_bytes(blob)
        except Exception:
            pass
        raise PadError(tail)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def whisper():
    global PIPE
    if PIPE is not None:
        return PIPE
    temp = package_c()
    if temp is not None and temp >= HOT_C:
        raise PadError(f"Package is {temp:.0f} C. Wait until it is under {HOT_C:.0f} C.")
    free = mem_available_mb()
    if free < MIN_FREE_MB:
        raise PadError(f"Only {free} MB of RAM is free. Transcription needs {MIN_FREE_MB} MB.")
    if not WHISPER.is_dir():
        raise PadError(f"Whisper model not found: {WHISPER}")
    import openvino_genai as og

    started = time.time()
    # word_timestamps=True lets speaker labels switch mid-sentence; measured same speed when words aren't asked for.
    # Its NPU blob lives in its own cache dir (first compile ~2 min, done 2026-11-28).
    PIPE = og.WhisperPipeline(str(WHISPER), STT_DEVICE, word_timestamps=True, CACHE_DIR=str(CACHE) + "-words")
    print(f"whisper ready on {STT_DEVICE} in {time.time() - started:.1f}s", file=sys.stderr, flush=True)
    return PIPE


def _hear_alive() -> bool:
    proc = HEAR_PROC
    return proc is not None and proc.poll() is None


def _stop_hear_worker(force: bool = False) -> None:
    """End the Whisper process. This is the only way the NPU memory comes back."""
    global HEAR_PROC, HEAR_BUSY
    with HEAR_STATE:
        if HEAR_BUSY and not force:
            return
        proc = HEAR_PROC
        HEAR_PROC = None
        if force:
            HEAR_BUSY = False
    if proc is None or proc.poll() is not None:
        return
    try:
        _end(proc)
    except (ProcessLookupError, OSError):
        return
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            _end(proc, hard=True)
        except (ProcessLookupError, OSError):
            pass
        proc.wait(timeout=2)


def _ensure_hear_worker() -> subprocess.Popen:
    """Caller holds HEAR_STATE."""
    global HEAR_PROC
    proc = HEAR_PROC
    if proc is not None and proc.poll() is None:
        return proc
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--hear-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        bufsize=1,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    import queue as _q
    proc._pad_lines = _q.Queue()
    def _reader(pr=proc, qq=proc._pad_lines):
        for l in iter(pr.stdout.readline, ""):
            qq.put(l)
        qq.put("")
    threading.Thread(target=_reader, daemon=True).start()
    HEAR_PROC = proc
    global STT_READY
    STT_READY = False
    return proc


def _preload_run() -> None:
    global STT_READY, STT_LOADING, STT_LOAD_S, STT_ERROR, HEAR_USED
    try:
        with HEAR_IO:
            if _hear_alive() and STT_READY:
                return
            with HEAR_STATE:
                proc = _ensure_hear_worker()
            started = time.time()
            proc.stdin.write(json.dumps({"cmd": "load"}) + "\n")
            proc.stdin.flush()
            while True:
                try:
                    line = proc._pad_lines.get(timeout=180)
                except Exception:
                    raise PadError("Whisper took over 3 minutes to load.")
                if not line:
                    raise PadError("Whisper process stopped while loading.")
                msg = json.loads(line)
                if "error" in msg:
                    raise PadError(str(msg["error"]))
                if "loaded" in msg:
                    break
            STT_READY = True
            STT_LOAD_S = round(time.time() - started, 1)
            STT_ERROR = ""
            HEAR_USED = time.time()
            try_log(f"stt preload ready in {STT_LOAD_S}s")
    except Exception as exc:
        STT_ERROR = str(exc)[:300]
        try_log(f"stt preload failed: {STT_ERROR}")
    finally:
        STT_LOADING = False


def stt_preload() -> dict:
    """Start loading Whisper in the background. Safe to call repeatedly."""
    global STT_LOADING
    with HEAR_STATE:
        if _hear_alive() and STT_READY:
            return {"ok": True, "stt_ready": True, "stt_loading": False}
        if STT_LOADING:
            return {"ok": True, "stt_ready": False, "stt_loading": True}
        STT_LOADING = True
    threading.Thread(target=_preload_run, name="stt-preload", daemon=True).start()
    return {"ok": True, "stt_ready": False, "stt_loading": True}


def _reap_hear() -> None:
    while True:
        time.sleep(20)
        with HEAR_STATE:
            proc = HEAR_PROC
            busy = HEAR_BUSY
            quiet = time.time() - HEAR_USED
        if HEAR_PERSIST or busy or proc is None or proc.poll() is not None or quiet < HEAR_IDLE_S:
            continue
        _stop_hear_worker()


_unload_timer = None
_unload_lock = threading.Lock()
_httpd = None


def _unload_all() -> None:
    import gc
    _stop_hear_worker(force=True)
    with TTS_LOCK:
        globals()["TTS_PIPELINE"] = None
        TTS_VOICES.clear()
    gc.collect()


def _close_pad() -> None:
    _unload_all()
    if _httpd is not None:
        threading.Thread(target=_httpd.shutdown, daemon=True).start()


def _cancel_pending_unload() -> None:
    global _unload_timer
    with _unload_lock:
        if _unload_timer is not None:
            _unload_timer.cancel()
            _unload_timer = None


def _schedule_unload(delay_s: float = 5.0) -> None:
    global _unload_timer
    with _unload_lock:
        if _unload_timer is not None:
            _unload_timer.cancel()
        _unload_timer = threading.Timer(delay_s, _close_pad)
        _unload_timer.daemon = True
        _unload_timer.start()


DIAR_CALLS: dict = {}   # voices id -> diarize.CallVoices, only for the current call(s); never saved


def diar_forget(vid: str) -> dict:
    DIAR_CALLS.pop(vid, None)
    return {"ok": True, "calls": len(DIAR_CALLS)}


def _diar_label(raw_path: Path, result: dict, vid: str, always: bool) -> None:
    """Speaker labels (GLOSSARY.md). On any failure the plain text stays and a note says why."""
    import numpy as np
    sents = result.pop("sentences", None) or []
    words = result.pop("words", None) or []
    if not sents:
        return
    try:
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import diarize
        started = time.time()
        audio = np.fromfile(raw_path, dtype=np.float32)
        vid = vid if vid.startswith("call-") else ""   # a take outside a call keeps nothing
        voices = DIAR_CALLS.get(vid) if vid else None
        if voices is None:
            voices = diarize.CallVoices()
            if vid:
                while len(DIAR_CALLS) >= 8:
                    DIAR_CALLS.pop(next(iter(DIAR_CALLS)))
                DIAR_CALLS[vid] = voices
        text = diarize.label_take(audio, sents, voices, always, words)
        if text:
            result["text"] = text
        result["diar_s"] = round(time.time() - started, 2)
        result["speakers"] = len(voices.voices)
        try_log(f"diar {result.get('audio_s')}s speakers={len(voices.voices)} took={result['diar_s']} sims={voices.log[-12:]}")
    except Exception as exc:
        crash_log("fail", f"diarize: {type(exc).__name__}: {exc}"[:300])
        result["diar_error"] = f"{type(exc).__name__}: {exc}"[:200]


def transcribe(blob: bytes, lang: str, start_s: float = 0.0, diar: bool = False, vid: str = "", always: bool = False) -> dict:
    """Whisper on this NPU handles about 30 seconds at a time. Longer clips are cut into pieces."""
    global HEAR_BUSY, HEAR_USED
    set_progress("hearing", 0, 0)
    raw_path: Path | None = None
    io_held = False
    try:
        audio = decode_audio(blob)
        total_s = float(audio.size) / 16000.0
        if start_s > 0:                       # live sliding window: only the unsettled tail
            audio = audio[int(start_s * 16000):]
        if audio.size < 1600:
            return {"text": "", "note": "That clip was too short."}
        seconds = float(audio.size) / 16000.0
        if seconds > MAX_SECONDS:
            crash_log("fail", f"hear {seconds:.0f}s is over the {MAX_SECONDS}s limit")
            raise PadError(f"That recording is {seconds:.0f} seconds. Keep it under 15 minutes, then press stop.")
        peak = float(abs(audio).max()) if audio.size else 0.0
        if peak < 0.005:
            return {"text": "", "note": "The microphone was silent.", "audio_s": round(seconds, 1)}
        set_hear_audio(seconds)
        raw_path = Path(tempfile.gettempdir(), f"pad-hear-{time.time_ns()}.f32")
        raw_path.write_bytes(audio.tobytes())
        del audio
        if not HEAR_IO.acquire(timeout=240):
            raise PadError("Hearing is stuck on an earlier clip. Restart the pad.")
        io_held = True
        with HEAR_STATE:
            HEAR_BUSY = True
            proc = _ensure_hear_worker()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"cmd": "hear", "path": str(raw_path), "lang": lang, "diar": diar}) + "\n")
        proc.stdin.flush()
        result: dict | None = None
        # Never wait forever on the worker: a hung NPU/worker used to freeze the page at "Transcribing…".
        import queue as _q
        lines = proc._pad_lines   # ONE reader per worker (made in _ensure_hear_worker); per-call readers stole replies
        deadline = time.time() + 90 + seconds * 2      # whisper on NPU runs far faster than real time
        while result is None:
            try:
                line = lines.get(timeout=max(1.0, deadline - time.time()))
            except _q.Empty:
                line = None
            if line is None or time.time() > deadline:
                crash_log("fail", f"hear timed out after {time.time() - deadline + 90 + seconds * 2:.0f}s on {seconds:.0f}s audio; worker killed")
                with HEAR_STATE:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    global HEAR_PROC
                    HEAR_PROC = None
                raise PadError("Transcribing took too long and was stopped. Press Retry.")
            if not line:
                raise PadError("Hearing stopped before it finished. Press Retry.")
            msg = json.loads(line)
            if "progress" in msg:
                index, total, audio_s = msg["progress"]
                set_hear_audio(float(audio_s))
                set_progress("hearing", int(index), int(total))
            elif "error" in msg:
                raise PadError(str(msg["error"]))
            elif "result" in msg:
                result = msg["result"]
        global STT_READY
        STT_READY = True
        try_log(
            f"hear {result.get('audio_s')}s pieces={result.get('pieces')} "
            f"chars={len(result.get('text') or '')} took={result.get('took_s')}"
        )
        result["total_s"] = round(total_s, 2)
        if diar:
            _diar_label(raw_path, result, vid, always)
        if not result.get("text") and seconds > 20:
            crash_log("fail", f"hear {seconds:.0f}s in {result.get('pieces')} pieces returned no words")
        return result
    finally:
        _trim()
        if io_held:
            HEAR_IO.release()
        if raw_path is not None:
            raw_path.unlink(missing_ok=True)
        with HEAR_STATE:
            HEAR_BUSY = False
            HEAR_USED = time.time()
        set_progress("idle", 0, 0)


PROTOCOL = None


def _emit(payload: dict) -> None:
    stream = PROTOCOL or sys.stdout
    stream.write(json.dumps(payload) + "\n")
    stream.flush()


def hear_job(path: str, lang: str, pipe, diar: bool = False):
    """Run inside the Whisper process. One model load serves every clip until this process exits."""
    import numpy as np

    audio = np.fromfile(path, dtype=np.float32)
    seconds = float(audio.size) / 16000.0
    code = "<|es|>" if lang.startswith("es") else "<|en|>"
    step = 16000 * 30
    spans = list(range(0, max(audio.size, 1), step))
    _emit({"progress": [0, len(spans), round(seconds, 1)]})
    if pipe is None:
        pipe = whisper()
    config = pipe.get_generation_config()
    config.language = code
    config.task = "transcribe"
    config.return_timestamps = bool(diar)   # diarization needs when each sentence was said
    config.word_timestamps = bool(diar)     # ...and each word, so a turn can change mid-sentence
    parts: list[str] = []
    sentences: list[list] = []
    words: list[list] = []
    took = 0.0
    for index, start in enumerate(spans):
        piece = audio[start:start + step]
        _emit({"progress": [index, len(spans), round(seconds, 1)]})
        if piece.size < 1600 or float(abs(piece).max()) < 0.005:
            _emit({"progress": [index + 1, len(spans), round(seconds, 1)]})
            continue
        started = time.time()
        result = pipe.generate(piece, config)
        took += time.time() - started
        found = list(getattr(result, "texts", []) or [])
        bit = str(found[0]).strip() if found else ""
        if bit:
            parts.append(bit)
        if diar:
            off = start / 16000.0
            for ch in list(getattr(result, "chunks", []) or []):
                t = str(ch.text).strip()
                if t:
                    sentences.append([off + float(ch.start_ts), off + float(ch.end_ts), t])
            for w in list(getattr(result, "words", []) or []):
                t = str(w.word).strip()
                if t:
                    words.append([off + float(w.start_ts), off + float(w.end_ts), t])
        _emit({"progress": [index + 1, len(spans), round(seconds, 1)]})
    text = " ".join(parts)
    _emit({
        "result": {
            "text": text,
            "audio_s": round(seconds, 1),
            "took_s": round(took, 1),
            "pieces": len(spans),
            "device": STT_DEVICE,
            **({"sentences": sentences, "words": words} if diar else {}),
            "note": "" if text else "No words came back.",
        }
    })
    return pipe


def hear_worker() -> None:
    """Stdout is the protocol. Library chatter goes to stderr so it cannot break a result line."""
    global PROTOCOL
    PROTOCOL = sys.stdout
    sys.stdout = sys.stderr
    pipe = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            job = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit({"error": f"Bad hearing job: {exc}"})
            continue
        if job.get("cmd") == "stop":
            break
        if job.get("cmd") == "load":
            try:
                if pipe is None:
                    pipe = whisper()
                _emit({"loaded": True})
            except Exception as exc:
                _emit({"error": f"{type(exc).__name__}: {exc}"[:300]})
            continue
        try:
            pipe = hear_job(str(job.get("path", "")), str(job.get("lang", "en")), pipe, bool(job.get("diar")))
        except PadError as exc:
            _emit({"error": str(exc)})
        except Exception as exc:
            _emit({"error": f"{type(exc).__name__}: {exc}"[:300]})


SPEECH_STATE = settings.HOME / "state/speech.json"
DEVICES = {"cpu", "gpu", "npu"}


def write_speech(device: str, ok: bool, seconds: float, characters: int, detail: str, state: str) -> None:
    doc = {
        "stt_device": STT_DEVICE,
        "tts_model": "kokoro",
        "tts_device": device,
        "state": state,
        "last_job": {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "ok": ok,
            "seconds": round(seconds, 1),
            "characters": characters,
            "detail": detail[:300],
        },
    }
    SPEECH_STATE.parent.mkdir(parents=True, exist_ok=True)
    SPEECH_STATE.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


PROOF = settings.HOME / "state/speech-proof"
TO_GROK = settings.HOME / "to-grok"
ATTEMPTS = settings.HOME / "state/speech-attempts.json"
TRY_LOG = settings.HOME / "state/speech-tries.log"
CRASH_LOG = settings.HOME / "state/speech-crash.log"
CRASH_LOCK = threading.Lock()
CRASH_HANDLE = None
ORDER = ("cpu",)
STOP_C = 95.0


def crash_log(kind: str, detail: str) -> None:
    """One line per failure. Heat pauses and a cleared recording are not failures."""
    phase, done, total = PROGRESS
    temp = package_c()
    flat = " ".join(str(detail).split())[:800]
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    line = f"kind {kind} {stamp} temp={temp} phase={phase} {done}/{total} {flat}\n"
    try:
        with CRASH_LOCK:
            if CRASH_HANDLE is None:
                CRASH_LOG.parent.mkdir(parents=True, exist_ok=True)
                with CRASH_LOG.open("a", encoding="utf-8") as handle:
                    handle.write(line)
            else:
                CRASH_HANDLE.write(line)
                CRASH_HANDLE.flush()
    except OSError:
        pass


def _thread_crash(args: threading.ExceptHookArgs) -> None:
    crash_log("crash", "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))


def _process_crash(exc_type, exc, tb) -> None:
    crash_log("crash", "".join(traceback.format_exception(exc_type, exc, tb)))


def try_log(msg: str) -> None:
    TRY_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TRY_LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {msg}\n")


def recent_attempts(device: str) -> list[float]:
    now = time.time()
    try:
        data = json.loads(ATTEMPTS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    kept = [t for t in data.get(device, []) if now - float(t) < 3600]
    data[device] = kept
    ATTEMPTS.write_text(json.dumps(data), encoding="utf-8")
    return kept


def note_attempt(device: str) -> None:
    now = time.time()
    try:
        data = json.loads(ATTEMPTS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    data.setdefault(device, []).append(now)
    ATTEMPTS.write_text(json.dumps(data), encoding="utf-8")


def wav_seconds(path: Path) -> float:
    import wave

    with wave.open(str(path)) as handle:
        rate = handle.getframerate() or 1
        return handle.getnframes() / float(rate)


def _heat_msg(msg: str) -> bool:
    low = msg.lower()
    bits = ("too hot", "held until", "no chip is free", "near the 100", "stopped before chunk", "package is")
    return msg.startswith("paused at") or any(bit in low for bit in bits)


def _kill_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        _end(proc, hard=True)
    except (ProcessLookupError, OSError):
        pass


def stop_speech() -> dict:
    """Drop whatever is speaking now. A cleared box must not keep talking."""
    global SPEAK_GEN, SPEAK_PROC

    with SPEAK_GUARD:
        SPEAK_GEN += 1
        proc = SPEAK_PROC
        SPEAK_PROC = None
    _kill_proc(proc)
    set_progress("idle", 0, 0)
    write_speech("none", True, 0, 0, "stopped", "idle")
    try_log("stop")
    return {"detail": "Stopped.", "cancelled": True}


def send_to_grok(text: str) -> dict:
    """Hand the text box to the open Grok session. The desktop cannot type into that window."""
    text = " ".join(text.split())
    if not text:
        raise PadError("Nothing to send.")
    if len(text) > 8000:
        text = text[:8000]
    TO_GROK.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = TO_GROK / f"speech-pad-{stamp}.md"
    path.write_text(
        "From the speech pad. The user pressed Copy for Grok. "
        "Treat the text below as their message. Do not wait for a paste.\n\n"
        + text + "\n",
        encoding="utf-8",
    )
    return {"ok": True, "file": path.name}


TO_CLAUDE = settings.HOME / "to-claude"
CLAUDE_PENDING = settings.HOME / "claude-pad-pending"


def send_to_claude(text: str) -> dict:
    """Drop the text where the watching Claude Code session picks it up; its reply is spoken back."""
    text = " ".join(text.split())
    if not text:
        raise PadError("Nothing to send.")
    text = text[:8000]
    TO_CLAUDE.mkdir(parents=True, exist_ok=True)
    path = TO_CLAUDE / f"speech-pad-{time.strftime('%Y%m%d-%H%M%S')}.md"
    path.write_text(text + "\n", encoding="utf-8")
    CLAUDE_PENDING.parent.mkdir(parents=True, exist_ok=True)
    CLAUDE_PENDING.write_text(path.name + "\n", encoding="utf-8")
    try_log(f"to-claude {path.name} {len(text)} chars")
    return {"ok": True, "file": path.name}


def speak_subprocess(text: str, lang: str, device: str = "cpu") -> dict:
    """Old path, kept as fallback. Build one clip, save an MP3, and leave playback to the page."""
    global SPEAK_GEN, SPEAK_PROC, LAST_MP3, SPEAK_REQUEST, SPOKEN_TEXT

    del device  # auto: E-cores always, GPU only when the card test is not on it.
    text = " ".join(text.split())
    if not text:
        write_speech("none", False, 0, 0, "Nothing to speak.", "error")
        raise PadError("Nothing to speak.")
    if len(text) > 8000:
        text = text[:8000]
    language = lang_code(lang)
    words = len(text.split())
    PROOF.mkdir(parents=True, exist_ok=True)

    with SPEAK_GUARD:
        SPEAK_GEN += 1
        SPEAK_REQUEST += 1
        SPOKEN_TEXT = text
        gen = SPEAK_GEN
        old = SPEAK_PROC
        SPEAK_PROC = None
    _kill_proc(old)

    path = Path(tempfile.gettempdir(), f"speech-pad-{gen}.txt")
    path.write_text(text + "\n", encoding="utf-8")
    wav = PROOF / f"{time.strftime('%Y%m%d-%H%M%S')}-{language}-stream.wav"
    set_mark(words, time.time())
    set_progress("loading", 0, 0)
    write_speech("cpu", False, 0, len(text), f"one clip, {words} words", "speaking")
    try_log(f"stream gen={gen} words={words} lang={language} chars={len(text)}")

    def cancelled() -> dict:
        set_progress("idle", 0, 0)
        write_speech("none", True, 0, len(text), "stopped", "idle")
        try_log(f"cancelled gen={gen}")
        return {"detail": "Stopped.", "cancelled": True, "words": words}

    with SPEAK_GUARD:
        if gen != SPEAK_GEN:
            path.unlink(missing_ok=True)
            return cancelled()
        proc = subprocess.Popen(
            [
                *(["taskset", "-c", E_CORES] if shutil.which("taskset") else []), sys.executable, str(SAY),
                "--device", "auto", "--stream", "--threads", "4",
                "--ceiling", "100", "--all", "--no-play", "--lang", language,
                "--file", str(path), "--out", str(wav),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            start_new_session=True,
        )
        SPEAK_PROC = proc

    lines: list[str] = []
    quiet = threading.Event()

    def drain() -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            lines.append(line)
            if quiet.is_set():
                continue
            note = line.strip()
            note_progress(note)
            if note.startswith("paused at"):
                write_speech("cpu", False, 0, len(text), note + ". Same clip continues under 100 C.", "paused")
            elif note.startswith("made ") or note.startswith("pieces ") or note.startswith("device "):
                write_speech("cpu", False, 0, len(text), f"one clip, {words} words. {note}", "speaking")

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    started = time.time()
    try:
        while proc.poll() is None:
            with SPEAK_GUARD:
                stale = gen != SPEAK_GEN
            if stale:
                quiet.set()
                _kill_proc(proc)
                reader.join(timeout=2)
                return cancelled()
            time.sleep(0.2)
        reader.join(timeout=2)
        with SPEAK_GUARD:
            if SPEAK_PROC is proc:
                SPEAK_PROC = None
            stale = gen != SPEAK_GEN
        if stale:
            return cancelled()
        blob = " ".join("".join(lines).split())
        elapsed = time.time() - started
        if proc.returncode != 0 or not wav.exists():
            msg = blob[-300:] or f"say exited {proc.returncode}"
            set_progress("idle", 0, 0)
            write_speech("none", False, 0, len(text), msg, "error")
            try_log(f"fail stream gen={gen} {msg}")
            raise PadError(msg)
        seconds = wav_seconds(wav)
        if seconds <= 0.2:
            msg = f"wav was {seconds:.2f}s"
            set_progress("idle", 0, 0)
            write_speech("none", False, 0, len(text), msg, "error")
            raise PadError(msg)
        used = "CPU"
        for line in lines:
            if line.startswith("device ") and " voice " in line:
                used = line.split()[1]
                break
        _phase, _done, _total = PROGRESS
        set_progress("saving", _total or _done, _total or 1)
        mp3 = wav.with_suffix(".mp3")
        enc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(wav), "-ac", "1", "-codec:a", "libmp3lame", "-q:a", "5",
                str(mp3),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        with SPEAK_GUARD:
            if gen != SPEAK_GEN:
                _kill_proc(enc)
                return cancelled()
            SPEAK_PROC = enc
        while enc.poll() is None:
            with SPEAK_GUARD:
                stale = gen != SPEAK_GEN
            if stale:
                _kill_proc(enc)
                return cancelled()
            time.sleep(0.1)
        enc_tail = ""
        if enc.stdout is not None:
            enc_tail = " ".join(enc.stdout.read().split())[-200:]
        with SPEAK_GUARD:
            if SPEAK_PROC is enc:
                SPEAK_PROC = None
            stale = gen != SPEAK_GEN
        if stale:
            return cancelled()
        if enc.returncode != 0 or not mp3.is_file() or mp3.stat().st_size < 128:
            msg = enc_tail or f"ffmpeg exited {enc.returncode}"
            set_progress("idle", 0, 0)
            write_speech("none", False, 0, len(text), msg, "error")
            raise PadError(msg)
        LAST_MP3 = mp3
        set_progress("idle", 0, 0)
        detail = f"MP3 ready, {words} words, {seconds:.0f}s, {used}"
        write_speech(used.lower(), True, elapsed, len(text), detail, "done")
        try_log(f"ok mp3 gen={gen} wav_s={seconds:.1f} bytes={mp3.stat().st_size} {used}")
        return {
            "detail": detail,
            "device": used,
            "words": words,
            "wav_s": round(seconds, 1),
            "mp3": "/api/clip.mp3",
            "temp_c": package_c(),
            "cancelled": False,
        }
    finally:
        path.unlink(missing_ok=True)


# ---- Warm Kokoro (2026-11-01) ------------------------------------------
# The old path started say.py for every reply: new Python, imports, model
# compile from cache, 4 threads pinned to the slow E-cores 12-19. Now one
# pipeline stays loaded in this process on the P-cores (0-11) and text is
# built sentence by sentence, so the first sentence can play early.
P_CORES = set(range(12))
TTS_THREADS = 4
TTS_PIPE = None
TTS_EMB: dict[str, object] = {}
TTS_LOCK = threading.Lock()
VOICE_FOR = {"en-us": "af_heart", "es": "ef_dora"}


def pin_p_cores() -> None:
    try:
        avail = os.sched_getaffinity(0)
        # Whole pad (server, ffmpeg, hear worker, voice) on the efficiency cores 12-21: cooler, and leaves the
        # P-cores (0-11) free for Blender/the desktop. P-cores were measured no faster for this work.
        n = os.cpu_count() or 1
        want = set(range(12, n)) if n >= 22 else set(range(n))
        if want and avail != want:
            os.sched_setaffinity(0, want)
    except (OSError, AttributeError):      # AttributeError: no core pinning on macOS and Windows
        pass


def _say_mod():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import say as say_mod
    return say_mod


def _trim():
    """Hand freed TTS buffers back to the OS so RSS does not ratchet up."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def tts_warm():
    """Load Kokoro once on CPU and keep it. Caller holds TTS_LOCK."""
    global TTS_PIPE
    if TTS_PIPE is None:
        sm = _say_mod()
        started = time.time()
        TTS_PIPE = sm.open_pipeline("CPU", threads=TTS_THREADS, core_type="ECORE_ONLY" if sys.platform == "linux" else None)
        print(f"kokoro warm on CPU (E-cores) in {time.time() - started:.1f}s", file=sys.stderr, flush=True)
    return TTS_PIPE


def tts_embedding(voice: str):
    if voice not in TTS_EMB:
        TTS_EMB[voice] = _say_mod().load_embedding(tts_warm(), voice)
    return TTS_EMB[voice]


def tts_sentences(text: str) -> list[str]:
    import re
    sm = _say_mod()
    clean = sm.clean_text(text)
    parts = [x.strip() for x in re.split(r"(?<=[.!?;:])\s+", clean) if x.strip()]
    out: list[str] = []
    for part in parts:
        out.extend(sm.split_chunks(part, limit=150))
    # A very short first piece plays sooner; merge tiny trailing bits.
    merged: list[str] = []
    for part in out:
        if merged and len(merged[-1]) < 25 and len(merged) > 1 and len(merged[-1]) + len(part) < 170:
            merged[-1] = merged[-1] + " " + part
        else:
            merged.append(part)
    return merged


WARM_C = 90.0


def soft_cool(stop=lambda: False) -> None:
    """Between sentences, from 90 C: a short pause (0.3 s per degree over, max 3 s) lets the chip
    shed heat before the hard 100 C stop is reached. Slightly later speech instead of broken speech."""
    temp = package_c()
    if temp is None or temp < WARM_C:
        return
    end = time.time() + min(3.0, (temp - WARM_C + 1) * 0.3)
    while time.time() < end and not stop():
        time.sleep(0.1)


def wait_cool(gen: int) -> bool:
    """The 100 C ceiling stays. Returns False if a newer request took over."""
    told = False
    while True:
        temp = package_c()
        if temp is None or temp < HOT_C:
            return True
        if not told:
            note_progress(f"paused at {temp:.0f} C")
            told = True
        with SPEAK_GUARD:
            if gen != SPEAK_GEN:
                return False
        time.sleep(0.5)


def tts_pieces(text: str, language: str, gen: int):
    """Yield (index, total, float32 audio, rate) per sentence."""
    import numpy as np
    sm = _say_mod()
    voice = VOICE_FOR.get(language, "af_heart")
    chunks = tts_sentences(text)
    if not chunks:
        raise PadError("Nothing to speak.")
    set_progress("making", 0, len(chunks))
    for index, chunk in enumerate(chunks):
        soft_cool(lambda: gen != SPEAK_GEN)
        if not wait_cool(gen):
            return
        with SPEAK_GUARD:
            if gen != SPEAK_GEN:
                return
        with TTS_LOCK:
            pipe = tts_warm()
            emb = tts_embedding(voice)
            result = pipe.generate(chunk, emb, language=language, speed=1.0)
            _trim()
        rate = int(result.output_sample_rate) or 24000
        audio = sm.waveform(result.speeches[0])
        set_progress("making", index + 1, len(chunks))
        yield index, len(chunks), np.asarray(audio, dtype=np.float32), rate


def smooth_edges(audio, rate: int):
    """Fade the first/last 8 ms and add a short pause, so joins between sentences do not click."""
    import numpy as np
    a = np.asarray(audio, dtype=np.float32).copy()
    n = min(len(a) // 4, int(rate * 0.008))
    if n > 1:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        a[:n] *= ramp
        a[-n:] *= ramp[::-1]
    return np.concatenate([a, np.zeros(int(rate * 0.12), dtype=np.float32)])


def mp3_bytes(audio, rate: int) -> bytes:
    import numpy as np
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1",
         "-i", "pipe:0", "-codec:a", "libmp3lame", "-q:a", "5", "-write_xing", "0", "-id3v2_version", "0", "-f", "mp3", "pipe:1"],
        input=pcm, capture_output=True, check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise PadError("mp3 encode failed: " + proc.stderr.decode(errors="replace")[-200:])
    return proc.stdout


def _begin(text: str, lang: str):
    global SPEAK_GEN, SPEAK_PROC, SPEAK_REQUEST, SPOKEN_TEXT
    text = " ".join(text.split())
    if not text:
        write_speech("none", False, 0, 0, "Nothing to speak.", "error")
        raise PadError("Nothing to speak.")
    text = text[:8000]
    language = lang_code(lang)
    with SPEAK_GUARD:
        SPEAK_GEN += 1
        SPEAK_REQUEST += 1
        SPOKEN_TEXT = text
        gen = SPEAK_GEN
        old = SPEAK_PROC
        SPEAK_PROC = None
    _kill_proc(old)
    words = len(text.split())
    set_mark(words, time.time())
    write_speech("cpu", False, 0, len(text), f"warm, {words} words", "speaking")
    try_log(f"warm gen={gen} words={words} lang={language} chars={len(text)}")
    return text, language, gen, words


def speak_stream(text: str, lang: str, write) -> None:
    """Send MP3 frames per sentence as they are built. MP3 frames join cleanly."""
    global LAST_MP3
    text, language, gen, words = _begin(text, lang)
    started = time.time()
    first = None
    blobs: list[bytes] = []
    try:
        for index, total, audio, rate in tts_pieces(text, language, gen):
            blob = mp3_bytes(audio, rate)
            blobs.append(blob)
            if first is None:
                first = time.time() - started
            if not write(blob):
                break
    finally:
        set_progress("idle", 0, 0)
    elapsed = time.time() - started
    if blobs:
        PROOF.mkdir(parents=True, exist_ok=True)
        mp3 = PROOF / f"{time.strftime('%Y%m%d-%H%M%S')}-{language}-stream.mp3"
        mp3.write_bytes(b"".join(blobs))
        LAST_MP3 = mp3
    write_speech("cpu", True, elapsed, len(text), f"streamed {words} words, first audio {first or 0:.1f}s", "done")
    try_log(f"ok stream gen={gen} first={first or 0:.2f}s total={elapsed:.2f}s")


def speak_direct(text: str, lang: str, device: str = "cpu") -> dict:
    """Same reply as before (JSON, MP3 at /api/clip.mp3), built by the warm model."""
    global LAST_MP3
    import numpy as np
    del device
    try:
        text, language, gen, words = _begin(text, lang)
    except PadError:
        raise
    started = time.time()
    pieces = []
    rate = 24000
    first = None
    try:
        for index, total, audio, rate in tts_pieces(text, language, gen):
            pieces.append(audio)
            if first is None:
                first = time.time() - started
    except PadError:
        raise
    except Exception as exc:
        crash_log("fail", f"warm path failed, using say.py: {exc}")
        set_progress("idle", 0, 0)
        return speak_subprocess(text, lang)
    with SPEAK_GUARD:
        stale = gen != SPEAK_GEN
    if stale or not pieces:
        set_progress("idle", 0, 0)
        write_speech("none", True, 0, len(text), "stopped", "idle")
        return {"detail": "Stopped.", "cancelled": True, "words": words}
    gap = np.zeros(int(rate * 0.02), dtype=np.float32)
    joined = pieces[0]
    for piece in pieces[1:]:
        joined = np.concatenate([joined, gap, piece])
    set_progress("saving", len(pieces), len(pieces))
    blob = mp3_bytes(joined, rate)
    PROOF.mkdir(parents=True, exist_ok=True)
    mp3 = PROOF / f"{time.strftime('%Y%m%d-%H%M%S')}-{language}-stream.mp3"
    mp3.write_bytes(blob)
    LAST_MP3 = mp3
    set_progress("idle", 0, 0)
    elapsed = time.time() - started
    seconds = len(joined) / float(rate)
    detail = f"MP3 ready, {words} words, {seconds:.0f}s, CPU"
    write_speech("cpu", True, elapsed, len(text), detail, "done")
    try_log(f"ok mp3 warm gen={gen} wav_s={seconds:.1f} first={first or 0:.2f}s total={elapsed:.2f}s")
    return {"detail": detail, "device": "CPU", "words": words, "wav_s": round(seconds, 1),
            "mp3": "/api/clip.mp3", "temp_c": package_c(), "cancelled": False,
            "took_s": round(elapsed, 2), "first_piece_s": round(first or 0, 2)}


# ---- Reply lobby (2026-11-01) ------------------------------------------
# Replies wait in a FIFO. They are built ahead on the warm model, but the
# page plays them one at a time, and never while the user is recording or
# being transcribed, plus a short grace after he stops.
GRACE_S = 1.5
SHORT_WORDS = 25
QCOND = threading.Condition()
QUEUE: list[dict] = []
QNEXT_ID = 0
PLAYING_ID = 0
REC_ON = False
RELEASED_AT = 0.0


def lang_code(lang) -> str:
    """English unless the caller explicitly asked for Spanish."""
    low = str(lang or "").strip().lower()
    return "es" if low in {"es", "es-es", "es-mx", "spanish", "espanol", "español"} else "en-us"


def busy_state() -> tuple[bool, str]:
    if REC_ON:
        return True, "recording"
    if HEAR_BUSY:
        return True, "transcribing"
    left = GRACE_S - (time.time() - RELEASED_AT)
    if left > 0:
        return True, f"grace {left:.1f}s"
    return False, ""


def set_busy(on: bool) -> dict:
    global REC_ON, RELEASED_AT
    with QCOND:
        if REC_ON and not on:
            RELEASED_AT = time.time()
        REC_ON = bool(on)
        QCOND.notify_all()
    return queue_view()


def _item_view(item: dict) -> dict:
    return {"id": item["id"], "words": item["words"], "lang": item["lang"],
            "state": item["state"], "preview": item["text"][:80],
            "age_s": round(time.time() - item["created"], 1)}


def queue_view() -> dict:
    busy, why = busy_state()
    with QCOND:
        items = [_item_view(i) for i in QUEUE]
        playing = PLAYING_ID
    return {"busy": busy, "hold": why, "count": len(items),
            "waiting": sum(1 for i in items if i["id"] != playing),
            "playing": playing, "items": items, "temp_c": package_c()}


def enqueue(text: str, lang: str, front: bool = False) -> dict:
    global QNEXT_ID, SPEAK_REQUEST, SPOKEN_TEXT
    text = " ".join(str(text).split())[:8000]
    if not text:
        raise PadError("Nothing to speak.")
    with QCOND:
        QNEXT_ID += 1
        item = {"id": QNEXT_ID, "text": text, "lang": lang_code(lang), "words": len(text.split()),
                "state": "waiting", "blobs": [], "done": False, "dropped": False,
                "created": time.time(), "error": "", "wav_s": 0.0, "first_s": 0.0}
        if front:
            at = 1 if QUEUE and QUEUE[0]["id"] == PLAYING_ID else 0
            QUEUE.insert(at, item)
        else:
            QUEUE.append(item)
        position = QUEUE.index(item) + 1
        QCOND.notify_all()
    SPEAK_REQUEST += 1
    SPOKEN_TEXT = text
    try_log(f"queued id={item['id']} words={item['words']} lang={item['lang']} pos={position}")
    return {"item": item, "position": position}


def _synth_worker() -> None:
    global LAST_MP3
    import numpy as np
    sm = None
    while True:
        with QCOND:
            item = next((i for i in QUEUE if i["state"] == "waiting" and not i["dropped"]), None)
            if item is None:
                QCOND.wait(timeout=1.0)
                continue
            item["state"] = "making"
        started = time.time()
        try:
            sm = sm or _say_mod()
            voice = VOICE_FOR.get(item["lang"], "af_heart")
            chunks = tts_sentences(item["text"])
            total_s = 0.0
            item["marks"] = []
            for chunk in chunks:
                soft_cool(lambda: item["dropped"])
                while True:  # the 100 C guard stays
                    temp = package_c()
                    if temp is None or temp < HOT_C or item["dropped"]:
                        break
                    time.sleep(0.5)
                if item["dropped"]:
                    break
                with TTS_LOCK:
                    pipe = tts_warm()
                    result = pipe.generate(chunk, tts_embedding(voice), language=item["lang"], speed=1.0)
                rate = int(result.output_sample_rate) or 24000
                audio = smooth_edges(sm.waveform(result.speeches[0]), rate)
                dur = len(audio) / float(rate)
                blob = mp3_bytes(audio, rate)
                with QCOND:
                    item["marks"].append({"t": round(total_s, 3), "d": round(dur, 3), "text": chunk})
                    item["made_s"] = total_s + dur
                    if not item["blobs"]:
                        item["first_s"] = time.time() - started
                    item["blobs"].append(blob)
                    QCOND.notify_all()
                total_s += dur
            item["wav_s"] = total_s
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"[:300]
            crash_log("fail", f"lobby synth id={item['id']}: {item['error']}")
        with QCOND:
            item["done"] = True
            item["state"] = "error" if item["error"] else "ready"
            QCOND.notify_all()
        if item["blobs"] and not item["dropped"]:
            PROOF.mkdir(parents=True, exist_ok=True)
            mp3 = PROOF / f"{time.strftime('%Y%m%d-%H%M%S')}-{item['lang']}-q{item['id']}.mp3"
            mp3.write_bytes(b"".join(item["blobs"]))
            item["path"] = mp3
            LAST_MP3 = mp3
        elapsed = time.time() - started
        write_speech("cpu", not item["error"], elapsed, len(item["text"]),
                     f"lobby id={item['id']} {item['words']} words {item['wav_s']:.0f}s", "done")
        try_log(f"made id={item['id']} first={item['first_s']:.2f}s total={elapsed:.2f}s wav_s={item['wav_s']:.1f}")


def mp3_only(text: str, lang: str) -> bytes:
    """Speech as MP3 for another app to play. Nothing is queued and the page is not told."""
    text = " ".join(text.split())[:8000]
    if not text:
        raise PadError("Nothing to speak.")
    language = lang_code(lang)
    sm = _say_mod()
    voice = VOICE_FOR.get(language, "af_heart")
    blobs = []
    for chunk in tts_sentences(text):
        soft_cool(lambda: False)
        while (package_c() or 0) >= HOT_C:  # the 100 C guard stays
            time.sleep(0.5)
        with TTS_LOCK:
            result = tts_warm().generate(chunk, tts_embedding(voice), language=language, speed=1.0)
            _trim()
        rate = int(result.output_sample_rate) or 24000
        blobs.append(mp3_bytes(smooth_edges(sm.waveform(result.speeches[0]), rate), rate))
    return b"".join(blobs)


def speak(text: str, lang: str, device: str = "cpu", front: bool = False, wait: bool = False) -> dict:
    """Old JSON shape, plus queued/id/position. Playback is the page's job and waits its turn."""
    del device
    got = enqueue(text, lang, front)
    item = got["item"]
    if wait:
        with QCOND:
            while not item["done"]:
                QCOND.wait(timeout=1.0)
        if item["error"]:
            raise PadError(item["error"])
    return {"detail": f"Queued, position {got['position']}" if not wait else f"MP3 ready, {item['words']} words, {item['wav_s']:.0f}s, CPU",
            "device": "CPU", "words": item["words"], "lang": item["lang"],
            "wav_s": round(item["wav_s"], 1) if item["done"] else None,
            "mp3": f"/api/queue/{item['id']}.mp3", "queued": True, "id": item["id"],
            "position": got["position"], "temp_c": package_c(), "cancelled": False}


def _merge(a: dict, b: dict) -> None:
    """Fold b into a. Both built, both short."""
    a["text"] = a["text"] + " " + b["text"]
    a["words"] += b["words"]
    a["blobs"] = a["blobs"] + b["blobs"]
    off = a["wav_s"]
    a["marks"] = a.get("marks", []) + [dict(m, t=m["t"] + off) for m in b.get("marks", [])]
    a["wav_s"] += b["wav_s"]
    QUEUE.remove(b)


def queue_next() -> dict:
    global PLAYING_ID
    busy, why = busy_state()
    if busy:
        return {"wait": True, "hold": why}
    with QCOND:
        QUEUE[:] = [i for i in QUEUE if not i["dropped"] and i["state"] != "error"]
        if PLAYING_ID and any(i["id"] == PLAYING_ID for i in QUEUE):
            item = next(i for i in QUEUE if i["id"] == PLAYING_ID)
            return {"id": item["id"], "url": f"/api/queue/{item['id']}.mp3", "text": item["text"], "lang": item["lang"], "again": True}
        if not QUEUE:
            PLAYING_ID = 0
            return {"empty": True}
        item = QUEUE[0]
        merged = 0
        while len(QUEUE) > 2 and item["done"] and item["words"] <= SHORT_WORDS:
            nxt = QUEUE[1]
            if not (nxt["done"] and nxt["words"] <= SHORT_WORDS and nxt["lang"] == item["lang"]) or item["words"] + nxt["words"] > 2 * SHORT_WORDS:
                break
            _merge(item, nxt)
            merged += 1
        PLAYING_ID = item["id"]
        item["state"] = "playing" if item["done"] else "making"
    return {"id": item["id"], "url": f"/api/queue/{item['id']}.mp3", "text": item["text"],
            "lang": item["lang"], "merged": merged, "words": item["words"]}


def queue_done(item_id: int) -> dict:
    global PLAYING_ID
    with QCOND:
        for i in QUEUE:
            if i["id"] == item_id:
                i["dropped"] = True
        QUEUE[:] = [i for i in QUEUE if i["id"] != item_id]
        if PLAYING_ID == item_id:
            PLAYING_ID = 0
        QCOND.notify_all()
    return queue_view()


def queue_clear() -> dict:
    global PLAYING_ID
    with QCOND:
        for i in QUEUE:
            i["dropped"] = True
        QUEUE.clear()
        PLAYING_ID = 0
        QCOND.notify_all()
    try_log("queue cleared")
    return queue_view()


class Handler(BaseHTTPRequestHandler):
    timeout = 60   # a stalled upload (browser stopped sending) used to hang "Transcribing…" forever
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            return

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

    def _send_mp3(self, path: Path) -> None:
        data = path.read_bytes()
        start, end = 0, len(data) - 1
        status_code = 200
        ranged = self.headers.get("Range")
        if ranged and ranged.startswith("bytes=") and data:
            spec = ranged.split("=", 1)[1].split(",", 1)[0].strip()
            left, _, right = spec.partition("-")
            try:
                start = int(left) if left else 0
                end = int(right) if right else len(data) - 1
            except ValueError:
                start, end = 0, len(data) - 1
            end = min(end, len(data) - 1)
            if start < 0 or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.end_headers()
                return
            status_code = 206
        chunk = data[start:end + 1] if data else b""
        self.send_response(status_code)
        self.send_header("Content-Type", "audio/mpeg")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(chunk)))
        if status_code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.end_headers()
        try:
            self.wfile.write(chunk)
        except BrokenPipeError:
            return

    def _stream_speak(self, text: str, lang: str) -> None:
        if not " ".join(text.split()):
            raise PadError("Nothing to speak.")
        self.send_response(200)
        self.send_header("Content-Type", "audio/mpeg")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Temp-C", str(package_c()))
        self.end_headers()

        def write(blob: bytes) -> bool:
            try:
                self.wfile.write(f"{len(blob):X}\r\n".encode() + blob + b"\r\n")
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        try:
            speak_stream(text, lang, write)
        finally:
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _queue_mp3(self, item_id: int) -> None:
        with QCOND:
            item = next((i for i in QUEUE if i["id"] == item_id), None)
        if item is None:
            self._send(404, b"not in the queue", "text/plain; charset=utf-8")
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/mpeg")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        sent = 0
        try:
            while True:
                with QCOND:
                    while sent >= len(item["blobs"]) and not item["done"] and not item["dropped"]:
                        QCOND.wait(timeout=1.0)
                    fresh = item["blobs"][sent:]
                    finished = (item["done"] or item["dropped"]) and sent + len(fresh) >= len(item["blobs"])
                for blob in fresh:
                    self.wfile.write(f"{len(blob):X}\r\n".encode() + blob + b"\r\n")
                    sent += 1
                self.wfile.flush()
                if finished:
                    break
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            _cancel_pending_unload()
            self._send(200, (HERE / "pad.html").read_bytes(), "text/html; charset=utf-8")   # read per request: page edits need no pad restart
            return
        if path == "/api/queue":
            self._json(200, queue_view())
            return
        if path.startswith("/api/queue/") and path.endswith("/marks"):
            try:
                qid = int(path[len("/api/queue/"):-len("/marks")])
            except ValueError:
                qid = -1
            with QCOND:
                item = next((i for i in QUEUE if i["id"] == qid), None)
                body = None if item is None else {"marks": list(item.get("marks", [])), "done": bool(item["done"]),
                                                  "total_s": item["wav_s"] if item["done"] else item.get("made_s", 0.0)}
            if body is None:
                self._json(404, {"error": "not in the queue"})
            else:
                self._json(200, body)
            return
        if path.startswith("/api/queue/") and path.endswith(".mp3"):
            try:
                self._queue_mp3(int(path[len("/api/queue/"):-4]))
            except ValueError:
                self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        if path == "/api/status":
            _cancel_pending_unload()
            self._json(200, status())
            return
        if path == "/api/clip.mp3":
            if LAST_MP3 is None or not LAST_MP3.is_file():
                self._send(404, b"no clip yet", "text/plain; charset=utf-8")
                return
            self._send_mp3(LAST_MP3)
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length < 0 or length > MAX_BYTES:
            self._json(413, {"error": "That recording is too large. Keep it under 15 minutes."})
            return
        raw = self.rfile.read(length) if length else b""
        try:
            if parsed.path == "/api/unload":
                if parse_qs(parsed.query).get("beacon", ["0"])[0] == "1":
                    _schedule_unload()
                    self._json(200, {"scheduled": True})
                    return
                _cancel_pending_unload()
                _unload_all()
                self._json(200, {"ok": True})
                return
            _cancel_pending_unload()
            if parsed.path == "/api/hear":
                qs = parse_qs(parsed.query)
                lang = qs.get("lang", ["en"])[0]
                diar = qs.get("diar", ["0"])[0] == "1"
                self._json(200, transcribe(raw, lang, float(qs.get("from", ["0"])[0] or 0), diar,
                                           qs.get("voices", [""])[0][:64], qs.get("always", ["0"])[0] == "1"))
                return
            if parsed.path == "/api/diar/forget":
                self._json(200, diar_forget(parse_qs(parsed.query).get("voices", [""])[0][:64]))
                return
            if parsed.path == "/api/stt/preload":
                self._json(200, stt_preload())
                return
            if parsed.path == "/api/stop":
                queue_clear()
                self._json(200, stop_speech())
                return
            if parsed.path == "/api/crash":
                payload = json.loads(raw.decode("utf-8") or "{}")
                crash_log("page", str(payload.get("detail", ""))[:800])
                self._json(200, {"ok": True})
                return
            if parsed.path == "/api/to-grok":
                payload = json.loads(raw.decode("utf-8") or "{}")
                self._json(200, send_to_grok(str(payload.get("text", ""))))
                return
            if parsed.path == "/api/to-claude":
                payload = json.loads(raw.decode("utf-8") or "{}")
                self._json(200, send_to_claude(str(payload.get("text", ""))))
                return
            if parsed.path == "/api/speak":
                payload = json.loads(raw.decode("utf-8") or "{}")
                if parse_qs(parsed.query).get("stream", ["0"])[0] == "1" or payload.get("stream"):
                    self._stream_speak(str(payload.get("text", "")), str(payload.get("lang", "en")))
                    return
                self._json(200, speak(
                    str(payload.get("text", "")),
                    str(payload.get("lang", "en")),
                    str(payload.get("device", "cpu")),
                    front=bool(payload.get("front")),
                    wait=bool(payload.get("wait")),
                ))
                return
            if parsed.path == "/api/mp3":
                payload = json.loads(raw.decode("utf-8") or "{}")
                self._send(200, mp3_only(str(payload.get("text", "")), str(payload.get("lang", "en"))), "audio/mpeg")
                return
            if parsed.path == "/api/busy":
                payload = json.loads(raw.decode("utf-8") or "{}")
                self._json(200, set_busy(bool(payload.get("on"))))
                return
            if parsed.path == "/api/queue/next":
                self._json(200, queue_next())
                return
            if parsed.path == "/api/queue/done":
                payload = json.loads(raw.decode("utf-8") or "{}")
                self._json(200, queue_done(int(payload.get("id", 0))))
                return
            if parsed.path in {"/api/queue/clear", "/api/queue/skip"}:
                payload = json.loads(raw.decode("utf-8") or "{}")
                if parsed.path.endswith("skip") and payload.get("id"):
                    self._json(200, queue_done(int(payload["id"])))
                elif parsed.path.endswith("skip"):
                    self._json(200, queue_done(PLAYING_ID))
                else:
                    self._json(200, queue_clear())
                return
            self._send(404, b"not found", "text/plain; charset=utf-8")
        except PadError as exc:
            text = str(exc)
            if not text.startswith(("Nothing", "Keep a clip", "Package is", "Only ")):
                crash_log("fail", text)
            self._json(503, {"error": text})
        except subprocess.TimeoutExpired:
            crash_log("fail", "That took too long and was stopped.")
            self._json(503, {"error": "That took too long and was stopped."})
        except BrokenPipeError:
            return
        except Exception as exc:
            crash_log("crash", traceback.format_exc())
            traceback.print_exc()
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"[:300]})


def main() -> None:
    global LAST_MP3, CRASH_HANDLE
    CRASH_LOG.parent.mkdir(parents=True, exist_ok=True)
    CRASH_HANDLE = CRASH_LOG.open("a", encoding="utf-8")
    faulthandler.enable(CRASH_HANDLE, all_threads=True)
    sys.excepthook = _process_crash
    threading.excepthook = _thread_crash
    found = sorted(PROOF.glob("*-stream.mp3"), key=lambda path: path.stat().st_mtime)
    if found:
        LAST_MP3 = found[-1]
    write_speech("none", True, 0, 0, "idle", "idle")
    pin_p_cores()

    def _warm() -> None:
        try:
            with TTS_LOCK:
                tts_warm()
                tts_embedding("af_heart")
                tts_embedding("ef_dora")
        except Exception as exc:
            crash_log("fail", f"kokoro warm-up: {exc}")

    threading.Thread(target=_warm, name="tts-warm", daemon=True).start()
    threading.Thread(target=_synth_worker, name="lobby-synth", daemon=True).start()
    global _httpd
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    _httpd = server
    print(f"speech pad http://{HOST}:{PORT}/", flush=True)

    def _on_stop(signum, frame):
        _stop_hear_worker(force=True)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)
    threading.Thread(target=_reap_hear, name="hear-reap", daemon=True).start()
    server.serve_forever()
    server.server_close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--hear-worker":
        hear_worker()
    else:
        main()
