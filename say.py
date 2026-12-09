#!/usr/bin/env python3
"""Speak terminal text with Kokoro on the NPU, the Arc GPU, or the CPU.

Same OpenVINO model on every chip. `auto` prefers the NPU so a loaded
language model can keep the GPU. It skips a chip that is busy or hot.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

import settings

MODEL_DIR = settings.MODELS / "Kokoro-82M-int8-ov"
STATE_DIR = settings.HOME
STATE_PATH = STATE_DIR / "hear.json"
PID_PATH = STATE_DIR / "play.pid"
HOT_SKIP_GPU_C = 85.0
HOT_SKIP_CPU_C = 92.0
HOT_STOP_C = 96.0
MIN_FREE_MB = 1500
DEFAULT_CHAR_CAP = 8000

VOICE_LANG = {
    "af": "en-us",
    "am": "en-us",
    "bf": "en-gb",
    "bm": "en-gb",
    "ef": "es",
    "em": "es",
    "ff": "fr-fr",
    "hf": "hi",
    "hm": "hi",
    "if": "it",
    "im": "it",
    "jf": "ja",
    "jm": "ja",
    "pf": "pt-br",
    "pm": "pt-br",
    "zf": "zh",
    "zm": "zh",
}
LANG_VOICE = {
    "en-us": "af_heart",
    "en-gb": "bf_emma",
    "es": "ef_dora",
    "fr-fr": "ff_siwis",
    "hi": "hf_alpha",
    "it": "if_sara",
    "ja": "jf_alpha",
    "pt-br": "pf_dora",
    "zh": "zf_xiaobei",
}
SPANISH_MARK = re.compile(
    r"[ñ¿¡áéíóúü]|(\b(?:que|los|las|una|para|con|por|del|está|como|pero|más)\b)",
    re.IGNORECASE,
)


def load_state() -> dict:
    if not STATE_PATH.is_file():
        return {"hear": False, "device": "cpu", "speed": 1.0, "voice": ""}
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"hear": False, "device": "cpu", "speed": 1.0, "voice": ""}
    data.setdefault("hear", False)
    data.setdefault("device", "cpu")
    data.setdefault("speed", 1.0)
    data.setdefault("voice", "")
    return data


def save_state(data: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(STATE_DIR, 0o700)
    STATE_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.chmod(STATE_PATH, 0o600)


def stop_playback() -> None:
    if not PID_PATH.is_file():
        return
    try:
        pid = int(PID_PATH.read_text().strip())
    except ValueError:
        PID_PATH.unlink(missing_ok=True)
        return
    if pid == os.getpid():
        return
    try:
        getattr(os, "killpg", os.kill)(pid, signal.SIGTERM)
    except PermissionError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    except OSError:                          # already gone
        pass
    PID_PATH.unlink(missing_ok=True)


def claim_playback() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(STATE_DIR, 0o700)
    stop_playback()
    PID_PATH.write_text(str(os.getpid()))
    os.chmod(PID_PATH, 0o600)


def last_answer() -> str:
    root = Path.home() / ".grok/sessions"
    files = [path for path in root.rglob("chat_history.jsonl") if path.is_file()]
    if not files:
        return ""
    newest = max(files, key=lambda path: path.stat().st_mtime)
    text = ""
    with newest.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = item.get("content")
            if item.get("type") == "assistant" and isinstance(content, str) and content.strip():
                text = content
    return text


def package_c() -> float | None:
    """Coretemp package temperature in Celsius. The thermal_zone reading on every laptop is not trustworthy."""
    root = Path("/sys/class/hwmon")
    if not root.is_dir():
        return None
    for hw in root.iterdir():
        name_path = hw / "name"
        if not name_path.is_file() or name_path.read_text().strip() != "coretemp":
            continue
        for label_path in hw.glob("temp*_label"):
            if label_path.read_text().strip() != "Package id 0":
                continue
            raw_path = hw / label_path.name.replace("_label", "_input")
            return int(raw_path.read_text().strip()) / 1000.0
    return None


def free_mb() -> int:
    if not Path("/proc/meminfo").exists():
        return 1_000_000
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def npu_busy() -> bool:
    if not Path("/dev/accel/accel0").exists():
        return False
    result = subprocess.run(
        ["fuser", "/dev/accel/accel0"],
        capture_output=True,
        text=True,
    )
    blob = f"{result.stdout} {result.stderr}"
    return bool(re.search(r"\d", blob))


def gpu_model_running() -> str | None:
    """A language model already on the GPU. The desktop itself is not counted."""
    try:
        listing = subprocess.run(
            ["ps", "-eo", "args"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        listing = ""
    for line in listing.splitlines():
        if "llama-server" in line or re.search(r"(^|/|\s)llama-cli(\s|$)", line):
            return "llama-server"
    return None


def voices() -> list[str]:
    folder = MODEL_DIR / "voices"
    if not folder.is_dir():
        return []
    return sorted(path.stem for path in folder.glob("*.bin"))


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"```.*?```", " Code omitted. ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*([-*+]|\d+\.)\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\|?[\s:|-]+\|?\s*$", "", text, flags=re.MULTILINE)
    text = text.replace("|", " ")
    text = re.sub(r"[*_~]{1,3}", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def looks_spanish(text: str) -> bool:
    words = max(1, len(text.split()))
    return len(SPANISH_MARK.findall(text)) / words > 0.05 or "¿" in text or "ñ" in text.lower()


def split_chunks(text: str, limit: int = 320) -> list[str]:
    pieces = re.split(r"(?<=[.!?;:])\s+", text)
    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        while len(piece) > limit:
            cut = piece.rfind(" ", 0, limit)
            if cut < 40:
                cut = limit
            chunks.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if buf and len(buf) + 1 + len(piece) > limit:
            chunks.append(buf)
            buf = piece
        else:
            buf = f"{buf} {piece}".strip()
    if buf:
        chunks.append(buf)
    return chunks


NPU_BLOCK = (
    "Kokoro cannot run on this NPU. The compiler stops on a missing LSTM kernel and never returns, "
    "which heats the package toward 100 C. Auto uses the CPU, then the GPU."
)


def choose_device(requested: str, temp_c: float | None, ceiling: float | None = None) -> tuple[list[str], str]:
    requested = requested.upper()
    if ceiling is not None:
        if temp_c is not None and temp_c >= ceiling:
            raise SystemExit(f"paused at {temp_c:.0f} C")
        if requested == "NPU":
            raise SystemExit(NPU_BLOCK)
        if requested in {"CPU", "GPU"}:
            return [requested], f"fixed {requested}, ceiling {ceiling:.0f} C"
        return ["CPU"], f"CPU, ceiling {ceiling:.0f} C"
    if requested == "NPU":
        raise SystemExit(NPU_BLOCK)
    if requested in {"CPU", "GPU"}:
        if temp_c is not None and temp_c >= HOT_STOP_C:
            raise SystemExit(
                f"Package is {temp_c:.0f} C, near the 100 C stop. Wait for it to cool before speaking."
            )
        if requested == "GPU" and temp_c is not None and temp_c >= HOT_SKIP_GPU_C:
            raise SystemExit(f"Package is {temp_c:.0f} C. GPU speech is held until it is under {HOT_SKIP_GPU_C:.0f} C.")
        return [requested], f"fixed {requested}"

    reasons = ["NPU skipped, Kokoro LSTM kernel missing"]
    order: list[str] = []

    # CPU Kokoro pins the performance cores to about 100 C within one chunk.
    # The Arc GPU is the cooler place for a long reading when no language model is on it.
    holder = gpu_model_running()
    gpu_ok = holder is None and (temp_c is None or temp_c < HOT_SKIP_GPU_C)
    if gpu_ok:
        order.append("GPU")
        reasons.append("GPU free of a language model")
    elif holder:
        reasons.append(f"GPU held by {holder}")
    else:
        reasons.append(f"GPU skipped, package {temp_c:.0f} C")

    load = os.getloadavg()[0]
    cpus = os.cpu_count() or 1
    cpu_ok = load < cpus * 0.75 and (temp_c is None or temp_c < HOT_SKIP_CPU_C)
    if cpu_ok:
        order.append("CPU")
        reasons.append(f"CPU load {load:.1f}/{cpus}")
    else:
        reasons.append(f"CPU skipped, load {load:.1f}/{cpus}")

    if temp_c is not None and temp_c >= HOT_STOP_C:
        order = []
        reasons.append(f"package {temp_c:.0f} C, too hot to speak")
    if not order:
        temp_bit = f" Package {temp_c:.0f} C." if temp_c is not None else ""
        raise SystemExit("No chip is free enough to speak. " + ", ".join(reasons) + "." + temp_bit)
    temp_bit = f", package {temp_c:.0f} C" if temp_c is not None else ""
    return order, "; ".join(reasons) + temp_bit


def load_embedding(pipe, voice: str):
    import openvino as ov

    path = MODEL_DIR / "voices" / f"{voice}.bin"
    if not path.is_file():
        known = ", ".join(voices()[:8])
        raise SystemExit(f"No voice {voice}. Examples: {known}")
    data = np.fromfile(path, dtype=np.float32)
    shape = [int(dim) for dim in pipe.get_speaker_embedding_shape()]
    need = 1
    for dim in shape:
        need *= dim
    if data.size == need:
        array = data.reshape(shape)
    elif need and data.size % need == 0:
        # Kokoro packs one vector per phoneme length. The pipeline asks for one vector.
        tail = tuple(shape[1:]) if len(shape) > 1 else (need,)
        array = data.reshape((-1, *tail))
        if array.shape[0] > 1 and int(np.prod(array.shape[1:])) == need:
            array = array[min(len(array) - 1, 24)]
        array = np.asarray(array, dtype=np.float32).reshape(shape)
    else:
        raise SystemExit(
            f"Voice {voice} has {data.size} floats and this model expects {need}."
        )
    return ov.Tensor(np.ascontiguousarray(array, dtype=np.float32))


def waveform(speech) -> np.ndarray:
    if hasattr(speech, "data"):
        audio = np.array(speech.data, dtype=np.float32)
    else:
        audio = np.array(speech, dtype=np.float32)
    return np.nan_to_num(audio.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)


def write_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


def player(path: Path) -> list:
    """The command that plays one WAV file on this system."""
    if sys.platform == "darwin":
        return ["afplay", str(path)]
    if os.name == "nt":
        return [sys.executable, "-c", "import sys, winsound; winsound.PlaySound(sys.argv[1], winsound.SND_FILENAME)", str(path)]
    return [shutil.which("pw-play") or "aplay", str(path)]


def play_queue(audio_queue: queue.Queue[Path | None], stop: threading.Event) -> None:
    while not stop.is_set():
        item = audio_queue.get()
        if item is None or stop.is_set():
            break
        proc = subprocess.Popen(player(item))
        while proc.poll() is None:
            if stop.is_set():
                proc.terminate()
                break
            try:
                proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                continue


def open_pipeline(device: str, threads: int | None = None, core_type: str | None = None):
    import openvino_genai

    cache = MODEL_DIR / "cache" / device
    cache.mkdir(parents=True, exist_ok=True)
    kwargs = {"CACHE_DIR": str(cache)}
    # Two threads keep a long CPU reading off the 100 C line. All cores at once do not.
    if device == "CPU":
        kwargs["INFERENCE_NUM_THREADS"] = threads or 2
        # Cache only one input shape: without this every new sentence length kept its own buffers.
        kwargs["CPU_RUNTIME_CACHE_CAPACITY"] = 1
        if core_type:   # "ECORE_ONLY": efficiency cores, measured 2-4x faster than playback and much cooler
            kwargs["SCHEDULING_CORE_TYPE"] = core_type
    try:
        return openvino_genai.Text2SpeechPipeline(str(MODEL_DIR), device, **kwargs)
    except TypeError:
        return openvino_genai.Text2SpeechPipeline(str(MODEL_DIR), device)


def short_error(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return text[-1][:240] if text else exc.__class__.__name__


def play_pcm(audio: np.ndarray, rate: int) -> None:
    """One player for the whole clip, so chunks do not start and stop."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    proc = subprocess.Popen(
        ["pw-cat", "--playback", "--raw", "--format", "s16", "--rate", str(rate), "--channels", "1", "-"],
        stdin=subprocess.PIPE,
    )
    try:
        if proc.stdin is not None:
            proc.stdin.write(pcm)
            proc.stdin.close()
    except BrokenPipeError:
        pass
    proc.wait()


def wait_under_ceiling(ceiling: float | None) -> None:
    told = False
    while ceiling is not None:
        temp = package_c()
        if temp is None or temp < ceiling:
            return
        if not told:
            print(f"paused at {temp:.0f} C", file=sys.stderr, flush=True)
            told = True
        time.sleep(1)


def speak_buffered(text: str, device: str, voice: str, language: str, speed: float, play: bool, out_path: Path | None, ceiling: float | None, threads: int | None) -> None:
    """Build every piece with the model kept loaded, then play the clip once.

    Pieces stay in order. A hot package waits between pieces and does not throw
    away the ones already made. The NPU is never asked to run Kokoro.
    """
    if play:
        claim_playback()
    while True:
        wait_under_ceiling(ceiling)
        try:
            order, why = choose_device(device, package_c(), ceiling)
            break
        except SystemExit as exc:
            if ceiling is not None and str(exc).startswith("paused at"):
                continue
            raise
    if free_mb() < MIN_FREE_MB:
        raise SystemExit(f"Only {free_mb()} MB of RAM is free. Speech needs {MIN_FREE_MB} MB.")
    holder = gpu_model_running()
    # Kokoro has no NPU kernel for LSTM. GPU pieces run only when no language model owns the GPU.
    devices = [order[0]]
    if holder is None and (MODEL_DIR / "cache" / "GPU").is_dir() and "GPU" not in devices and device.lower() in {"", "auto"}:
        devices.append("GPU")
        why += "; GPU builds every other piece"
    elif holder:
        why += f"; GPU held by {holder}"
    print("loading voice", file=sys.stderr, flush=True)
    pipes: dict[str, object] = {}
    for name in devices:
        try:
            pipes[name] = open_pipeline(name, threads=threads if name == "CPU" else None)
        except Exception as exc:
            print(f"could not load on {name}: {short_error(exc)}", file=sys.stderr)
    if not pipes:
        raise SystemExit("Speech did not start. No chip loaded Kokoro.")
    names = list(pipes)
    chunks = split_chunks(text, limit=280)
    if not chunks:
        raise SystemExit("Nothing to speak.")
    print(f"pieces {len(chunks)}", file=sys.stderr, flush=True)
    made: list[np.ndarray | None] = [None] * len(chunks)
    rate = 24000
    errors: list[str] = []
    embeddings = {name: load_embedding(pipes[name], voice) for name in names}

    def make_one(name: str, index: int) -> bool:
        nonlocal rate
        wait_under_ceiling(ceiling)
        try:
            result = pipes[name].generate(chunks[index], embeddings[name], language=language, speed=speed)
        except Exception as exc:
            errors.append(f"{name} chunk {index}: {short_error(exc)}")
            return False
        rate = int(result.output_sample_rate) or rate
        made[index] = waveform(result.speeches[0])
        print(f"made {index + 1}/{len(chunks)} {name}", file=sys.stderr, flush=True)
        return True

    def make_many(name: str, indexes: list[int]) -> None:
        for index in indexes:
            if not make_one(name, index):
                return

    if len(names) == 1:
        make_many(names[0], list(range(len(chunks))))
    else:
        workers = []
        for offset, name in enumerate(names):
            indexes = list(range(offset, len(chunks), len(names)))
            thread = threading.Thread(target=make_many, args=(name, indexes), daemon=True)
            workers.append(thread)
            thread.start()
        for thread in workers:
            thread.join()
    fallback = "CPU" if "CPU" in pipes else names[0]
    for index, piece in enumerate(made):
        if piece is None:
            make_one(fallback, index)
    if any(piece is None for piece in made):
        raise SystemExit("Speech was interrupted. " + " | ".join(errors))
    gap = np.zeros(int(rate * 0.02), dtype=np.float32)
    audio = made[0]
    for piece in made[1:]:
        audio = np.concatenate([audio, gap, piece])
    used = "+".join(names)
    print(
        f"device {used}  voice {voice}  lang {language}  chunks {len(chunks)}  words {len(text.split())}  ({why})",
        file=sys.stderr,
        flush=True,
    )
    if out_path is not None:
        write_wav(out_path, audio, rate)
        print(f"wrote {out_path}", file=sys.stderr, flush=True)
    if play:
        play_pcm(audio, rate)


def speak(text: str, device: str, voice: str, language: str, speed: float, play: bool, out_path: Path | None, ceiling: float | None = None, stream: bool = False, threads: int | None = None) -> None:
    if stream:
        speak_buffered(text, device, voice, language, speed, play, out_path, ceiling, threads)
        return
    if play:
        claim_playback()
    order, why = choose_device(device, package_c(), ceiling)
    if free_mb() < MIN_FREE_MB:
        raise SystemExit(f"Only {free_mb()} MB of RAM is free. Speech needs {MIN_FREE_MB} MB.")
    if not (MODEL_DIR / "openvino_model.xml").is_file():
        raise SystemExit(f"Kokoro model not found: {MODEL_DIR}")

    pipe = None
    used = None
    errors: list[str] = []
    for candidate in order:
        try:
            pipe = open_pipeline(candidate)
            used = candidate
            break
        except Exception as exc:
            errors.append(f"{candidate}: {short_error(exc)}")
            print(f"could not load on {candidate}: {short_error(exc)}", file=sys.stderr)
    if pipe is None or used is None:
        raise SystemExit("Speech did not start. " + " | ".join(errors))

    embedding = load_embedding(pipe, voice)
    chunks = split_chunks(text)
    print(
        f"device {used}  voice {voice}  lang {language}  chunks {len(chunks)}  ({why})",
        file=sys.stderr,
    )

    stop = threading.Event()
    audio_queue: queue.Queue[Path | None] = queue.Queue()
    player = None
    if play:
        player = threading.Thread(target=play_queue, args=(audio_queue, stop), daemon=True)
        player.start()

    def halt(_signum, _frame):
        stop.set()
        audio_queue.put(None)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, halt)
    signal.signal(signal.SIGTERM, halt)
    pieces: list[np.ndarray] = []
    rate = 24000
    tmp = Path(tempfile.mkdtemp(prefix="say-"))
    try:
        for index, chunk in enumerate(chunks, start=1):
            if stop.is_set():
                break
            temp_now = package_c()
            stop_at = ceiling if ceiling is not None else 94.0
            if temp_now is not None and temp_now >= stop_at:
                print(
                    f"stopped before chunk {index}, package {temp_now:.0f} C",
                    file=sys.stderr,
                )
                break
            result = pipe.generate(chunk, embedding, language=language, speed=speed)
            rate = int(result.output_sample_rate) or rate
            audio = waveform(result.speeches[0])
            pieces.append(audio)
            if play:
                path = tmp / f"{index:04d}.wav"
                write_wav(path, audio, rate)
                audio_queue.put(path)
            print(f"spoke {index}/{len(chunks)}", file=sys.stderr)
        if play:
            audio_queue.put(None)
            if player is not None:
                player.join()
        if out_path is not None and pieces:
            gap = np.zeros(int(rate * 0.06), dtype=np.float32)
            joined = pieces[0]
            for piece in pieces[1:]:
                joined = np.concatenate([joined, gap, piece])
            write_wav(out_path, joined, rate)
            print(f"wrote {out_path}", file=sys.stderr)
    finally:
        if play:
            stop.set()
            audio_queue.put(None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Speak text with local Kokoro. Switches among NPU, GPU, and CPU.",
    )
    parser.add_argument("text", nargs="*", help="Words to speak. If omitted, read a file or stdin.")
    parser.add_argument("--file", type=Path, help="Read this text file instead.")
    parser.add_argument("--device", default="", choices=["", "auto", "cpu", "gpu", "npu", "CPU", "GPU", "NPU"])
    parser.add_argument("--ceiling", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--stream", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--hook", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--voice", default="", help="Kokoro voice id, for example af_heart or ef_dora.")
    parser.add_argument("--lang", default="", help="en-us, en-gb, es, fr-fr, hi, it, ja, pt-br, zh.")
    parser.add_argument("--speed", type=float, default=1.0, help="1.0 is normal. 0.9 is a bit slower.")
    parser.add_argument("--out", type=Path, help="Also write a wav file.")
    parser.add_argument("--no-play", action="store_true", help="Write audio only. Do not play it.")
    parser.add_argument("--all", action="store_true", help=f"Speak the whole text. The default cap is {DEFAULT_CHAR_CAP} characters.")
    parser.add_argument("--dry", action="store_true", help="Print the chip choice and the cleaned text. Do not load the model.")
    parser.add_argument("--list-voices", action="store_true", help="List voice ids shipped with the model.")
    return parser


def read_input(args: argparse.Namespace) -> str:
    if args.hook:
        return sys.stdin.read()
    if args.file:
        return args.file.read_text(encoding="utf-8")
    if args.text:
        return " ".join(args.text)
    if sys.stdin.isatty():
        return last_answer()
    return sys.stdin.read()


def print_status() -> None:
    state = load_state()
    hearing = "on" if state.get("hear") else "off"
    print(f"hearing {hearing}")
    print(f"device {state.get('device', 'cpu')}")
    print("say on      speak each new answer")
    print("say off     stay quiet, and cut audio that is playing")
    print("say         speak the last answer once")
    print("say stop    cut the audio")
    print("say device cpu|gpu|npu|auto")


def control(argv: list[str]) -> None:
    command = argv[0]
    state = load_state()
    if command == "on":
        state["hear"] = True
        save_state(state)
        print("hearing on")
        print("New answers will be spoken after you start a new grok session.")
        return
    if command == "off":
        state["hear"] = False
        save_state(state)
        stop_playback()
        print("hearing off")
        return
    if command == "toggle":
        state["hear"] = not bool(state.get("hear"))
        save_state(state)
        stop_playback()
        print("hearing on" if state["hear"] else "hearing off")
        return
    if command == "status":
        print_status()
        return
    if command == "stop":
        stop_playback()
        print("stopped")
        return
    if command == "device":
        if len(argv) < 2:
            print(state.get("device", "cpu"))
            return
        choice = argv[1].lower()
        if choice not in {"cpu", "gpu", "npu", "auto"}:
            raise SystemExit("device must be cpu, gpu, npu, or auto")
        state["device"] = choice
        save_state(state)
        print(f"device {choice}")
        return
    if command == "last":
        sys.argv = [sys.argv[0], *argv[1:]]
        main_speak(last_answer_text=last_answer())
        return
    raise SystemExit(f"Unknown command {command}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in {"on", "off", "toggle", "status", "stop", "last", "device"}:
        control(sys.argv[1:])
        return
    main_speak()


def main_speak(last_answer_text: str | None = None) -> None:
    args = build_parser().parse_args()
    if args.list_voices:
        found = voices()
        if not found:
            raise SystemExit(f"No voices yet. The model folder is {MODEL_DIR}")
        print("\n".join(found))
        return

    if args.hook and not load_state().get("hear"):
        return
    raw = last_answer_text if last_answer_text is not None else read_input(args)
    text = clean_text(raw)
    if not text:
        raise SystemExit("Nothing to speak. say on reads new answers. say speaks the last one.")
    if not args.all and len(text) > DEFAULT_CHAR_CAP:
        text = text[:DEFAULT_CHAR_CAP].rsplit(" ", 1)[0]
        print(f"capped at {DEFAULT_CHAR_CAP} characters. Use --all for the rest.", file=sys.stderr)

    state = load_state()
    device = args.device or state.get("device") or "cpu"
    language = args.lang.strip().lower()
    voice = args.voice.strip() or state.get("voice") or ""
    if not language:
        language = "es" if looks_spanish(text) else "en-us"
    if voice:
        prefix = voice.split("_", 1)[0]
        if not args.lang and prefix in VOICE_LANG:
            language = VOICE_LANG[prefix]
    else:
        voice = LANG_VOICE.get(language, "af_heart")

    temp = package_c()
    if args.dry:
        order, why = choose_device(device, temp, args.ceiling)
        print(f"would try {' then '.join(order)}")
        print(why)
        print(f"voice {voice}  lang {language}")
        print(text)
        return

    if args.no_play and args.out is None:
        raise SystemExit("Use --out with --no-play, or the audio has nowhere to go.")
    speak(
        text, device, voice, language, args.speed,
        play=not args.no_play, out_path=args.out,
        ceiling=args.ceiling, stream=args.stream, threads=args.threads,
    )


if __name__ == "__main__":
    main()
