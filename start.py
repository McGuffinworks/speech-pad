#!/usr/bin/env python3
"""Start Speech Pad on Windows, an Apple-chip Mac or Linux. Asks before it downloads anything.

    python start.py          (--yes answers yes to every question)
"""
import os, platform, shutil, subprocess, sys, threading, time, venv, webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("SPEECHPAD_MODELS", HERE / "models"))
PORT = os.environ.get("SPEECHPAD_PORT", "8101")
NEEDED = ("whisper-large-v3-turbo-int8-ov", "Kokoro-82M-int8-ov")


def yes(question):
    return "--yes" in sys.argv or input(question + " [y/N] ").strip().lower().startswith("y")


def main():
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is needed.")
    if sys.platform == "darwin" and platform.machine() != "arm64":
        sys.exit("On a Mac this needs an Apple chip (M1 or newer). Intel Macs are not supported.")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is missing. Mac: brew install ffmpeg   Windows: winget install ffmpeg   Then run this again.")
    py = HERE / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        if not yes("Install the speech packages into this folder (.venv)?"):
            sys.exit("Nothing installed.")
        venv.create(HERE / ".venv", with_pip=True)
        subprocess.run([str(py), "-m", "pip", "install", "-r", str(HERE / "requirements.txt")], check=True)
    missing = [m for m in NEEDED if not (MODELS / m).is_dir()]
    if missing:
        if not yes("Download the voice models from Hugging Face (about 1 GB)?"):
            sys.exit("No models, so nothing to start.")
        for m in missing:
            subprocess.run([str(py), "-c", "import sys; from huggingface_hub import snapshot_download as get; "
                            "get('OpenVINO/' + sys.argv[1], local_dir=sys.argv[2])", m, str(MODELS / m)], check=True)
    if "--no-open" not in sys.argv:
        threading.Thread(target=lambda: (time.sleep(4), webbrowser.open(f"http://127.0.0.1:{PORT}/")), daemon=True).start()
    env = dict(os.environ, PYTHONUTF8="1")
    try:
        sys.exit(subprocess.call([str(py), str(HERE / "pad.py")], env=env))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
