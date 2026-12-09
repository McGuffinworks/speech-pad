#!/usr/bin/env python3
"""Real check: start the pad, make speech from a sentence, then hear that speech back."""
import json, os, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PORT = os.environ.get("SPEECHPAD_PORT", "8191")
env = dict(os.environ, SPEECHPAD_PORT=PORT, SPEECHPAD_HOME=tempfile.mkdtemp(), PAD_STT_DEVICE="CPU", PYTHONUTF8="1")


def call(path, data=None, kind="application/json", timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, headers={"Content-Type": kind})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


pad = subprocess.Popen([sys.executable, str(HERE / "pad.py")], env=env)
try:
    for _ in range(120):
        try:
            call("/api/status", timeout=5)
            break
        except Exception:
            assert pad.poll() is None, "the pad stopped while starting"
            time.sleep(1)
    for lang, text, word in (("en", "The garden is very quiet this morning.", "garden"),
                             ("es", "La biblioteca abre mañana por la tarde.", "biblioteca")):
        t = time.time()
        mp3 = call("/api/mp3", json.dumps({"text": text, "lang": lang}).encode())
        spoke = time.time() - t
        t = time.time()
        heard = json.loads(call(f"/api/hear?lang={lang}", mp3, "application/octet-stream"))
        said = json.dumps(heard, ensure_ascii=False)
        print(f"{lang}: voice {len(mp3)} bytes in {spoke:.1f}s, heard back in {time.time() - t:.1f}s: {said[:160]}", flush=True)
        assert word in said.lower(), f"did not hear '{word}'"
    print("ROUND TRIP OK")
finally:
    pad.terminate()
    pad.wait(30)
