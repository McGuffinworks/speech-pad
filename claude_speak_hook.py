#!/usr/bin/env python3
"""Claude Code Stop hook: when the speech pad sent Claude a message, speak Claude's answer on the pad.

The pad writes ~/.speechpad/claude-pad-pending (holding the message file name) when it sends to
Claude. The reply is spoken only if this session's transcript mentions that file, i.e. this session answered it.
The text goes to the pad's reply queue (POST /api/speak), which waits while the user is talking.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings

PENDING = settings.HOME / "claude-pad-pending"
LOG = settings.HOME / "claude-hook.log"
PAD = f"http://127.0.0.1:{settings.PORT}/api/speak"


def log(msg: str) -> None:
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as h:
            h.write(msg + "\n")
    except OSError:
        pass


def last_reply(event: dict) -> str:
    text = event.get("last_assistant_message") or event.get("lastAssistantMessage") or ""
    if text:
        return str(text)
    tp = event.get("transcript_path")
    if not tp or not Path(tp).is_file():
        return ""
    last = ""
    for line in Path(tp).read_text(encoding="utf-8", errors="replace").splitlines()[-400:]:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = row.get("message") or {}
        if row.get("type") == "assistant" and isinstance(msg.get("content"), list):
            parts = [c.get("text", "") for c in msg["content"] if c.get("type") == "text"]
            if any(p.strip() for p in parts):
                last = "\n".join(parts)
    return last


def for_speech(md: str) -> str:
    s = re.sub(r"```.*?```", " (code shown on screen) ", md, flags=re.S)
    s = re.sub(r"^\s*\|.*\|\s*$", "", s, flags=re.M)            # tables
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)               # links -> text
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"^\s{0,3}#+\s*", "", s, flags=re.M)
    s = re.sub(r"[*_~>]+", "", s)
    s = re.sub(r"^\s*[-•]\s+", "", s, flags=re.M)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"[✅❌⚠️⏳⊘⛓]", "", s)
    return " ".join(s.split())[:6000]


def main() -> None:
    raw = sys.stdin.read()
    if not raw.strip() or not PENDING.is_file():
        return
    event = json.loads(raw)
    name = PENDING.read_text(encoding="utf-8").strip()
    tp = event.get("transcript_path") or ""
    try:
        seen = name and Path(tp).is_file() and name in Path(tp).read_text(encoding="utf-8", errors="replace")[-400000:]
    except OSError:
        seen = False
    if not seen:
        return                      # another session, or the pad message wasn't handled yet
    text = for_speech(last_reply(event))
    if not text:
        return
    PENDING.unlink(missing_ok=True)
    try:
        req = urllib.request.Request(PAD, data=json.dumps({"text": text, "lang": "en"}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5).read()
        log(f"spoke reply to {name}: {len(text)} chars")
    except Exception as exc:        # pad not running: never block Claude
        log(f"pad unreachable for {name}: {exc}")


if __name__ == "__main__":
    main()
