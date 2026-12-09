# Set up the speech pad with your AI

**You:** open this folder in an AI coding agent that can run commands (Claude Code, Codex, Gemini CLI…) and paste:

> Read SETUP-WITH-AI.md and fit this speech pad to my computer. Ask me before you download or install anything.

Everything below is for the agent.

---

Built on one Linux laptop with an Intel NPU. **Port** it to this machine, then **tune** it.

1. **Inventory.** Write OS, chip, GPU, free RAM and free disk to `MACHINE.md`, measured.
2. **Plan.** Show the user an engine for hearing and one for speaking, with download size and RAM. Wait for a yes.
3. **Port hearing.** `python pad.py --hear-worker` reads one JSON job per line and answers on stdout; keep that protocol and swap what is inside `hear_worker()`. Intel: OpenVINO. Apple: mlx-whisper or whisper.cpp. NVIDIA or plain CPU: faster-whisper.
4. **Port speaking.** `say.py` runs Kokoro through OpenVINO on the CPU. If OpenVINO is awkward here, use Kokoro through ONNX or MLX behind the same functions.
5. **Connect the agent.** Follow `AGENT-SESSION.md`. Show the user any hook before adding it to their settings.

*Done when* the user says a sentence, their agent answers it, and they hear the answer. Write the seconds each part took to `MACHINE.md`.

## macOS and Windows

The engines (OpenVINO, Apache-2.0) ship for Windows 64-bit and Apple-chip Macs, so try this **before porting anything**:

- Windows: install Python and `ffmpeg`, then double-click `start-windows.bat`.
- Mac (M1 or newer): install Python and `ffmpeg`, then double-click `start-mac.command`.

Both ask before downloading packages (`requirements.txt`) and the two voice models (about 1 GB).
`python ci/roundtrip.py` proves speaking and hearing work. Hearing runs on the CPU unless `PAD_STT_DEVICE` says otherwise.
Intel Macs are not supported by these engines: port to whisper.cpp there. Temperature readings are Linux only, so the
heat guard does nothing on Windows and Mac: tell the user.

## What trips people up

- Paths and the port come from `settings.py` (`SPEECHPAD_HOME`, `SPEECHPAD_MODELS`, `SPEECHPAD_PORT`).
- `models/` needs `whisper-large-v3-turbo-int8-ov` and `Kokoro-82M-int8-ov` (OpenVINO format) on Intel. `ffmpeg` must be on the path.
- The page needs microphone permission for `127.0.0.1`. Chrome or Firefox.
- Kokoro memory grows with sentence length: keep the chunk limits.
- `0-11` and `12-21` style core numbers belong to one Intel chip. Pinning is skipped where the system has no support for it.

## Guardrails

Keep the server on `127.0.0.1`: it has no password, and it can hand text to an agent that runs commands. `~/.speechpad` holds what the user said and stays on this machine. Keep `LICENSE` and the creator's credit in place.
