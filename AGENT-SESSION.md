# Answering the speech pad

The user talks into the speech pad. Each thing they say arrives as a new file:

- Claude: `~/.speechpad/to-claude/speech-pad-*.md`
- Grok, or any other agent: `~/.speechpad/to-grok/speech-pad-*.md`

1. Note the files already there, then watch the folder for new ones.
2. Read each new file in full. It is the user speaking to you: answer it.
3. Keep answers short and easy to say aloud.

**Speaking back.** Claude Code: add `claude_speak_hook.py` as a Stop hook and your answer is read out. Any other agent: check `GET http://127.0.0.1:8101/api/queue`, and when nobody is recording, `POST http://127.0.0.1:8101/api/speak` with `{"text":"...","lang":"en"}`.
