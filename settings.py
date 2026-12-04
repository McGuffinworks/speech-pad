"""Where things live. Change these with environment variables, not by editing the code."""
import os
from pathlib import Path

HOME = Path(os.environ.get("SPEECHPAD_HOME", Path.home() / ".speechpad"))          # messages, state, logs
MODELS = Path(os.environ.get("SPEECHPAD_MODELS", Path(__file__).resolve().parent / "models"))
PORT = int(os.environ.get("SPEECHPAD_PORT", "8101"))
