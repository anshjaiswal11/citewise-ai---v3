"""Stage just the stateless API. Model weights load at runtime."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
stage = ROOT.parent / "backend/private/generation"
stage.mkdir(exist_ok=True, parents=True)
for filename in ["requirements.txt", "app.py", "vercel.json", ".python-version"]:
    shutil.copy(ROOT / filename, stage / filename)
(stage / ".vercelignore").write_text("weights/\n.env*\n__pycache__/\n")
