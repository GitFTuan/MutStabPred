"""Set the project root, source import path and working directory for CLI scripts."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)
