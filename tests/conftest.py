import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
AI_ENGINE_DIR = TESTS_DIR.parent / "services" / "ai-engine"

sys.path.insert(0, str(AI_ENGINE_DIR))
sys.path.insert(0, str(TESTS_DIR))
