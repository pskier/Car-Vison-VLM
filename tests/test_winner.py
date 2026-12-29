import importlib.util
from pathlib import Path
from types import SimpleNamespace

_spec = importlib.util.spec_from_file_location(
    "winner", Path(__file__).resolve().parents[1] / "services" / "backend-api" / "src" / "winner.py"
)
winner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(winner)


def pred(make, model, rank=100, conf=0.5, status="ok"):
    return SimpleNamespace(
        predicted_make=make, predicted_model=model, rank=rank, confidence=conf, status=status
    )


def test_prefers_known_model_over_rank():
    a = pred("Audi", "unknown", rank=1)
    b = pred("Audi", "A3", rank=50)
    assert winner.pick_winner([a, b]) is b


def test_prefers_lower_rank_then_confidence():
    a = pred("Audi", "A3", rank=20, conf=0.9)
    b = pred("Audi", "A4", rank=10, conf=0.1)
    c = pred("Audi", "A5", rank=10, conf=0.8)
    assert winner.pick_winner([a, b, c]) is c


def test_ignores_errors_and_unknown_make():
    assert winner.pick_winner([pred("unknown", "x"), pred("Audi", "A3", status="error")]) is None


def test_empty():
    assert winner.pick_winner([]) is None
