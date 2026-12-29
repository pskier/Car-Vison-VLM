import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "slugs",
    Path(__file__).resolve().parents[1] / "services" / "scraper-service" / "src" / "slugs.py",
)
slugs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(slugs)


def test_exceptions():
    assert slugs.build_url("BMW", "3 Series").endswith("/bmw/seria-3?page=1")
    assert "/mercedes-benz/c-klasa" in slugs.build_url("Mercedes-Benz", "C-Class")


def test_default_slugify():
    assert slugs.to_slugs("Skoda", "Octavia") == ("skoda", "octavia")
    assert slugs.slugify("Škoda Çrazy") == "skoda-crazy"


def test_unknown_model_searches_by_make_only():
    assert slugs.build_url("Audi", "unknown") == "https://www.otomoto.pl/osobowe/audi?page=1"
    assert slugs.build_url("Audi", None).count("/") == 4
