import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "fe_summary", Path(__file__).resolve().parents[1] / "services" / "frontend" / "summary.py"
)
fe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fe)


def test_format():
    assert fe.format_pln(125900) == "125 900 PLN"
    assert fe.format_pln(None) == "brak ceny"
    assert fe.format_km(98000) == "98 000 km"


def test_safe_url_rejects_other_schemes():
    assert fe.safe_http_url("https://a.pl/x") == "https://a.pl/x"
    assert fe.safe_http_url("javascript:alert(1)") is None
    assert fe.safe_http_url("data:image/png;base64,xx") is None
    assert fe.safe_http_url(None) is None


def test_link_text_escapes_brackets():
    assert fe.markdown_link_text("Audi [A3](x)\nTDI") == "Audi (A3)(x) TDI"
    assert fe.markdown_link_text("") == "Oferta"


def test_summarize():
    items = [
        {"price_pln": 10000, "year": 2010, "mileage_km": 200000, "fuel_type": "Diesel"},
        {"price_pln": 30000, "year": 2018, "mileage_km": 100000, "fuel_type": "Diesel"},
        {"price_pln": None, "year": None, "mileage_km": None, "fuel_type": "Benzyna"},
    ]
    s = fe.summarize_listings(items)
    assert s["count"] == 3 and s["price_median"] == 20000
    assert (s["year_min"], s["year_max"]) == (2010, 2018)
    assert s["top_fuel"] == "Diesel"
    assert fe.summarize_listings([]) is None


def test_pick_winner():
    assert fe.pick_winner([{"is_winner": False}, {"is_winner": True, "x": 1}])["x"] == 1
    assert fe.pick_winner([]) is None
