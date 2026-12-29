"""Czyste funkcje pomocnicze UI (bez Streamlit): formatowanie i agregaty ofert."""

from __future__ import annotations

import statistics
from collections.abc import Iterable
from typing import Any


def format_pln(value: int | None) -> str:
    return f"{value:,} PLN".replace(",", " ") if value else "brak ceny"


def format_km(value: int | None) -> str:
    return f"{value:,} km".replace(",", " ") if value else "-"


def safe_http_url(url: str | None) -> str | None:
    """Zwraca URL tylko dla http(s); inne schematy (javascript:, data:) są odrzucane."""
    if url and url.lower().startswith(("http://", "https://")):
        return url
    return None


def markdown_link_text(text: str | None) -> str:
    """Tekst bezpieczny w składni [tekst](url) w Markdown."""
    return (text or "Oferta").replace("[", "(").replace("]", ")").replace(
        "\n", " "
    ).strip() or "Oferta"


def summarize_listings(listings: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    items = list(listings)
    if not items:
        return None
    prices = [x["price_pln"] for x in items if x.get("price_pln")]
    years = [x["year"] for x in items if x.get("year")]
    miles = [x["mileage_km"] for x in items if x.get("mileage_km")]
    fuels = [x["fuel_type"] for x in items if x.get("fuel_type")]
    top_fuel = max(set(fuels), key=fuels.count) if fuels else None
    return {
        "count": len(items),
        "price_median": int(statistics.median(prices)) if prices else None,
        "price_min": min(prices) if prices else None,
        "price_max": max(prices) if prices else None,
        "year_min": min(years) if years else None,
        "year_max": max(years) if years else None,
        "mileage_median": int(statistics.median(miles)) if miles else None,
        "top_fuel": top_fuel,
    }


def pick_winner(predictions: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    return next((p for p in predictions if p.get("is_winner")), None)
