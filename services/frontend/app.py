import hashlib
import os
import time

import httpx
import pandas as pd
import streamlit as st
from PIL import Image
from summary import (
    format_km,
    format_pln,
    markdown_link_text,
    pick_winner,
    safe_http_url,
    summarize_listings,
)

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
POLL_INTERVAL_S = 1.5
RESULT_TIMEOUT_S = 300
LISTINGS_TIMEOUT_S = 60

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
h1 {font-weight: 600; letter-spacing: -0.5px;}
.vehicle-title {font-size: 1.8rem; font-weight: 600; margin: 0;}
.vehicle-sub {color: #6b7280; margin-top: 0.2rem;}
.muted {color: #6b7280; font-size: 0.9rem;}
</style>
"""


@st.cache_data(ttl=30, show_spinner=False)
def fetch_pipelines() -> list[dict]:
    resp = httpx.get(f"{BACKEND_URL}/pipelines", timeout=10)
    resp.raise_for_status()
    return resp.json()["pipelines"]


def main() -> None:
    st.set_page_config(page_title="Car Vision VLM", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Rozpoznawanie marki i modelu samochodu")
    st.caption(
        "Porównanie klasycznego klasyfikatora CNN z modelami wizyjno-językowymi (VLM) "
        "oraz wyszukiwanie pasujących ofert na Otomoto."
    )

    try:
        pipelines = [p for p in fetch_pipelines() if p.get("available")]
    except httpx.HTTPError:
        st.error("Backend jest niedostępny. Sprawdź, czy usługi zostały uruchomione.")
        return
    if not pipelines:
        st.warning("Brak dostępnych modeli: ai-engine nie załadował żadnego pipeline'u.")
        return

    labels = {p["id"]: p["label"] for p in pipelines}
    with st.sidebar:
        st.header("Ustawienia")
        chosen = st.multiselect(
            "Modele do porównania",
            options=list(labels),
            default=list(labels),
            format_func=lambda pid: labels[pid],
        )
        st.caption("Wszystkie wybrane modele analizują to samo zdjęcie.")

    uploaded = st.file_uploader("Zdjęcie samochodu", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.info("Wgraj zdjęcie samochodu, aby rozpocząć analizę.")
        return
    if not chosen:
        st.warning("Wybierz co najmniej jeden model w panelu bocznym.")
        return

    image_bytes = uploaded.getvalue()
    run_key = hashlib.sha256(image_bytes + ",".join(sorted(chosen)).encode()).hexdigest()
    state = st.session_state.setdefault("run", {})
    if state.get("key") != run_key:
        state.clear()
        state["key"] = run_key
        with st.status("Analiza zdjęcia…", expanded=True) as status:
            outcome = _run_prediction(uploaded.name, image_bytes, uploaded.type, chosen, labels)
            if outcome is None:
                status.update(label="Analiza nie powiodła się", state="error")
                state.clear()
                return
            state.update(outcome)
            status.update(label="Analiza zakończona", state="complete", expanded=False)

    _render_report(Image.open(uploaded), state, labels)


def _run_prediction(name, image_bytes, mime, chosen, labels) -> dict | None:
    try:
        resp = httpx.post(
            f"{BACKEND_URL}/predict",
            params={"pipelines": ",".join(chosen)},
            files={"file": (name, image_bytes, mime)},
            timeout=30,
        )
    except httpx.HTTPError:
        st.error("Nie udało się połączyć z backendem.")
        return None
    if resp.status_code != 200:
        detail = resp.json().get("detail", resp.status_code) if resp.content else resp.status_code
        st.error(f"Zdjęcie zostało odrzucone: {detail}")
        return None
    request_id = resp.json()["request_id"]

    placeholder = st.empty()
    deadline = time.monotonic() + RESULT_TIMEOUT_S
    data: dict = {}
    while time.monotonic() < deadline:
        try:
            data = httpx.get(f"{BACKEND_URL}/requests/{request_id}", timeout=10).json()
        except (httpx.HTTPError, ValueError):
            time.sleep(POLL_INTERVAL_S)
            continue
        done, total = len(data.get("predictions", [])), len(chosen)
        placeholder.progress(min(done / total, 1.0), text=f"Ukończono {done} z {total} modeli")
        if data.get("complete"):
            break
        time.sleep(POLL_INTERVAL_S)
    placeholder.empty()

    # Zwycięzca jest ustawiany po zapisie ostatniej predykcji; chwilę poczekaj na flagę.
    for _ in range(5):
        if pick_winner(data.get("predictions", [])) or not data.get("predictions"):
            break
        time.sleep(1)
        data = httpx.get(f"{BACKEND_URL}/requests/{request_id}", timeout=10).json()

    return {"request_id": request_id, "data": data, "listings": None, "listings_checked_at": 0.0}


def _render_report(image: Image.Image, state: dict, labels: dict[str, str]) -> None:
    data = state["data"]
    preds = data.get("predictions", [])
    winner = pick_winner(preds)

    col_img, col_info = st.columns([1, 1.4], gap="large")
    with col_img:
        st.image(image, caption="Analizowane zdjęcie", use_container_width=True)
    with col_info:
        st.subheader("Rozpoznany pojazd")
        if winner:
            st.markdown(
                f'<p class="vehicle-title">{_esc(winner.get("make"))} {_esc(winner.get("model"))}</p>'
                f'<p class="vehicle-sub">Wynik wybrany spośród modeli: {_esc(labels.get(winner["pipeline"], winner["pipeline"]))}</p>',
                unsafe_allow_html=True,
            )
        else:
            st.warning("Żaden model nie rozpoznał pojazdu z wystarczającą pewnością.")
        pending = data.get("pending", [])
        if pending:
            st.caption(
                "Brak wyniku w limicie czasu: " + ", ".join(labels.get(p, p) for p in pending)
            )

    st.markdown("### Porównanie modeli")
    st.dataframe(_results_table(preds, labels), hide_index=True, use_container_width=True)
    st.caption(
        "Pewność modeli nie jest wprost porównywalna: CNN zwraca prawdopodobieństwo softmax, "
        "Qwen — średnie prawdopodobieństwo tokenów odpowiedzi, a Moondream2 nie udostępnia pewności."
    )

    with st.expander("Szczegóły techniczne"):
        st.write(f"Identyfikator zapytania: `{state['request_id']}`")
        for p in preds:
            if p.get("status") == "error":
                st.write(f"{labels.get(p['pipeline'], p['pipeline'])}: błąd — {p.get('error')}")

    st.markdown("---")
    st.markdown("### Oferty sprzedaży (Otomoto)")
    if not winner:
        st.info("Wyszukiwanie ofert wymaga rozpoznanego pojazdu.")
        return
    _render_listings(state)


def _results_table(preds: list[dict], labels: dict[str, str]) -> pd.DataFrame:
    rows = []
    for p in sorted(preds, key=lambda x: labels.get(x["pipeline"], x["pipeline"])):
        ok = p.get("status") != "error"
        conf = p.get("confidence")
        rows.append(
            {
                "Model": labels.get(p["pipeline"], p["pipeline"]),
                "Marka": (p.get("make") or "-") if ok else "błąd",
                "Model pojazdu": (p.get("model") or "-") if ok else "-",
                "Pewność": f"{conf:.0%}" if ok and conf is not None else "-",
                "Czas [ms]": f"{p['inference_time_ms']:.0f}"
                if ok and p.get("inference_time_ms") is not None
                else "-",
                "VRAM [MB]": f"{p['vram_peak_mb']:.0f}" if ok and p.get("vram_peak_mb") else "-",
                "Wybrany": "tak" if p.get("is_winner") else "",
            }
        )
    return pd.DataFrame(rows)


def _render_listings(state: dict) -> None:
    if state["listings"] is None:
        with st.spinner("Wyszukiwanie ofert…"):
            state["listings"] = _poll_listings(state["request_id"])
    listings = state["listings"]
    if not listings:
        st.info(
            "Nie znaleziono ofert. Wyszukiwanie mogło potrwać zbyt długo albo serwis nie zwrócił wyników."
        )
        if st.button("Sprawdź ponownie"):
            state["listings"] = None
            st.rerun()
        return

    summary = summarize_listings(listings)
    if summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Liczba ofert", summary["count"])
        c2.metric("Mediana ceny", format_pln(summary["price_median"]))
        years = (
            f"{summary['year_min']}-{summary['year_max']}"
            if summary["year_min"] and summary["year_max"]
            else "-"
        )
        c3.metric("Rocznik", years)
        c4.metric("Mediana przebiegu", format_km(summary["mileage_median"]))
        st.caption(
            "Dane pochodzą z pierwszej strony wyników Otomoto i mają charakter orientacyjny; "
            "nie są pełną statystyką rynku."
        )

    for item in listings:
        _render_listing_card(item)


def _render_listing_card(item: dict) -> None:
    url = safe_http_url(item.get("url"))
    image_url = safe_http_url(item.get("image_url"))
    title = markdown_link_text(item.get("title"))
    with st.container(border=True):
        c_img, c_txt = st.columns([1, 2.4], gap="medium")
        with c_img:
            if image_url:
                st.image(image_url, use_container_width=True)
            else:
                st.caption("Brak zdjęcia")
        with c_txt:
            st.markdown(f"#### [{title}]({url})" if url else f"#### {title}")
            st.markdown(f"**{format_pln(item.get('price_pln'))}**")
            facts = [
                ("Rok produkcji", item.get("year")),
                ("Przebieg", format_km(item.get("mileage_km")) if item.get("mileage_km") else None),
                ("Paliwo", item.get("fuel_type")),
                ("Skrzynia biegów", item.get("gearbox")),
            ]
            st.markdown(
                "  \n".join(f"<span class='muted'>{k}:</span> {_esc(v)}" for k, v in facts if v)
                or "<span class='muted'>Brak dodatkowych danych</span>",
                unsafe_allow_html=True,
            )


def _poll_listings(request_id: str) -> list[dict]:
    deadline = time.monotonic() + LISTINGS_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            data = httpx.get(f"{BACKEND_URL}/listings/{request_id}", timeout=10).json()
            if data.get("listings"):
                return data["listings"]
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(3)
    return []


def _esc(value) -> str:
    import html

    return html.escape(str(value)) if value is not None else ""


if __name__ == "__main__":
    main()
