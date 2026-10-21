import os
import time

import httpx
import streamlit as st
from PIL import Image

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

PIPELINES = [
    ("traditional", "Pipeline tradycyjny\n(YOLO + CNN)"),
    ("multimodal", "Pipeline multimodalny\n(Moondream2)"),
    ("qwen_vl", "Pipeline VLM\n(Qwen2.5-VL)"),
]


def main():
    st.set_page_config(page_title="Car Vision VLM", layout="wide")
    st.title("System rozpoznawania pojazdów")
    st.markdown(
        "Porównanie pipeline'ów: tradycyjny (YOLO + CNN), multimodalny (Moondream2) i VLM (Qwen2.5-VL)"
    )

    uploaded = st.file_uploader("Wgraj zdjęcie samochodu", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        request_id = None
        results: dict[str, dict] = {}

        col1, col2 = st.columns([1, 2])
        with col1:
            img = Image.open(uploaded)
            st.image(img, caption="Wgrane zdjęcie", use_container_width=True)

        with col2:
            with st.spinner("Przetwarzanie przez wszystkie pipeline'y..."):
                files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
                resp = httpx.post(f"{BACKEND_URL}/predict", files=files, timeout=30)
                data = resp.json()

            request_id = data["request_id"]
            st.success(f"Request ID: {request_id}")

            for key, _label in PIPELINES:
                task_id = data.get(f"{key}_task_id")
                results[key] = _poll_results(task_id) if task_id else {"error": "brak task_id"}

            cols = st.columns(len(PIPELINES))
            for (key, label), col in zip(PIPELINES, cols, strict=True):
                with col:
                    st.subheader(label)
                    _display_result(results[key])

        if request_id:
            st.markdown("---")
            st.subheader("Oferty sprzedaży (Otomoto)")
            with st.spinner("Szukam ofert (scraper działa w tle)..."):
                listings = _poll_listings(request_id)
            _display_listings(listings)


def _poll_listings(request_id: str, max_attempts=20, delay=3):
    for _ in range(max_attempts):
        try:
            resp = httpx.get(f"{BACKEND_URL}/listings/{request_id}", timeout=10)
            data = resp.json()
            if data.get("listings"):
                return data["listings"]
        except Exception:
            pass
        time.sleep(delay)
    return []


def _display_listings(listings: list[dict]):
    if not listings:
        st.info("Brak ofert — scraper może potrzebować więcej czasu.")
        return

    for listing in listings:
        title = listing.get("title", "?")
        url = listing.get("url")
        price = listing.get("price_pln")
        year = listing.get("year")
        mileage = listing.get("mileage_km")
        fuel = listing.get("fuel_type")

        parts = []
        if price:
            parts.append(f"{price:,} PLN".replace(",", " "))
        if year:
            parts.append(str(year))
        if mileage:
            parts.append(f"{mileage:,} km".replace(",", " "))
        if fuel:
            parts.append(fuel)
        details = " • ".join(parts)

        if url:
            st.markdown(f"- [{title}]({url}) — {details}")
        else:
            st.markdown(f"- {title} — {details}")


def _poll_results(task_id: str, max_attempts=30, delay=1):
    for _ in range(max_attempts):
        resp = httpx.get(f"{BACKEND_URL}/results/{task_id}", timeout=10)
        data = resp.json()
        if data["status"] == "completed":
            return data["result"]
        if data["status"] == "failed":
            return {"error": data.get("error", "Unknown error")}
        time.sleep(delay)
    return {"error": "timeout"}


def _display_result(result: dict):
    if "error" in result:
        st.error(f"Błąd: {result['error']}")
        return

    if not result:
        st.warning("Brak wyniku")
        return

    make = result.get("make", "?")
    model = result.get("model", "?")
    conf = result.get("confidence", 0)
    time_ms = result.get("inference_time_ms", 0)
    vram = result.get("vram_peak_mb", 0)

    st.metric("Marka", make)
    st.metric("Model", model)
    st.metric("Pewność", f"{conf:.1%}")
    st.metric("Czas inferencji", f"{time_ms:.0f} ms")
    st.metric("VRAM", f"{vram:.0f} MB")


if __name__ == "__main__":
    main()
