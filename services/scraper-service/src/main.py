import asyncio
import json
import logging
import os
import random
import re

import redis as redis_lib
from playwright.async_api import async_playwright

from src.slugs import build_url, is_known

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
log = logging.getLogger("scraper")

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/604.1",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
]


def _to_int(text: str | None) -> int | None:
    if not text:
        return None
    digits = re.findall(r"\d", text)
    return int("".join(digits)) if digits else None


class OtomotoScraper:
    def __init__(self):
        self.base_url = "https://www.otomoto.pl/osobowe"

    async def search(self, make: str, model: str | None, max_pages: int = 1) -> list[dict]:
        listings = []

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-infobars",
                    "--window-position=0,0",
                    "--disable-blink-features=AutomationControlled",
                ],
            )
            context = await browser.new_context(
                user_agent=random.choice(USER_AGENTS),
                viewport={"width": 1280, "height": 720},
                locale="pl-PL",
                timezone_id="Europe/Warsaw",
            )

            page = await context.new_page()

            await page.set_extra_http_headers(
                {"Accept-Language": "pl-PL,pl;q=0.9,en-US;q=0.8,en;q=0.7"}
            )

            for page_num in range(1, max_pages + 1):
                url = build_url(make, model, page_num)
                try:
                    await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                    await asyncio.sleep(random.uniform(1, 2))
                    await page.evaluate(
                        "window.scrollTo({top: document.body.scrollHeight, behavior: 'smooth'})"
                    )
                    await asyncio.sleep(0.5)

                    items = await page.query_selector_all("article")
                    for item in items:
                        listing = await self._extract(item)
                        if listing:
                            listings.append(listing)
                except Exception as e:
                    log.warning("Strona %s nie powiodła się: %s", page_num, e)
                    continue

            await browser.close()
        return listings

    async def _extract(self, article) -> dict | None:
        try:
            title_el = await article.query_selector("h2 a")
            price_el = await article.query_selector("h3")

            if not title_el or not price_el:
                return None

            title = (await title_el.inner_text()).strip()
            price_text = (await price_el.inner_text()).strip()
            url = await title_el.get_attribute("href") or ""

            return {
                "title": title,
                "price_pln": _to_int(price_text),
                "year": _to_int(await self._param(article, "year")),
                "mileage_km": _to_int(await self._param(article, "mileage")),
                "fuel_type": await self._param(article, "fuel_type"),
                "gearbox": await self._param(article, "gearbox"),
                "image_url": await self._image(article),
                "url": url if url.startswith("http") else f"https://www.otomoto.pl{url}",
            }
        except Exception:
            return None

    async def _image(self, article) -> str | None:
        """Pierwsze zdjęcie oferty (src, data-src lub pierwszy wpis srcset); tylko http(s)."""
        img = await article.query_selector("img")
        if not img:
            return None
        candidates = [
            await img.get_attribute("src"),
            await img.get_attribute("data-src"),
            (await img.get_attribute("srcset") or "").split(",")[0].strip().split(" ")[0],
        ]
        for c in candidates:
            if c and c.startswith("http") and not c.startswith("data:"):
                return c
        return None

    async def _param(self, article, name: str) -> str | None:
        el = await article.query_selector(f'dd[data-parameter="{name}"]')
        if not el:
            return None
        return (await el.inner_text()).strip()


async def process_queue():
    r = redis_lib.from_url(REDIS_URL)
    scraper = OtomotoScraper()

    while True:
        try:
            msg = r.blpop("scraper:queue", timeout=30)
        except Exception:
            await asyncio.sleep(5)
            continue
        if msg is None:
            continue

        try:
            task = json.loads(msg[1])
            request_id = task["request_id"]
            make = task.get("make")
            car_model = task.get("model")
            if not is_known(make):
                log.info("Pominięto zlecenie %s: nieznana marka", request_id)
                continue
            listings = await scraper.search(make, car_model)
            result = {
                "request_id": request_id,
                "prediction_id": task.get("prediction_id"),
                "listings": listings[:10],
            }
            r.lpush("scraper:results", json.dumps(result))
        except Exception:
            log.exception("Błąd przetwarzania zlecenia scrapera")
            await asyncio.sleep(2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(process_queue())
