import asyncio
import json
import os
import random

import redis as redis_lib
from playwright.async_api import async_playwright

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/604.1",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
]


class OtomotoScraper:
    def __init__(self):
        self.base_url = "https://www.otomoto.pl/osobowe"

    async def search(self, make: str, model: str, max_pages: int = 1) -> list[dict]:
        listings = []

        make_slug = make.lower().strip().replace(" ", "-")
        model_slug = model.lower().strip().replace(" ", "-")

        if make_slug == "mercedes-benz":
            make_slug = "mercedes"
        if "series" in model_slug:
            model_slug = "seria-" + model_slug.replace("-series", "")

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-infobars",
                    "--window-position=0,0",
                    "--ignore-certificate-errors",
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
                url = f"{self.base_url}/{make_slug}/{model_slug}?page={page_num}"
                try:
                    await page.goto(url, wait_until="networkidle", timeout=30000)
                    await asyncio.sleep(random.uniform(2, 4))
                    await page.evaluate(
                        "window.scrollTo({top: document.body.scrollHeight, behavior: 'smooth'})"
                    )
                    await asyncio.sleep(1)

                    items = await page.query_selector_all("article")
                    for item in items:
                        listing = await self._extract(item)
                        if listing:
                            listings.append(listing)
                except Exception as e:
                    print(f"Page {page_num} error: {e}")
                    continue

            await browser.close()
        return listings

    async def _extract(self, article) -> dict | None:
        try:
            title_el = await article.query_selector("h2 a")
            price_el = await article.query_selector("[data-testid='price']")
            url_el = await article.query_selector("a")

            if not title_el or not price_el:
                return None

            title = await title_el.inner_text()
            price_text = await price_el.inner_text()
            url = await url_el.get_attribute("href") if url_el else ""

            price = int("".join(c for c in price_text if c.isdigit()) or "0")

            return {
                "title": title.strip(),
                "price_pln": price,
                "url": url if url.startswith("http") else f"https://www.otomoto.pl{url}",
            }
        except Exception:
            return None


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
            await asyncio.sleep(5)
            continue

        task = json.loads(msg[1])
        make = task.get("make", "unknown")
        car_model = task.get("model", "unknown")
        prediction_id = task.get("prediction_id")

        listings = await scraper.search(make, car_model)
        result = {
            "prediction_id": prediction_id,
            "listings": listings[:10],
        }
        r.lpush("scraper:results", json.dumps(result))


if __name__ == "__main__":
    asyncio.run(process_queue())
