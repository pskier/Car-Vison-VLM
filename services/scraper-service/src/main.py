import asyncio
import json
import os
import random
import re

import redis as redis_lib
from playwright.async_api import async_playwright

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/604.1",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
]

MAKE_SLUGS = {
    "audi": "audi",
    "bmw": "bmw",
    "mercedes-benz": "mercedes-benz",
    "volkswagen": "volkswagen",
    "toyota": "toyota",
    "ford": "ford",
    "opel": "opel",
    "renault": "renault",
    "skoda": "skoda",
    "hyundai": "hyundai",
    "kia": "kia",
    "peugeot": "peugeot",
}

MODEL_SLUGS = {
    "audi": {
        "a3": "a3",
        "a4": "a4",
        "a5": "a5",
        "a6": "a6",
        "a8": "a8",
        "q5": "q5",
        "q7": "q7",
        "tt": "tt",
    },
    "bmw": {
        "1 series": "seria-1",
        "3 series": "seria-3",
        "5 series": "seria-5",
        "7 series": "seria-7",
        "x3": "x3",
        "x5": "x5",
        "x6": "x6",
    },
    "mercedes-benz": {
        "a-class": "a-klasa",
        "c-class": "c-klasa",
        "e-class": "e-klasa",
        "s-class": "s-klasa",
        "glc": "glc-klasa",
        "gle": "gle-klasa",
    },
    "volkswagen": {
        "golf": "golf",
        "passat": "passat",
        "polo": "polo",
        "tiguan": "tiguan",
        "touran": "touran",
    },
    "toyota": {
        "corolla": "corolla",
        "camry": "camry",
        "rav4": "rav4",
        "yaris": "yaris",
        "avensis": "avensis",
    },
    "ford": {
        "focus": "focus",
        "fiesta": "fiesta",
        "kuga": "kuga",
        "mondeo": "mondeo",
        "mustang": "mustang",
    },
    "opel": {
        "astra": "astra",
        "corsa": "corsa",
        "insignia": "insignia",
        "mokka": "mokka",
        "zafira": "zafira",
    },
    "renault": {
        "clio": "clio",
        "megane": "megane",
        "captur": "captur",
        "scenic": "scenic",
        "talisman": "talisman",
    },
    "skoda": {
        "octavia": "octavia",
        "superb": "superb",
        "fabia": "fabia",
        "kodiaq": "kodiaq",
        "karoq": "karoq",
    },
    "hyundai": {
        "i30": "i30",
        "tucson": "tucson",
        "santa fe": "santa-fe",
        "elantra": "elantra",
        "kona": "kona",
    },
    "kia": {
        "ceed": "ceed",
        "sportage": "sportage",
        "sorento": "sorento",
        "picanto": "picanto",
        "stonic": "stonic",
    },
    "peugeot": {"208": "208", "308": "308", "3008": "3008", "5008": "5008", "508": "508"},
}


def _to_int(text: str | None) -> int | None:
    if not text:
        return None
    digits = re.findall(r"\d", text)
    return int("".join(digits)) if digits else None


class OtomotoScraper:
    def __init__(self):
        self.base_url = "https://www.otomoto.pl/osobowe"

    def _slugs(self, make: str, model: str) -> tuple[str, str]:
        make_key = make.lower().strip().replace(" ", "-")
        make_slug = MAKE_SLUGS.get(make_key, make_key)
        model_key = model.lower().strip()
        model_slug = MODEL_SLUGS.get(make_slug, {}).get(model_key, model_key.replace(" ", "-"))
        return make_slug, model_slug

    async def search(self, make: str, model: str, max_pages: int = 1) -> list[dict]:
        make_slug, model_slug = self._slugs(make, model)
        listings = []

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
                    print(f"Page {page_num} error: {e}")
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
                "price_pln": int("".join(re.findall(r"\d", price_text)) or "0"),
                "year": _to_int(await self._param(article, "year")),
                "mileage_km": _to_int(await self._param(article, "mileage")),
                "fuel_type": await self._param(article, "fuel_type"),
                "url": url if url.startswith("http") else f"https://www.otomoto.pl{url}",
            }
        except Exception:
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
