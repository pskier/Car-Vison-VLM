import re

PROMPT_BRAND_ONLY = (
    "Look at this car image and identify ONLY the car brand (manufacturer). "
    "Respond with just the brand name, nothing else.\n"
    "Brand:"
)

PROMPT_MODEL_CONSTRAINED_TEMPLATE = (
    "This car is a {brand}. Based on its body shape, size, and design details, "
    "identify the SPECIFIC model name from this list: {model_list}. "
    "Respond with just the model name, nothing else.\n"
    "Model:"
)

BRAND_MODELS = {
    "Audi": "A3, A4, A5, A6, A8, Q5, Q7, TT",
    "BMW": "1 Series, 3 Series, 5 Series, 7 Series, X3, X5, X6",
    "Mercedes-Benz": "A-Class, C-Class, E-Class, S-Class, GLC, GLE",
    "Volkswagen": "Golf, Passat, Polo, Tiguan, Touran",
    "Toyota": "Corolla, Camry, RAV4, Yaris, Avensis",
    "Ford": "Focus, Fiesta, Kuga, Mondeo, Mustang",
    "Opel": "Astra, Corsa, Insignia, Mokka, Zafira",
    "Renault": "Clio, Megane, Captur, Scenic, Talisman",
    "Skoda": "Octavia, Superb, Fabia, Kodiaq, Karoq",
    "Hyundai": "i30, Tucson, Santa Fe, Elantra, Kona",
    "Kia": "Ceed, Sportage, Sorento, Picanto, Stonic",
    "Peugeot": "208, 308, 3008, 5008, 508",
}

BRAND_ALIASES_MAP = {
    "mercedes": "Mercedes-Benz",
    "mercedes benz": "Mercedes-Benz",
    "volkswagen": "Volkswagen",
    "vw": "Volkswagen",
}


def parse_brand(text: str) -> str:  # noqa: PLR0911
    match = re.search(r"(?:Brand|Make)[\s:]*\*?\*?\s*([^\n\r]+)", text, re.IGNORECASE)
    if not match:
        for b in BRAND_MODELS:
            if b.lower() in text.lower():
                return b
        first_line = text.strip().split("\n")[0].strip()
        for b in BRAND_MODELS:
            if b.lower() in first_line.lower():
                return b
        return "unknown"
    raw = match.group(1).strip()
    raw = re.sub(r"[^a-zA-Z0-9\s-]", "", raw).strip()
    if raw.lower() in ("unknown", "none", "car", "brand", "vehicle"):
        return "unknown"
    if len(raw) <= 1:
        return "unknown"
    mapped = BRAND_ALIASES_MAP.get(raw.lower())
    if mapped:
        return mapped
    return raw.title() if raw.istitle() else raw


def parse_model(text: str) -> str:
    for pattern in [
        r"Model[\s:]*\*?\*?\s*([^\n\r]+)",
        r"model[\s:]*\*?\*?\s*([^\n\r]+)",
    ]:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            raw = match.group(1).strip()
            raw = re.sub(r"[^a-zA-Z0-9\s-]", "", raw).strip()
            if raw.lower() in ("unknown", "model", "name", "car", "vehicle", "n/a"):
                continue
            if len(raw) <= 1:
                continue
            return raw
    first_line = text.strip().split("\n")[0].strip()
    if first_line.lower() not in ("unknown", "model", "name"):
        return first_line
    return "unknown"


def clean_response(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"#+", "", text)
    text = re.sub(r"[^\S\r\n]+", " ", text)
    return text.strip()
