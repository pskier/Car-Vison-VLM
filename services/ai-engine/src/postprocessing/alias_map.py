from difflib import get_close_matches

from src.classes import makes, models_by_make

MODEL_ALIASES: dict[str, str] = {
    # Audi
    "a4 avant": "a4",
    "a4 sedan": "a4",
    "a4 allroad": "a4",
    "a6 avant": "a6",
    "a6 allroad": "a6",
    "a3 sportback": "a3",
    "a5 sportback": "a5",
    "a5 coupe": "a5",
    "a8 l": "a8",
    "q5 sportback": "q5",
    "q7 sportback": "q7",
    "tt coupe": "tt",
    "tt roadster": "tt",
    # BMW
    "seria 1": "1 series",
    "seria 3": "3 series",
    "seria 5": "5 series",
    "seria 7": "7 series",
    "118": "1 series",
    "118d": "1 series",
    "118i": "1 series",
    "116i": "1 series",
    "120": "1 series",
    "120d": "1 series",
    "120i": "1 series",
    "320": "3 series",
    "320d": "3 series",
    "320i": "3 series",
    "318": "3 series",
    "318d": "3 series",
    "318i": "3 series",
    "330": "3 series",
    "330d": "3 series",
    "330i": "3 series",
    "520": "5 series",
    "520d": "5 series",
    "520i": "5 series",
    "530": "5 series",
    "530d": "5 series",
    "530i": "5 series",
    "740": "7 series",
    "730": "7 series",
    "730d": "7 series",
    "740d": "7 series",
    "750": "7 series",
    "x3 m": "x3",
    "x5 m": "x5",
    "x6 m": "x6",
    # Mercedes
    "c 200": "c-class",
    "c 220": "c-class",
    "c 250": "c-class",
    "c 300": "c-class",
    "c180": "c-class",
    "c200": "c-class",
    "c220": "c-class",
    "c250": "c-class",
    "c300": "c-class",
    "e 200": "e-class",
    "e 220": "e-class",
    "e 250": "e-class",
    "e 300": "e-class",
    "e 350": "e-class",
    "e200": "e-class",
    "e220": "e-class",
    "e250": "e-class",
    "e300": "e-class",
    "s 350": "s-class",
    "s 400": "s-class",
    "s 500": "s-class",
    "s350": "s-class",
    "s400": "s-class",
    "s500": "s-class",
    "s600": "s-class",
    "a 180": "a-class",
    "a 200": "a-class",
    "a 250": "a-class",
    "a180": "a-class",
    "a200": "a-class",
    "a250": "a-class",
    "glc 200": "glc",
    "glc 220": "glc",
    "glc 250": "glc",
    "glc 300": "glc",
    "glc 350": "glc",
    "glc300": "glc",
    "gle 200": "gle",
    "gle 350": "gle",
    "gle 400": "gle",
    "gle 450": "gle",
    "gle350": "gle",
    "gle400": "gle",
    "gle450": "gle",
    "e-class coupe": "e-class",
    # Volkswagen
    "golf mk7": "golf",
    "golf mk8": "golf",
    "golf vii": "golf",
    "golf viii": "golf",
    "golf variant": "golf",
    "golf gti": "golf",
    "golf r": "golf",
    "passat b8": "passat",
    "passat variant": "passat",
    "passat cc": "passat",
    "polo 6r": "polo",
    "polo 6c": "polo",
    "tiguan allspace": "tiguan",
    "touran 5t": "touran",
    # Toyota
    "corolla hatchback": "corolla",
    "corolla sedan": "corolla",
    "corolla touring sports": "corolla",
    "camry hybrid": "camry",
    "camry sedan": "camry",
    "rav4 hybrid": "rav4",
    "rav4 plugin": "rav4",
    "rav4 prime": "rav4",
    "yaris cross": "yaris",
    "yaris hybrid": "yaris",
    "avensis sedan": "avensis",
    "avensis wagon": "avensis",
    # Ford
    "focus st": "focus",
    "focus rs": "focus",
    "focus active": "focus",
    "fiesta st": "fiesta",
    "fiesta active": "fiesta",
    "kuga phev": "kuga",
    "kuga hybrid": "kuga",
    "mondeo hybrid": "mondeo",
    "mondeo wagon": "mondeo",
    "mustang gt": "mustang",
    "mustang ecoboost": "mustang",
    # Opel
    "astra hatchback": "astra",
    "astra sports tourer": "astra",
    "corsa-e": "corsa",
    "corsa electric": "corsa",
    "insignia grand sport": "insignia",
    "insignia sports tourer": "insignia",
    "mokka x": "mokka",
    "mokka-e": "mokka",
    "zafira tourer": "zafira",
    # Renault
    "clio iv": "clio",
    "clio v": "clio",
    "clio hybrid": "clio",
    "megane iv": "megane",
    "megane rs": "megane",
    "megane gt": "megane",
    "megane estate": "megane",
    "captur ii": "captur",
    "captur phev": "captur",
    "scenic grand": "scenic",
    "grand scenic": "scenic",
    "talisman grandtour": "talisman",
    "talisman estate": "talisman",
    # Skoda
    "octavia iv": "octavia",
    "octavia mk4": "octavia",
    "octavia combi": "octavia",
    "octavia rs": "octavia",
    "superb combi": "superb",
    "superb iv": "superb",
    "fabia mk4": "fabia",
    "fabia combi": "fabia",
    "kodiaq rs": "kodiaq",
    "karoq sportline": "karoq",
    # Hyundai
    "i30 n": "i30",
    "i30 fastback": "i30",
    "i30 cw": "i30",
    "tucson hybrid": "tucson",
    "tucson phev": "tucson",
    "santa fe hybrid": "santa fe",
    "santa fe phev": "santa fe",
    "elantra hybrid": "elantra",
    "elantra sedan": "elantra",
    "kona electric": "kona",
    "kona hybrid": "kona",
    "kona n": "kona",
    "ix35": "tucson",
    # Kia
    "ceed sw": "ceed",
    "ceed sportswagon": "ceed",
    "ceed gt": "ceed",
    "ceed gt-line": "ceed",
    "sportage hybrid": "sportage",
    "sportage phev": "sportage",
    "sorento hybrid": "sorento",
    "sorento phev": "sorento",
    "picanto x-line": "picanto",
    "picanto gt": "picanto",
    "stonic gt-line": "stonic",
    # Peugeot
    "e-208": "208",
    "e208": "208",
    "208 gti": "208",
    "e-308": "308",
    "e308": "308",
    "308 sw": "308",
    "308 gti": "308",
    "e-3008": "3008",
    "e3008": "3008",
    "3008 hybrid": "3008",
    "e-5008": "5008",
    "e5008": "5008",
    "5008 hybrid": "5008",
    "508 sw": "508",
    "508 pse": "508",
    "508 gt": "508",
    # Generic/Synonyms
    "mercedes": "mercedes-benz",
    "mercedes benz": "mercedes-benz",
    "vw": "volkswagen",
    "volkswagen group": "volkswagen",
    "skoda auto": "skoda",
    "škoda": "skoda",
    "škoda auto": "skoda",
}

VALID_MAKES: frozenset[str] = frozenset(m.lower() for m in makes())

VALID_MODELS_BY_MAKE: dict[str, frozenset[str]] = {
    make.lower(): frozenset(x.lower() for x in models) for make, models in models_by_make().items()
}

# Dopasowanie rozmyte jest domyślnie wyłączone: zamienia odpowiedzi spoza zbioru klas na najbliższą
# klasę i zawyża trafność modeli generatywnych. Włącz świadomie (np. FUZZY_MATCH=1) i raportuj osobno.
FUZZY_MODEL_CUTOFF = 0.85
FUZZY_MAKE_CUTOFF = 0.85


def normalize_make(raw: str, fuzzy: bool = False) -> str:
    cleaned = raw.strip().lower()
    cleaned = MODEL_ALIASES.get(cleaned, cleaned)
    if cleaned in VALID_MAKES:
        return cleaned
    if fuzzy:
        match = get_close_matches(cleaned, list(VALID_MAKES), n=1, cutoff=FUZZY_MAKE_CUTOFF)
        if match:
            return match[0]
    return "unknown"


def normalize_model(raw: str, make: str = "", fuzzy: bool = False) -> str:
    cleaned = raw.strip().lower()
    cleaned = MODEL_ALIASES.get(cleaned, cleaned)
    if make and make in VALID_MODELS_BY_MAKE:
        valid_models = VALID_MODELS_BY_MAKE[make]
        if cleaned in valid_models:
            return cleaned
        if fuzzy:
            match = get_close_matches(cleaned, list(valid_models), n=1, cutoff=FUZZY_MODEL_CUTOFF)
            if match:
                return match[0]
    return cleaned
