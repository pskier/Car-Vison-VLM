from src.postprocessing.parse_utils import clean_response, parse_brand, parse_model


def test_parse_brand_from_label():
    assert parse_brand("Brand: Audi\nModel: A3") == "Audi"
    assert parse_brand("Make: BMW\nModel: 3 Series") == "BMW"


def test_parse_brand_alias():
    assert parse_brand("Brand: mercedes") == "Mercedes-Benz"
    assert parse_brand("Brand: vw") == "Volkswagen"


def test_parse_brand_unknown():
    assert parse_brand("just a car photo") == "unknown"
    assert parse_brand("Brand: unknown") == "unknown"


def test_parse_model_from_label():
    assert parse_model("Brand: Audi\nModel: A3") == "A3"
    assert parse_model("Model: 3 Series") == "3 Series"


def test_parse_model_fallback():
    assert parse_model("Golf") == "Golf"


def test_clean_response():
    assert clean_response("  **Audi**  ") == "Audi"
    assert clean_response("### BMW ###") == "BMW"


def test_parse_brand_diacritics_folded():
    from src.postprocessing.alias_map import normalize_make

    assert parse_brand("Brand: Škoda\nModel: Octavia") == "Skoda"
    assert normalize_make(parse_brand("Brand: Škoda\nModel: Octavia")) == "skoda"
