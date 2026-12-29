from src.postprocessing.alias_map import normalize_make, normalize_model


def test_normalize_make_lowercase():
    assert normalize_make("Audi") == "audi"
    assert normalize_make("Mercedes-Benz") == "mercedes-benz"


def test_normalize_make_aliases():
    assert normalize_make("vw") == "volkswagen"
    assert normalize_make("mercedes") == "mercedes-benz"


def test_normalize_make_unknown():
    assert normalize_make("foobar") == "unknown"


def test_normalize_model_known():
    assert normalize_model("C-Class", "mercedes-benz") == "c-class"
    assert normalize_model("seria 3", "bmw") == "3 series"


def test_normalize_model_passthrough():
    assert normalize_model("A3", "audi") == "a3"


def test_normalize_make_skoda_diacritic():
    assert normalize_make("Škoda") == "skoda"
