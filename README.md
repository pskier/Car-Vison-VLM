# Car Vision VLM

**Porównanie klasycznego pipeline'u CNN z modelami wizyjno-językowymi (VLM) w rozpoznawaniu marki i modelu samochodu ze zdjęcia** oraz wyszukiwanie pasujących ofert na Otomoto.

## Architektura

```
Streamlit (8502) ──► backend-api (FastAPI, 8000) ──► Celery worker ──► ai-engine (GPU, 9000)
                          │                              │
                       PostgreSQL                      Redis ──► scraper-service (Playwright)
```

| Serwis | Rola |
|---|---|
| `frontend` | UI: wybór pipeline'ów, wyniki obok siebie, oferty |
| `backend-api` | `/pipelines`, `/predict`, `/requests/{id}`, `/listings/{id}`; walidacja uploadu |
| `celery-worker` | po jednym zadaniu na pipeline (concurrency=1: jedno GPU, pomiar czasu bez rywalizacji) |
| `ai-engine` | rejestr pipeline'ów + inferencja, pomiar VRAM i czasu |
| `scraper-service` | oferty Otomoto dla zwycięskiej predykcji |

Porty są wystawione tylko na `127.0.0.1`; Postgres i Redis nie są dostępne z hosta.

## Pipeline'y (rejestr `services/ai-engine/src/registry.py`)

Lista jest dynamiczna (`GET /pipelines`) — frontend i benchmark pobierają ją z backendu.

| Id | Model | Strategia |
|---|---|---|
| `yolov10x_effnetv2l_ft` | YOLOv10x + EfficientNetV2-L | fine-tuning (klasyfikator na cropach) |
| `moondream2_zs` | Moondream2 | zero-shot |
| `moondream2_2step` | Moondream2 | zero-shot, dwa kroki (marka → model z listy) |
| `qwen2_5_vl_7b_zs` | Qwen2.5-VL (4-bit) | zero-shot, prompt otwarty |
| `qwen2_5_vl_7b_zs_list` | Qwen2.5-VL (4-bit) | zero-shot, prompt z listą klas |
| `qwen2_5_vl_7b_fs3` | Qwen2.5-VL (4-bit) | few-shot (k=3, przykłady wyłącznie z train, różne marki) |
| `qwen2_5_vl_7b_lora` | Qwen2.5-VL + LoRA | fine-tuning (QLoRA na warstwach językowych) |

Warianty Qwen współdzielą jedną bazę w pamięci (adapter LoRA jest wyłączany dla wariantów zero-/few-shot). Pipeline z adapterem pojawia się dopiero po wytrenowaniu adaptera; bez niego jest raportowany jako niedostępny, a reszta działa. `QWEN_SIZE=3b` zmniejsza wymagania VRAM.

**Pewność (`confidence`)**: CNN — softmax; Qwen — średnie prawdopodobieństwo tokenów wartości marki/modelu (bez tokenów szablonu); Moondream2 nie udostępnia prawdopodobieństw, więc jest stałe (1.0) i nie porównuje się go z pozostałymi. Zwycięzca (kierowany do scrapera) wybierany jest regułą `rank` (nie po pewności) — patrz `services/backend-api/src/winner.py`.

## Uruchomienie

```bash
cp .env.example .env           # ustaw hasło Postgresa i QWEN_SIZE
make up-gpu                    # docker compose + NVIDIA
# frontend: http://localhost:8502   API: http://localhost:8000/docs
```

Schemat bazy tworzony jest przy starcie bez migracji — po zmianie modeli: `docker compose down -v`.

## Przygotowanie modeli (raz, na maszynie z GPU)

```bash
# 1. dane: audyt zbioru (duplikaty, jakość) -> podział
#    pełny opis: sekcja "Jakość danych" poniżej
python scripts/audit_dataset.py --clip --device cuda
# (przejrzyj dataset/audit/review.html, zapisz decisions.txt)
python scripts/make_splits.py
# 2. cropy YOLO dla treningu CNN, trening CNN
python services/ai-engine/training/make_crops.py
python services/ai-engine/training/train.py
# 3. adapter LoRA dla Qwen (QLoRA)
python services/ai-engine/training/train_vlm_lora.py --check-data   # podgląd danych/promptu
python services/ai-engine/training/train_vlm_lora.py
# 4. pula few-shot (już w repo; odbudowa: scripts/build_fewshot_pool.py)
docker compose restart ai-engine
```

Wagi trafiają do `services/ai-engine/training/weights/` (poza gitem).

## Jakość danych

Zdjęcia pochodzą z wyszukiwarki, więc etykiety nie są gwarantowane. Narzędzia:

```bash
python scripts/audit_dataset.py                       # bez GPU: duplikaty (z weryfikacją pikseli), jakość
python scripts/audit_dataset.py --clip --device cuda  # + zgodność etykiet z CLIP (ViT-L/14) i z sąsiadami kNN
# otwórz dataset/audit/review.html, odznacz/zaznacz zdjęcia, pobierz decisions.txt do dataset/audit/
python scripts/make_splits.py --dry-run               # podgląd; bez --dry-run zapisuje train/val/test.csv
```

`review.html` pokazuje: duplikaty z różnymi etykietami, zdjęcia o wysokim/średnim podejrzeniu błędnej etykiety (etykieta poza top-3 CLIP i niezgodni sąsiedzi), ujęcia inne niż zewnętrzne, niską jakość. Skrypty niczego nie usuwają z dysku; `make_splits.py` buduje nowe CSV (kopie poprzednich w `dataset/_backup_csv/`). Po zmianie zbioru powtórz `make_crops.py` i trening. Przy zbieraniu nowych zdjęć `scrape_images.py` weryfikuje etykiety konkurencyjnie (CLIP po wszystkich klasach) i deduplikuje globalnie.

## Benchmark

```bash
python tests/run_benchmark.py                    # wszystkie dostępne pipeline'y, dataset/test.csv
python tests/run_benchmark.py -p qwen2_5_vl_7b_zs qwen2_5_vl_7b_fs3 --limit 50
```

Raport w `tests/reports/<data>/`: `results.csv`, `summary.json`, wykresy. Metryki: accuracy marki i marki+modelu z 95% przedziałem ufności (bootstrap), F1/MCC, **mediana i p95 czasu** (pierwsze wywołanie/rozgrzewka nie zniekształca średniej), VRAM (model + narzut, `torch.cuda`), `failure_rate` i `parse_failure_rate`. Zdjęcia bez wyniku liczą się jako błąd (nie są pomijane). Pary pipeline'ów porównywane są dokładnym testem McNemara (`_mcnemar_full` w `summary.json`).

## Testy i jakość

```bash
make install && make ci        # ruff, ruff format --check, mypy, pytest (CPU)
```

Testy jednostkowe nie wymagają GPU (metryki, parsowanie, aliasy, wybór zwycięzcy, slugi Otomoto, few-shot, pewność).

## Struktura

```
services/ai-engine/src/   classes.json (jedno źródło klas), registry.py, settings.py,
                          pipelines/, postprocessing/, preprocessing.py, fewshot.py, fewshot_pool/
services/ai-engine/training/  train.py, make_crops.py, train_vlm_lora.py, vlm_data.py
services/backend-api/src/ main.py, tasks.py, winner.py, models.py
scripts/                  scrape_images.py, audit_dataset.py, make_splits.py,
                          clip_verify.py, dataset_tools.py, build_fewshot_pool.py
tests/                    metrics.py, run_benchmark.py, quick_check.py, test_*.py
dataset/                  lokalny zbiór (poza gitem): obrazy oraz train/val/test.csv z make_splits.py
```

## Zakres i ograniczenia

- 66 klas (12 marek) z własnego zbioru; wyniki nie uogólniają się na modele spoza listy.
- Zbiór testowy sprawdzany jest pod kątem bliskich duplikatów względem train/val (pHash i porównanie pikseli, `scripts/audit_dataset.py`).
- Jeden przebieg benchmarku = jeden zestaw pomiarów czasu na konkretnym GPU; podawaj model GPU przy raportowaniu wyników.
- Scraper zależy od struktury DOM Otomoto (selektory mogą się zestarzeć); gdy model jest nieznany, szukane są oferty po samej marce.
