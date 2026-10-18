# Car Vision VLM

**System inteligentnego rozpoznawania pojazdów i analizy rynku wtórnego z wykorzystaniem lokalnych modeli wizyjnych**

Praca inżynierska porównująca dwa podejścia do identyfikacji marki i modelu samochodu na zdjęciu:
pipeline tradycyjny (YOLO + CNN) oraz pipeline multimodalny (VLM). System umożliwia również
automatyczne scrapowanie ofert z Otomoto dla rozpoznanych pojazdów.

---

## Architektura

```
┌──────────────────────────────────────────────────────┐
│                    Frontend (Streamlit)               │
│  localhost:8502                                       │
└────────────┬─────────────────────────────┬───────────┘
             │ HTTP                         │ HTTP
┌────────────▼─────────────────────────────▼───────────┐
│              Backend API (FastAPI + Celery)            │
│  localhost:8000                                        │
│                                                       │
│  ┌──────────┐  ┌──────────────┐  ┌────────────────┐  │
│  │ FastAPI  │  │ Celery Worker│  │ PostgreSQL      │  │
│  │ endpoint │──▶(task queue)  │  │ (wyniki,metryki)│  │
│  └──────────┘  └──────┬───────┘  └────────────────┘  │
│                       │ HTTP                          │
└───────────────────────┼───────────────────────────────┘
                        │
┌───────────────────────▼───────────────────────────────┐
│              AI Engine (GPU)                           │
│  localhost:9000                                        │
│                                                       │
│  ┌─────────────────┐  ┌──────────────────────────┐    │
│  │ YOLOv10x        │  │ Moondream2 (VLM)         │    │
│  │ + EfficientNetV2│  │ prompt: identify brand    │    │
│  │ (detect→classify)│  │ & model from image       │    │
│  └─────────────────┘  └──────────────────────────┘    │
└───────────────────────────────────────────────────────┘
```

### Serwisy

| Serwis | Technologia | Port | Opis |
|--------|------------|------|------|
| `backend-api` | FastAPI + Celery | 8000 | REST API, kolejka zadań, zapis wyników |
| `celery-worker` | Celery | — | Przetwarzanie zadań asynchronicznie |
| `ai-engine` | FastAPI + PyTorch | 9000 | Inferencja modeli (wymaga GPU) |
| `frontend` | Streamlit | 8502 | Interfejs użytkownika |
| `scraper-service` | Playwright | — | Scrapowanie Otomoto |
| `postgres` | PostgreSQL 16 | 5432 | Baza danych |
| `redis` | Redis 7 | 6379 | Kolejka Celery + cache |

---

## Pipeline'y

### Pipeline tradycyjny (YOLO + CNN)
1. **Detekcja**: YOLOv10x — wykrywa obiekty klasy `car` na zdjęciu
2. **Klasyfikacja**: EfficientNetV2-L (`tf_efficientnetv2_l`) — 66 klas (marka + model)
3. **Mapowanie**: wynik liczba → para (marka, model) z predefiniowanej mapy

### Pipeline multimodalny (VLM — Moondream2)
1. Model Moondream2 (1.7B parametrów) przez HuggingFace Transformers
2. Prompt: "Analyze this car image..." (identyfikacja marki i modelu)
3. Odpowiedź parsowana regexem: `Brand: <brand>`, `Model: <model>`

### Pipeline VLM (Qwen2.5-VL 7B)
1. Model `Qwen/Qwen2.5-VL-7B-Instruct` (4-bit kwantyzacja)
2. Ten sam prompt co Moondream2
3. Odpowiedź parsowana regexem; pewność wyliczana z prawdopodobieństw generowanych tokenów

---

## Wymagania

- Docker Desktop z WSL2
- NVIDIA GPU z CUDA 12.4+ (zalecane: RTX 3070+ / 16GB VRAM dla Moondream2)
- NVIDIA Container Toolkit (`nvidia-ctk`)

---

## Uruchomienie

```bash
# Uruchomienie pełnego stacka z GPU
make docker-up

# Lub ręcznie:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
```

Po uruchomieniu:
- Frontend: http://localhost:8502
- Backend API: http://localhost:8000/docs
- AI Engine: http://localhost:9000/health

### Bez GPU (tylko CPU — będzie wolno)

```bash
docker compose up --build -d
```

---

## Zarządzanie

```bash
make help         # lista wszystkich komend
make lint         # ruff check (przez Docker)
make format       # ruff format (przez Docker)
make typecheck    # mypy (przez Docker)
make test         # pytest z coverage (przez Docker)
make docker-down  # zatrzymanie kontenerów
make docker-logs  # podgląd logów
make clean        # usunięcie cache
```

---

## Struktura projektu

```
.
├── docker-compose.yml          # główna konfiguracja Docker
├── docker-compose.gpu.yml      # override GPU (runtime: nvidia)
├── Makefile                    # automatyzacja zadań
├── pyproject.toml              # ruff, mypy, pytest
├── .pre-commit-config.yaml     # hooki pre-commit
│
├── services/
│   ├── ai-engine/
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   └── src/
│   │       ├── main.py                    # FastAPI endpoint /predict
│   │       ├── pipeline_orchestrator.py   # orchestrator + pomiar VRAM
│   │       └── pipelines/
│   │           ├── traditional.py         # YOLOv10x + EfficientNetV2-L
│   │           └── multimodal.py          # Moondream2
│   │
│   ├── backend-api/
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   └── src/
│   │       ├── main.py                    # FastAPI /predict, /results
│   │       ├── celery_app.py              # konfiguracja Celery
│   │       ├── tasks.py                   # zadania Celery
│   │       ├── config.py                  # Pydantic Settings
│   │       ├── database.py                # SQLAlchemy async
│   │       └── models.py                  # ORM: Prediction, Listing, ResearchMetric
│   │
│   ├── frontend/
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   └── app.py                         # Streamlit UI
│   │
│   └── scraper-service/
│       ├── Dockerfile
│       ├── requirements.txt
│       └── src/
│           └── main.py                    # Playwright + Otomoto
│
└── tests/                                 # testy (TODO)
```

---

## Badania porównawcze

System umożliwia zbieranie metryk dla obu pipeline'ów:

| Metryka | Opis |
|---------|------|
| Accuracy | poprawność rozpoznania marki oraz marki+modelu |
| F1-score | macro oraz weighted (dla marki i dla marki+modelu) |
| MCC | współczynnik korelacji Matthewsa (marka oraz marka+model) |
| Macierz pomyłek | dla marki oraz marki+modelu (PNG + CSV) |
| Inference time | czas inferencji w ms |
| VRAM peak | szczytowe użycie pamięci GPU w MB |
| Confidence | pewność predykcji (0-1) |

### Pewność predykcji (confidence)

- **Pipeline tradycyjny**: `confidence` = prawdopodobieństwo softmax (0–1), porównywalne między klasami.
- **Qwen2.5-VL**: `confidence` = średnie prawdopodobieństwo generowanych tokenów (0–1).
- **Moondream2**: API `answer_question` nie zwraca prawdopodobieństw, dlatego `confidence` jest binarna (0/1). W analizie porównawczej pewność Moondream2 traktowana jest jako orientacyjna, a nie kalibrowana.

Wyniki zapisywane są do PostgreSQL w tabeli `research_metrics` do późniejszej analizy.

---

## Zbiórka danych testowych

Wymagane minimum 100 zdjęć samochodów z adnotacjami (marka, model). Proponowane źródła:
- **BDD100K** — 100k zdjęć z adnotacjami (głównie USA)
- **ACDC** — warunki trudne (deszcz, noc, mgła)
- **Stanford Cars** — 196 klas, 16k zdjęć
- Google Images / Otomoto — zdjęcia z polskiego rynku

---

## Uwagi

- Moondream2 wymaga ~3GB VRAM w float16
- YOLOv10x wymaga ~2GB VRAM
- EfficientNetV2-L z ImageNet weights daje losowe predykcje bez fine-tuningu na datasetach samochodowych
- Pierwsze uruchomienie pobiera wagi modeli (~2GB) — może trwać kilka minut
