# Deployment Guide — FlightRank

## Prerequisites

- Python 3.11+
- Node 18+ (for the frontend)
- A trained model at `models/best_ranker.pkl` (run `notebooks/03_RankingModels.ipynb`)
- (Optional) Ollama for the LLM advisor: https://ollama.ai then `ollama pull llama3`

## 1. Local — API only

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

Health check:
```bash
curl http://localhost:8000/health
```

## 2. Local — Frontend

```bash
cd frontend
npm install
npm start
# App: http://localhost:3000  (proxies API calls to :8000)
```

## 3. Docker (API)

```bash
docker build -t flightrank-api .
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/config:/app/config \
  flightrank-api
```

## 4. Docker Compose (API + Frontend)

```bash
docker-compose up --build
# API:      http://localhost:8000
# Frontend: http://localhost:3000
```

## 5. CI/CD

`.github/workflows/ci-cd.yml` runs on push/PR:
1. Install deps, run `pytest`, lint with flake8.
2. On `main`, build the Docker image.

## 6. Cloud (Railway / Render)

- **Railway**: connect repo, set start command
  `uvicorn api.main:app --host 0.0.0.0 --port $PORT`.
- **Render**: Web Service, build `pip install -r requirements.txt`,
  start `uvicorn api.main:app --host 0.0.0.0 --port $PORT`.
- Upload `models/best_ranker.pkl` as a build artifact or mount via persistent volume.

## Environment Variables

| Var | Default | Purpose |
|---|---|---|
| `PYTHONPATH` | `/app` | Module resolution in containers |
| `REACT_APP_API_URL` | `http://localhost:8000` | Frontend → API base URL |

## Troubleshooting

- **`No model found` warning** → run `notebooks/03_RankingModels.ipynb` to create
  `models/best_ranker.pkl`. The API still runs with a price-based fallback ranker.
- **`/analytics` 404** → run `notebooks/08_Analytics.ipynb` to produce
  `data/processed/flights_eda.parquet`.
- **LLM advisor returns template text** → Ollama is not running; start it and
  `ollama pull llama3`.
