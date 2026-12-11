# DataLens AI

An AI-powered Data Analyst application built with **Python**, **DuckDB**, **Pandas**, **Plotly**, and **Streamlit**.

## Project Structure

```text
datalens-ai/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── query_engine.py
│   ├── anomalies.py
│   ├── charts.py
│   ├── llm_analyst.py
│   └── main.py
├── data/
├── tests/
│   ├── __init__.py
│   ├── test_ingestion.py
│   ├── test_query_engine.py
│   └── test_anomalies.py
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Phase 1: Local Environment Setup

1. Create and activate a Python virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Configure environment variables:

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set `OPENAI_API_KEY` and any optional overrides.

4. Verify configuration imports cleanly:

   ```bash
   python -c "from app.config import settings; print(settings)"
   ```

## Docker Usage

Once `.env` is configured and the application entrypoint is implemented in later phases:

```bash
docker compose up --build
```

