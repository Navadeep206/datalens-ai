# 📊 DataLens AI (`datalens-ai`)

**An AI-powered Data Analyst web application built with Python, DuckDB, Pandas, Plotly, Google Gemini, and Streamlit.**

DataLens AI enables business users and analysts to upload one or more CSV datasets, inspect data quality automatically, ask natural-language questions with multi-turn context, execute verified read-only SQL and Pandas analytics, detect statistical & time-series anomalies with plain-English explanations, visualize trends interactively, and export results and session reports.

---

## Key Capabilities

- **Multi-CSV Ingestion & Validation (`app/ingestion.py`):** Accepts single or multiple CSV files, enforces `MAX_UPLOAD_MB` limits, detects character encodings (`utf-8-sig`, `utf-8`, `cp1252`, `latin1`) and delimiters (`,`, `;`, `\t`, `|`), sanitizes SQL-safe `snake_case` table/column identifiers, and registers tables in DuckDB.
- **Data Quality & Multi-File Catalog (`app/catalog.py`):** Profiles missing counts/percentages, distinct counts, exact duplicate rows, numeric min/max/mean, date ranges, cross-table join keys, and temporal join hints (`YYYY-MM-DD` to `YYYY-MM`).
- **Two-Step Grounded AI Analyst (`app/llm_analyst.py`):**
  1. **Plan:** Generates read-only DuckDB SQL, optional equivalent Pandas code, chart specifications, and anomaly scan triggers from the dataset catalog and chat history.
  2. **Execute & Synthesize:** Runs queries against DuckDB (with up to 2 automatic SQL self-correction retries on errors) and passes real result rows back to the LLM to synthesize grounded answers, 2–4 business insights, and step-by-step reasoning without hallucinating numbers.
- **Restricted Query Execution (`app/query_engine.py`):** Accepts single-statement `SELECT`/`WITH` SQL, rejects write/admin keywords, requires a DuckDB connection with external file access disabled, caps returned rows (`DEFAULT_QUERY_ROW_LIMIT=1000`), and caches results using connection-scoped SQL keys and full DataFrame content fingerprints. The Pandas AST restrictions are defense-in-depth, not an isolation boundary.
- **Automated Anomaly Detection (`app/anomalies.py`):** Flags numeric outliers via IQR fences (`1.5×`) or z-score (`|z| > 3.0`) and period-level spikes/drops (`D`/`W`/`M`, `|z| >= 2.0`, median/MAD fallback) with human-readable explanations.
- **Interactive Visualizations (`app/charts.py`):** Builds responsive Plotly charts (`bar`, `line`, `pie`, `scatter`, plus `area`, `box`, and `histogram`) validated against actual query output columns.
- **Conversational Session Flow & Exports (`app/session_manager.py`, `app/main.py`):** Retains multi-turn context (`format_history_for_llm`) for follow-up questions, supports `"Clear Chat"` and `"Run Anomaly Scan"`, and provides `"Download Result CSV"` and `"Download Session Summary (.md)"` exports.

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI (app/main.py)"] --> Session["Session Manager (app/session_manager.py)"]
    UI --> Upload["CSV Uploader / Sample Loader"]
    Upload --> Ingest["CSV Ingestion & Validation (app/ingestion.py)"]
    Ingest --> DuckDB[("In-Memory DuckDB + DataFrames")]
    Ingest --> Catalog["Data Quality & Multi-File Catalog (app/catalog.py)"]
    Catalog --> Session

    Session -->|"Question + Catalog + History"| LLM["LLM Analyst (app/llm_analyst.py)"]
    LLM -->|"Step 1: JSON Plan (SQL, Chart, Anomaly Flag)"| Query["Safe SQL / Pandas Engine (app/query_engine.py)"]
    Query -->|"Validated SELECT / WITH (external access disabled)"| DuckDB
    DuckDB -->|"Result DataFrame"| Query
    Query -->|"Error Feedback (up to 2 retries)"| LLM

    LLM -->|"If needs_anomaly_scan"| Anom["Anomaly Detector (app/anomalies.py)"]
    DuckDB --> Anom
    Anom -->|"Outliers & Period Spikes/Drops"| LLM

    Query -->|"Verified Rows"| LLM
    LLM -->|"Step 2: Grounded Answer, Insights & Reasoning"| UI
    Query -->|"Result DataFrame"| Charts["Plotly Chart Builder (app/charts.py)"]
    Charts --> UI
    UI --> Export["CSV Result & Markdown Report Export"]
```

---

## Project Structure

```text
datalens-ai/
├── app/
│   ├── __init__.py
│   ├── config.py           # Environment configuration via python-dotenv
│   ├── ingestion.py        # Multi-CSV validation, encoding/delimiter detection, DuckDB loading
│   ├── catalog.py          # Data quality profiling & multi-file join catalog
│   ├── query_engine.py     # Safe read-only DuckDB SQL, restricted Pandas exec & LRU cache
│   ├── anomalies.py        # IQR / z-score numeric & time-series anomaly detection
│   ├── charts.py           # Plotly visualization builders
│   ├── llm_analyst.py      # Two-step grounded Gemini analyst + SQL self-correction
│   ├── session_manager.py  # Session state, dataset lifecycle & follow-up history formatting
│   ├── reporting.py        # Markdown report export & manual anomaly scan orchestration
│   ├── ui_theme.py         # Custom Streamlit CSS styling
│   ├── utils.py            # Shared scalar conversion, identifier quoting & CSV safety
│   └── main.py             # Streamlit UI entrypoint
├── data/
│   ├── generate_sample_data.py
│   ├── sales_data.csv
│   └── regional_targets.csv
├── docs/
│   └── screenshots/        # Application walkthrough screenshots for README
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Setup & Run Instructions

### 1. Local Python Setup

1. **Create and activate a virtual environment:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**

   ```bash
   cp .env.example .env
   ```

   Open `.env` and add your `GEMINI_API_KEY` (optional: customize `LLM_MODEL`, `MAX_UPLOAD_MB`, or `DEFAULT_QUERY_ROW_LIMIT`).

4. **Launch the Streamlit app:**

   ```bash
   streamlit run app/main.py
   ```

   The app will open at `http://localhost:8501`. You can upload your own CSVs or click **Load Sample Data** in the sidebar.

### 2. Docker Setup

1. Ensure `.env` exists in the project root (`cp .env.example .env` and set `GEMINI_API_KEY`).

2. **Using Docker Compose (recommended):**

   ```bash
   docker-compose up --build
   ```

3. **Or using Docker directly:**

   ```bash
   docker build -t datalens-ai .
   docker run --rm -p 127.0.0.1:8501:8501 --env-file .env datalens-ai
   ```

   Access the running container at `http://localhost:8501`.

---

## Sample Datasets & Example Questions

The `data/` directory ships with a reproducible dataset generator (`data/generate_sample_data.py`) and two pre-generated CSV files:

| File | Rows | Date / Month Range | Description |
| :--- | ---: | :--- | :--- |
| `data/sales_data.csv` | 210 | `2025-12-02` to `2026-11-30` | Order-level sales (`order_id`, `order_date`, `region`, `category`, `product`, `customer_id`, `units_sold`, `unit_price`, `discount_pct`, `revenue`) with VIP accounts, underperforming SKUs, and 5 intentional anomalies (`ORD-1156`, `ORD-1049`, `ORD-1088`, `ORD-1114`, `ORD-1179`). |
| `data/regional_targets.csv` | 60 | `2025-12` to `2026-11` | Monthly regional revenue targets (`region`, `month`, `target_revenue`) across 5 regions × 12 months for actual-vs-target variance analysis. |

### Example Prompts to Try

- **Regional Revenue:** *"Which region generated the highest revenue?"*
- **Time-Series Trends:** *"Show monthly sales trends"*
- **Product Performance:** *"Which products are underperforming?"*
- **Customer Ranking:** *"What are the top five customers?"*
- **Multi-File Join Analysis:** *"Compare actual revenue vs target revenue by region and month"*
- **Anomaly Detection:** *"Detect anomalies in the dataset"*
- **Follow-Up Context:** *"Now break down the top region by product"* or *"Show the SQL query for that"*

---

## Application Walkthrough & Screenshots

### Demo Video

- **Watch the 10–30s Live Walkthrough:** [DataLens AI Demo Video (Google Drive)](https://drive.google.com/file/d/1iB9G1RG_JoOXl9mW30K5ew6iG5w03pRQ/view?usp=sharing)

---

### 1. Onboarding & Data Source Setup

![Onboarding & Data Source Setup](docs/screenshots/01-onboarding-workspace.jpg)

*Landing workspace showing Gemini connection status (`gemini-2.5-flash`), multi-CSV drag-and-drop uploader, one-click **Load Sample Data**, and overview cards.*

---

### 2. Natural-Language Q&A, Insights & Interactive Charts

![Natural-Language Q&A and Interactive Plotly Chart](docs/screenshots/02-nl-query-and-chart.jpg)

*Asking "Which region generated the highest revenue?" returns a grounded answer (`$877,335.63` in North), bulleted key insights, an interactive Plotly bar chart, and sidebar table health cards with auto-detected join key (`region`).*

---

### 3. Multi-Line DuckDB SQL Generation & Table Scope Control

![Generated Multi-Line DuckDB SQL and Target Table Scope](docs/screenshots/03-generated-sql-query.png)

*Formatted multi-line DuckDB `SELECT` query generated for regional revenue aggregation alongside the sidebar **Target Table (AI & Anomaly Scope)** selector.*

---

### 4. Equivalent Pandas Analytics Code

![Equivalent Pandas Code View](docs/screenshots/04-generated-pandas-code.png)

*Side-by-side **Pandas** tab displaying the verified equivalent `groupby` and `sort_values` transformation against `dfs['sales_data']`.*

---

### 5. Step-by-Step Reasoning & Assumptions

![Step-by-Step Reasoning and Assumptions](docs/screenshots/05-reasoning-and-assumptions.jpg)

*Dedicated **Reasoning** tab explaining the grouping logic, aggregation column, sorting order, and absence of row truncation or anomalies.*

---

### 6. Inline Anomaly Detection Dashboard

![Inline Anomaly Detection Dashboard](docs/screenshots/06-anomaly-scan-dashboard.jpg)

*One-click **Run Anomaly Scan** targeting `sales_data`, displaying 15 flagged findings across KPI summary cards (`15` total, `14` numeric outliers, `1` time-series spike, `7` high severity) and an interactive deviation-score chart.*

---

### 7. Numeric Outlier Explanations (IQR Method)

![Numeric Outlier Explanations](docs/screenshots/07-anomaly-outlier-explanations.jpg)

*Plain-English outlier explanations comparing each flagged record in `revenue`, `units_sold`, and `discount_pct` against its upper IQR fence and median baseline.*

---

### 8. Time-Series Spike Detection & Scan Reasoning

![Time-Series Spike Detection and Scan Reasoning](docs/screenshots/08-timeseries-anomaly-reasoning.jpg)

*Monthly time-series spike detection (`2026-09` revenue of `439,415.01` vs. baseline `191,209.16`, `+129.8%`, `z-score +2.24`) followed by the full scan methodology under **Reasoning**.*

---

## Assumptions & Implementation Notes

- **SQL Guardrails:** `app/query_engine.py` masks string literals and comments, restricts queries to single statements starting with `SELECT` or `WITH`, and rejects write/DDL/admin keywords. App-managed DuckDB connections disable external file access, and SQL execution refuses unrestricted connections. These checks reduce risk but are not a substitute for authentication, resource isolation, and an allowlist if the service is exposed to untrusted users.
- **Restricted Pandas Evaluation:** `execute_pandas_query` validates AST nodes before execution, blocking imports, private/dunder attribute access, and selected dangerous builtins. It exposes `pd`, `np`, copied `dfs`, and collection helpers, but it is not an operating-system sandbox and does not impose a hard execution time or memory limit.
- **Row Caps for UI Responsiveness:** Queries are automatically wrapped with `LIMIT max_rows + 1` (default `1000`, configurable via `DEFAULT_QUERY_ROW_LIMIT`) to detect truncation without freezing the browser.
- **Anomaly Thresholds & Edge Cases:**
  - Numeric outliers default to `1.5 × IQR` fences (or `|z| > 3.0` for z-score), skip ID-like columns (`id`, `*_id`) unless explicitly specified, and safely skip columns with `< 4` valid rows or zero variance.
  - Time-series detection aggregates by `"D"`, `"W"`, or `"M"` periods (`|z| >= 2.0`, with median/MAD fallback when standard deviation is zero).
- **LLM Grounding & Self-Correction:** The LLM never computes numbers in isolation; all answers and insights in Step 2 are synthesized from actual executed DuckDB rows or anomaly scan outputs, with up to 2 automatic SQL correction retries on DuckDB syntax/schema errors.
- **Cache Invalidation:** In-memory LRU caches (`MAX_CACHE_ENTRIES = 128`) namespace SQL results per live DuckDB connection and use full DataFrame content hashes for Pandas results. Dataset versions prevent older conversation turns from silently rerunning against newly loaded data.
- **LLM Data Sharing:** When Gemini is configured, dataset catalog context (including sample rows), recent chat history, and up to 40 query-result rows are sent to Google Gemini for planning and synthesis. Do not upload confidential data unless your organization permits this processing.
- **Deployment Scope:** Docker Compose binds to `127.0.0.1` by default and mounts sample data read-only. The app has no built-in user authentication; do not publish it to a public or shared network without adding an authenticated access layer and further resource controls.
