<div align="center">

# NeoFinance

### AI-Powered Financial Assistant with Agentic Architecture

*Originally built in 24 hours at a hackathon · Packaged for effortless local setup (CUDA / Apple MPS / CPU) with BYOK isolation, tests, CI, and Docker*

[![CI](https://img.shields.io/github/actions/workflow/status/Ruhan-Saad-Dave/NeoFinance/ci.yml?branch=main&style=for-the-badge&label=CI)](https://github.com/Ruhan-Saad-Dave/NeoFinance/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Custom%20Transformer-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini%202.5%20Flash-Function%20Calling-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Web%20UI-FF7C00?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge)

</div>

---

## Overview

NeoFinance is a conversational AI financial assistant that demonstrates an end-to-end **agentic AI system** built from scratch. Users interact through a natural language chat interface — the LLM autonomously decides which tools to invoke, executes them, and synthesises the results into a coherent response. No explicit routing logic. No hardcoded workflows.

The system integrates a **custom-built PyTorch Transformer** for multi-step stock price forecasting, real-time financial data from multiple APIs, voice input via Whisper, and multilingual support — all orchestrated through a single agentic loop.

---

## Preview

### Gradio Chat & Voice Interface
![NeoFinance Gradio Chat and Voice Interface](docs/assets/gradio_chat_demo.png)

### Custom Transformer Multi-Day Forecast (`GOOGL`)
![GOOGL 14-Day Custom Transformer Forecast](docs/assets/googl_forecast_demo.png)

---

## Agentic Architecture

The core of NeoFinance is a **function-calling agentic loop** powered by Google Gemini (defaulting to `gemini-2.5-flash`, configurable via `GEMINI_MODEL`). Fifteen Python tools — covering stock data, ML predictions, forex, crypto, loans, news sentiment, and more — are exposed to the LLM as callable functions. Gemini reads their names, descriptions, and type signatures, then decides autonomously which tool to call, with what arguments, and whether to chain multiple calls together.

```mermaid
flowchart TD
    A["User Input (Text or Voice via Whisper)"] --> B["Gradio Web UI (Per-Session BYOK + BrowserState History)"]
    B --> C["Google Gemini (Reads 15 Tool Schemas)"]
    C -->|"Selects tool(s) & arguments"| D["neofinance/tools.py (ContextVar-Isolated Credentials)"]
    D --> E["Market Data APIs (Yahoo Finance & Alpha Vantage)"]
    D --> F["Custom PyTorch Transformer (neofinance/models/)"]
    D --> G["Financial Calculators (Loans & Mortgages)"]
    F --> H["Matplotlib Chart → Cloudinary"]
    E & H & G --> C
    C -->|"Synthesised response + tables + chart"| B
```

Each user session maintains its own isolated Gemini client (`gr.State`), per-request credentials (`contextvars.ContextVar`), and browser-local chat history (`gr.BrowserState`), ensuring zero cross-user data or key leakage under concurrent traffic.

---

## Custom Transformer Model

A Transformer neural network was designed and implemented from scratch in PyTorch for multi-step stock price forecasting — no pre-built forecasting library used.

### Feature Engineering

Rather than using raw prices, the model is trained on **7 derived financial features** computed from historical closing prices:

| Feature | Description |
|---------|-------------|
| Daily Returns | Percentage change — makes the input stationary across stocks |
| MA-10 / MA-30 | Short and medium-term moving averages — trend direction |
| MACD | EMA(12) − EMA(26) — momentum signal |
| RSI (14-period) | Relative Strength Index — overbought / oversold signal |
| Volatility-10 / Volatility-30 | Rolling annualised volatility — market risk signal |

All features are normalised to [0, 1] using a `MinMaxScaler` fitted on the training split to avoid look-ahead leakage.

![NeoFinance Transformer Feature Pipeline for AAPL](docs/assets/feature_engineering_aapl.png)

### Architecture

| Component | Detail |
|-----------|--------|
| Input | Sliding window of 60 time steps × 7 features |
| Embedding | Linear projection 7 → 128 (d_model) |
| Positional Encoding | Learned parameters (not sinusoidal) |
| Encoder | 4 layers, 8-head attention, 256-dim feedforward, 0.2 dropout |
| Output Head | Linear 128 → 1 (predicts next-step return) |
| Inference | Autoregressive — output is fed back as input for multi-step forecasting |

The model predicts **returns** (percentage changes), not raw prices. Predictions are converted back to prices by compounding from the last known close. This makes the architecture stock-agnostic — the same model structure works across any ticker regardless of price magnitude.

### Long-Term Uncertainty Modelling

For predictions beyond 5 days, the model's output is blended with a historically-calibrated random walk component. The model's weight decays linearly with the forecast horizon, while the random component scales with `√t` — consistent with the efficient market hypothesis. A mean-reversion pull is applied after ~22 days to prevent runaway long-horizon drift. All predictions are bounded within a `±2σ` confidence envelope.

### Evaluation Results & Pre-trained Models

Evaluated on a chronological 80/20 train/test split using normalised RMSE accuracy (`1 − RMSE / mean(actual_returns)`):

| Ticker | Exchange | Test Accuracy |
|--------|----------|---------------|
| AAPL | NASDAQ | 96.3% |
| NKE | NYSE | 89.7% |
| NVDA | NASDAQ | 89.2% |
| HDFCBANK.NS | NSE India | 89.0% |

Pre-trained checkpoints included in `models/`: `AAPL`, `MSFT`, `GOOGL`, `DASH`, `HDFCBANK.NS`, `HDFCBANK.BO`, `RELIANCE.NS`, `TCS.NS`, and `TATAMOTORS.BO`. For any untrained ticker, the system automatically fetches data, trains a model, and saves it for future use.

---

## Capabilities

| Category | What it can do |
|----------|---------------|
| **Stock Data** | Historical daily prices, intraday 1-min OHLCV, company financial overview |
| **Prediction** | Multi-day price forecast (daily model), intraday forecast (intraday model), with confidence interval charts |
| **Market** | Top 10 daily gainers, losers, most actively traded |
| **Forex & Crypto** | Live and historical exchange rates for fiat and cryptocurrency pairs |
| **Commodities** | Historical prices for Gold, Silver, Platinum, Copper |
| **News** | Top 10 news articles with sentiment labels (Bullish / Bearish / Neutral) per stock |
| **Finance** | Loan and mortgage calculators with full amortisation schedule |
| **Voice** | Speech-to-text via Whisper — voice queries processed identically to text |
| **Multilingual** | Detects user language, translates internally to call the right tool, responds in the user's language |
| **BYOK & Privacy** | Per-session Bring Your Own Key settings isolated via `contextvars` + browser-local chat history with one-click clear |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM & Agentic Orchestration | Google Gemini (`gemini-2.5-flash`, configurable via `GEMINI_MODEL`) via `google-genai` SDK |
| ML Framework | PyTorch — custom Transformer architecture |
| Feature Engineering | pandas, NumPy, scikit-learn (MinMaxScaler) |
| Speech Recognition | Hugging Face Transformers — OpenAI Whisper (whisper-small) |
| Web UI & Streaming | Gradio (per-session state, streaming responses) |
| Stock Data | yfinance (Yahoo Finance) |
| Financial Data & News | Alpha Vantage API |
| Chart Hosting | Cloudinary |
| Visualisation | Matplotlib |

---

## Quick Start (Run Locally on Your Device)

NeoFinance automatically uses your local **NVIDIA GPU (CUDA)**, **Apple Silicon GPU (MPS)**, or **CPU** — giving you fast Transformer inference, Whisper voice transcription, and private local chat history without cloud compute costs.

### Option 1: One-Command Launcher (Fastest)

Clone the repository and run the launcher for your OS — it creates a virtual environment, installs dependencies once, and opens NeoFinance in your browser:

```bash
git clone https://github.com/Ruhan-Saad-Dave/NeoFinance.git
cd NeoFinance

# Windows (or double-click run.bat)
.\run.bat

# macOS / Linux
chmod +x run.sh && ./run.sh
```

### Option 2: Install as a CLI Package

```bash
git clone https://github.com/Ruhan-Saad-Dave/NeoFinance.git
cd NeoFinance
python -m venv .venv

# Windows: .venv\Scripts\activate  |  macOS / Linux: source .venv/bin/activate
pip install -e .

# Optional: verify Python, GPU/CPU accelerator, and bundled checkpoints
neofinance --check

# Launch local web UI (opens http://127.0.0.1:7860 automatically)
neofinance
```

Useful CLI flags: `neofinance --port 8080`, `neofinance --byok-only`, `neofinance --no-browser`, `neofinance --share`.

### Option 3: Docker Compose

```bash
docker compose up
```

Then open `http://127.0.0.1:7860` and enter your keys in **⚙️ API Key Settings**.

### API Keys (In-App Settings or `.env`)

You don't need to edit any config files to get started — just open **⚙️ API Key Settings (Bring Your Own Key)** in the web UI and paste your keys for the current session.

Alternatively, for local convenience, copy `.env.example` to `.env` in the project root:

```
GEMINI_API_KEY="..."
ALPHA_API_KEY="..."
CLOUDINARY_CLOUD_NAME="..."
CLOUDINARY_API_KEY="..."
CLOUDINARY_API_SECRET="..."
```

| Key | Where to get it |
|-----|----------------|
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/app/apikey) |
| `ALPHA_API_KEY` | [Alpha Vantage](https://www.alphavantage.co/support/#api-key) — free tier available |
| Cloudinary keys *(optional)* | [Cloudinary Console](https://console.cloudinary.com/pm) → Settings → API Keys |

> **Note:** The Alpha Vantage free tier allows 25 requests per day. A local NVIDIA CUDA or Apple Silicon (MPS) GPU accelerates training new models; CPU training for untrained tickers can take up to 2 hours. For multi-user or public hosting, set `ALLOW_SERVER_KEYS=false` (or run `neofinance --byok-only`) so visitors must enter their own keys.

---

## Testing & Security

Run the full unit and end-to-end integration test suite (covering calculators, mocked external APIs, concurrent BYOK session isolation, path-traversal/injection guards, Gradio UI assembly, voice-to-chat pipeline, feature engineering, no-leakage scaling, and real Transformer inference):

```bash
pip install pytest
pytest -v
```

Security highlights (full details in [SECURITY.md](SECURITY.md)):
- **Secret protection:** API keys are loaded from `.env` (gitignored), passed via parameterized `requests` `params` (never URL string interpolation), and redacted from error messages/logs.
- **Input & filesystem validation:** Strict regex allowlists and bounds on tickers, currency codes, topics, prompt length, and audio duration; `os.path.commonpath` prevents directory traversal.
- **Safe model loading & private UI:** PyTorch checkpoints load with `weights_only=True` and Gradio runs localhost-only unless `GRADIO_SHARE=true` is explicitly set.

---

## Project Structure

```
NeoFinance/
├── app.py                                 # Gradio web UI, Whisper STT, BYOK settings & chat loop
├── run.bat / run.sh                       # One-command local launchers (Windows / macOS & Linux)
├── neofinance/                            # Installable Python package (`neofinance` CLI)
│   ├── cli.py                             # CLI entrypoint (`neofinance --check`, `--port`, etc.)
│   ├── tools.py                           # 15 Gemini-callable tools & ContextVar credential guards
│   └── models/
│       ├── daily_transformer.py           # Custom PyTorch daily Transformer (CUDA / MPS / CPU)
│       └── intraday_transformer.py        # Custom PyTorch 1-minute intraday Transformer
├── tests/                                 # Unit, security, concurrency & integration tests
│   ├── test_app.py
│   ├── test_cli.py
│   ├── test_integration.py
│   ├── test_tools.py
│   └── test_transformer.py
├── docs/                                  # Technical deep-dives & visual assets
│   ├── assets/
│   ├── tools.md
│   └── transformer_architecture.md
├── models/                                # Pre-trained PyTorch checkpoints (.pt, Git LFS)
├── data/                                  # Cached historical market datasets (.csv)
├── .github/workflows/ci.yml               # GitHub Actions CI (syntax check + pytest)
├── Dockerfile & docker-compose.yml        # Non-root container & one-command local Docker setup
├── config.json                            # Model hyperparameters & tracked checkpoints
├── pyproject.toml                         # PEP 621 package metadata, CLI script & pytest config
├── requirements.txt                       # Runtime dependencies
├── .env.example                           # Environment & BYOK configuration template
├── SECURITY.md                            # Security controls & vulnerability reporting
└── LICENSE                                # MIT License
```

---

## Documentation

Focused technical references live in [`docs/`](docs/):

- [Tool Reference](docs/tools.md) — all 15 Gemini-callable tools, signatures, data sources, and outputs
- [Transformer Architecture](docs/transformer_architecture.md) — feature engineering, encoder layers, training, inference, and uncertainty modelling
- [Security Policy](SECURITY.md) — BYOK isolation, input validation, path-traversal guards, and safe model loading

---

## Contributors

Built by **Team Code Crusaders** at a 24-hour hackathon.

| Contributor | Role |
|-------------|------|
| **Hano Varghese** | Transformer architecture, model training (daily & intraday), prediction charts, stock info retrieval |
| **Ruhan Dave** | Gemini API integration & function calling, speech-to-text, multilingual support, forex, crypto, and commodity data |

---

## Disclaimer

NeoFinance is built for educational and informational purposes only. Stock price forecasts and financial summaries generated by this application do not constitute financial or investment advice.

---

## License

This project is licensed under the [MIT License](LICENSE).
