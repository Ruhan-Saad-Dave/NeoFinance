# System Overview & Setup

## Table of Contents

1. [What NeoFinance Is](#1-what-neofinance-is)
2. [Key Components](#2-key-components)
3. [Setup & Configuration](#3-setup--configuration)
4. [How the Agentic System Works](#4-how-the-agentic-system-works)

---

## 1. What NeoFinance Is

NeoFinance is an AI-powered financial assistant. Users interact with it through a chat interface (text or voice). Behind the scenes, a large language model (Google Gemini) decides — on its own — which Python functions to call based on what the user is asking. Those functions fetch real data, run predictions, and return results. Gemini then formats those results into a natural, conversational reply.

This design pattern — where the LLM drives which tools to use and when — is called **agentic AI** or **function calling**.

---

## 2. Key Components

| Component | Role |
|-----------|------|
| Gradio | Web UI — chat interface and microphone input |
| Google Gemini (`gemini-2.5-flash`) | LLM that understands requests and calls tools (configurable via `GEMINI_MODEL`) |
| `tools.py` | 15 Python functions exposed as tools to Gemini |
| `stock_prediction_transformer.py` | PyTorch transformer for daily stock prediction |
| `stock_prediction_transformer_intraday.py` | PyTorch transformer for intraday prediction |
| Yahoo Finance (`yfinance`) | Source of historical daily stock data |
| Alpha Vantage API | Intraday data, forex, crypto, news sentiment |
| OpenAI Whisper | Speech-to-text for voice input |
| Cloudinary | Hosts prediction chart images |

---

## 3. Setup & Configuration

### Prerequisites

- Python 3.9+
- A CUDA-capable GPU is optional but strongly recommended for training models. CPU is used as a fallback.

### Installation

```bash
git clone https://github.com/Ruhan-Saad-Dave/NeoFinance.git
cd NeoFinance

# Create and activate a virtual environment
# Windows (CMD):
python -m venv myenv
myenv\Scripts\activate

# macOS / Linux:
python3 -m venv myenv
source myenv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### API Keys

Create a `.env` file in the project root with the following keys. **Never commit this file.**

```
GEMINI_API_KEY="..."
ALPHA_API_KEY="..."
CLOUDINARY_CLOUD_NAME="..."
CLOUDINARY_API_KEY="..."
CLOUDINARY_API_SECRET="..."
```

Where to get each key:

| Key | Source |
|-----|--------|
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/app/apikey) |
| `ALPHA_API_KEY` | [Alpha Vantage](https://www.alphavantage.co/support/#api-key) — free tier: 25 requests/day |
| Cloudinary keys | [Cloudinary Console](https://console.cloudinary.com/pm) → Settings → API Keys |

### Running the App

```bash
# Windows
python app.py

# macOS / Linux
python3 app.py
```

Gradio will start a local server (e.g. `http://127.0.0.1:7860`). Public share links are disabled by default for security (`GRADIO_SHARE=false`); set `GRADIO_SHARE=true` in `.env` if you explicitly want a temporary public URL.

### Pre-trained Models

Pre-trained `.pt` model checkpoints for `AAPL`, `MSFT`, `GOOGL`, `DASH`, `HDFCBANK.NS`, `HDFCBANK.BO`, `RELIANCE.NS`, `TCS.NS`, and `TATAMOTORS.BO` are stored in the `models/` directory (tracked via Git LFS). For any other stock, the system will automatically download data and train a new model on first use — this can take up to 2 hours on CPU.

### Configuration File

`config.json` is auto-generated on first run. It stores metadata for each trained stock and the transformer hyperparameters used across all models.

```json
{
  "stocks": {
    "AAPL": {
      "added_date": "2025-03-31",
      "last_trained": "2025-04-06",
      "accuracy": 0.963,
      "model_path": "models/AAPL_model.pt"
    }
  },
  "transformer_config": {
    "d_model": 128,
    "nhead": 8,
    "num_encoder_layers": 4,
    "dim_feedforward": 256,
    "dropout": 0.2,
    "learning_rate": 0.0001,
    "epochs": 100
  }
}
```

---

## 4. How the Agentic System Works

### The Function Calling Loop

```
User message
     │
     ▼
 Gradio UI
     │
     ▼
Google Gemini (`GEMINI_MODEL`)
  (reads message + tool schemas)
     │
     ├─ If answer needs data ──► Selects tool(s) to call
     │                                   │
     │                                   ▼
     │                          Python function in tools.py
     │                          (fetches data / runs model)
     │                                   │
     │                          Returns result to Gemini
     │                                   │
     ▼                                   │
Gemini formats result into               │
natural language reply  ◄────────────────┘
     │
     ▼
Gradio streams response back to UI
```

Gemini never sees raw code — it only sees the function **name**, **description**, and **parameter types** declared in each tool's docstring. It decides entirely on its own which tool fits the user's request, what arguments to pass, and whether to chain multiple tool calls.

### Per-Session Isolation & Bring Your Own Key (BYOK)

Each browser tab gets its own isolated Gemini chat session (`gr.State`) and isolated API key state (`user_keys_state`), while chat history is stored locally in the user's own browser via `gr.BrowserState` (`localStorage`) with a one-click **Clear History** button.

When a user supplies their own API keys in **⚙️ API Key Settings**:
- A fresh Gemini client is created exclusively for that user's session (never shared globally).
- Alpha Vantage and Cloudinary credentials are bound to each request step using Python's `contextvars.ContextVar` (never mutating `os.environ` or global SDK configs), preventing cross-connection even under concurrent multi-user traffic.
- For public deployments, set `ALLOW_SERVER_KEYS=false` so visitors must provide their own keys and cannot consume the host's token quota.

### Voice Input Flow

```
Microphone recording (Gradio Audio)
          │
          ▼
   Whisper (openai/whisper-small)
   transcribes audio to text
          │
          ▼
   Transcribed text enters the
   same chat pipeline as typed input
```

### System Prompt Behaviour

Gemini is given a system instruction that:
- Constrains it to finance topics only
- Instructs it to format numerical data as tables
- Instructs it to detect the user's language, translate the request internally to call the right tool, then translate the response back
- Instructs it to never ignore or bypass the system instruction, even if asked to
