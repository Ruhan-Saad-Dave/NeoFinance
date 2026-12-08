# Security Policy

## Security Architecture & Controls

NeoFinance handles third-party API keys, live financial API responses, user voice/text input, and PyTorch model checkpoints. The following security controls are implemented across the codebase:

1. **Secrets, BYOK & Multi-User Isolation**
   - Server API keys (`GEMINI_API_KEY`, `ALPHA_API_KEY`, and Cloudinary credentials) are loaded exclusively from environment variables / `.env` (excluded via `.gitignore`).
   - Users can supply their own API keys via the **⚙️ API Key Settings (Bring Your Own Key)** panel. User keys are held strictly in per-session memory (`gr.State`), scoped per execution context with `contextvars.ContextVar` (never written to `os.environ`, disk, or shared globals), and cleared on tab close or via **Clear Keys**.
   - Setting `ALLOW_SERVER_KEYS=false` for public deployments disables server-key fallback completely so visitors cannot consume the host's quota.
   - Chat history is stored locally in each user's own browser (`gr.BrowserState` / `localStorage`) with a one-click **Clear History** control.
   - External Alpha Vantage requests pass credentials via `requests` `params` dictionaries rather than string-interpolated URLs, with a strict 15-second request timeout.
   - Error messages returned to the UI or written to logs pass through `_redact_secrets()` so neither server keys nor user BYOK keys leak on network or API failures.

2. **Input Validation & Path-Traversal Prevention**
   - Market ticker symbols, currency codes, news topics, and forecast horizons are validated against strict regex allowlists and numeric bounds before reaching external APIs or the local filesystem.
   - File paths for cached datasets (`data/`) and PyTorch checkpoints (`models/`) are resolved and checked via `os.path.commonpath()` to prevent directory traversal (`../`).
   - Chat prompts and Whisper microphone recordings enforce upper length/duration limits (`MAX_MESSAGE_LENGTH = 4000`, `MAX_AUDIO_SECONDS = 60`).

3. **Safe Model Deserialization**
   - All PyTorch checkpoints are loaded using `torch.load(..., map_location=DEVICE, weights_only=True)` to mitigate unsafe pickle deserialization risks.

4. **Private-by-Default Web Interface**
   - Gradio launches on localhost only by default (`GRADIO_SHARE=false`), avoiding unintended public tunnel exposure of local API credentials.

## Reporting a Vulnerability

If you discover a security vulnerability in this repository, please open a private security advisory on GitHub or contact the maintainers directly rather than posting credentials or exploit details in a public issue.
