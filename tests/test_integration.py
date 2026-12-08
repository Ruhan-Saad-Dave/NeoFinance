"""End-to-end integration tests spanning Gradio UI, BYOK session context, tools, and Transformer inference."""

import os
import sys
import types
from unittest.mock import MagicMock, patch

import gradio as gr
import numpy as np

from neofinance import tools


def _import_app():
    """Import app.py with minimal SDK stubs when google-genai is not installed."""
    if "google.genai" not in sys.modules:
        google_pkg = sys.modules.setdefault("google", types.ModuleType("google"))
        genai_mod = types.ModuleType("google.genai")

        class _DummyAPIError(Exception):
            pass

        class _DummyConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        types_mod = types.ModuleType("google.genai.types")
        types_mod.GenerateContentConfig = _DummyConfig

        errors_mod = types.ModuleType("google.genai.errors")
        errors_mod.APIError = _DummyAPIError

        client_mod = types.ModuleType("google.genai.client")
        client_mod.Client = MagicMock()

        genai_mod.types = types_mod
        genai_mod.errors = errors_mod
        genai_mod.client = client_mod
        google_pkg.genai = genai_mod

        sys.modules["google.genai"] = genai_mod
        sys.modules["google.genai.types"] = types_mod
        sys.modules["google.genai.errors"] = errors_mod
        sys.modules["google.genai.client"] = client_mod

    import app

    return app


class TestGradioAppIntegration:
    def test_gradio_blocks_builds_cleanly(self):
        """Verify the full Gradio Blocks UI (BYOK accordion, Chatbot, BrowserState, events) builds cleanly."""
        app = _import_app()
        demo = app.build_demo()
        assert isinstance(demo, gr.Blocks)
        assert demo.title == "NeoFinance"
        # Ensure components and event listeners were registered
        assert len(demo.blocks) > 10
        assert len(demo.fns) >= 6


class TestChatToToolContextIntegration:
    def test_streamed_chat_executes_tool_with_user_byok_credentials(self, monkeypatch):
        """
        Simulate a full chat turn where Gemini invokes fetch_stock_info mid-stream.
        Verifies the tool receives the calling user's BYOK Alpha Vantage key (not host keys),
        updates both UI and browser-local history, and resets ContextVar cleanly afterward.
        """
        app = _import_app()
        monkeypatch.setenv("ALLOW_SERVER_KEYS", "false")
        monkeypatch.setattr(tools, "ALPHA_API_KEY", "HOST_ALPHA_KEY")

        captured_params = {}

        def fake_requests_get(url, params=None, timeout=None):
            captured_params.update(params or {})
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "MarketCapitalization": "2500000000000",
                "RevenueTTM": "350000000000",
            }
            return resp

        class FakeStreamChat:
            def send_message_stream(self, prompt):
                # Emulate Gemini tool execution during streaming
                yield MagicMock(text=None)  # Tool-call chunk
                tool_result = tools.fetch_stock_info("AAPL")
                yield MagicMock(text=f"Summary:\n{tool_result}")

        user_keys = {
            "gemini_api_key": "USER_GEMINI_KEY_ABC",
            "alpha_api_key": "USER_ALPHA_KEY_XYZ",
        }

        with patch("neofinance.tools.requests.get", side_effect=fake_requests_get):
            with patch.object(app, "create_chat", return_value=FakeStreamChat()):
                outputs = list(app.chatting("Analyze AAPL financials", [], None, user_keys))

        final_ui_history, final_local_history, _ = outputs[-1]
        assert captured_params["apikey"] == "USER_ALPHA_KEY_XYZ"
        assert captured_params["symbol"] == "AAPL"
        assert "Financial Analysis of AAPL" in final_ui_history[-1]["content"]
        assert final_local_history == final_ui_history
        # ContextVar must be reset after the stream completes
        assert tools.get_active_alpha_api_key() is None

    def test_settings_lifecycle_rebinds_and_revokes_access(self, monkeypatch):
        """End-to-end save_user_settings -> chat -> clear_user_settings -> blocked under BYOK-only mode."""
        app = _import_app()
        monkeypatch.setenv("ALLOW_SERVER_KEYS", "false")

        saved_keys, chat_state, *_ = app.save_user_settings(
            "AIzaIntegrationKey1234",
            "AlphaIntegration5678",
            "",
            "",
            "",
            "gemini-2.5-flash",
            {},
        )
        assert chat_state is None

        created_with = []

        def fake_client(api_key):
            created_with.append(api_key)
            c = MagicMock()
            fake_session = MagicMock()
            fake_session.send_message_stream.return_value = [MagicMock(text="Answer from BYOK client")]
            c.chats.create.return_value = fake_session
            return c

        monkeypatch.setattr(app.client, "Client", fake_client)

        outputs = list(app.chatting("What is dollar-cost averaging?", [], chat_state, saved_keys))
        hist, local_hist, active_chat = outputs[-1]
        assert created_with == ["AIzaIntegrationKey1234"]
        assert hist[-1]["content"] == "Answer from BYOK client"
        assert active_chat is not None

        # Clear keys -> resets chat_state -> next turn must refuse without server fallback
        cleared_keys, cleared_chat, *_ = app.clear_user_settings()
        assert cleared_chat is None
        blocked = list(app.chatting("Another question", hist, cleared_chat, cleared_keys))
        assert "API Key Settings" in blocked[-1][0][-1]["content"]


class TestVoicePipelineIntegration:
    def test_audio_to_whisper_to_chat_end_to_end(self, monkeypatch):
        """Verify microphone numpy waveform -> Whisper transcription -> Gemini stream -> local history."""
        app = _import_app()
        fake_asr = MagicMock(return_value={"text": "Calculate a $10,000 loan at 5% for 3 years"})
        monkeypatch.setattr(app, "get_asr_pipeline", lambda: fake_asr)

        fake_chat = MagicMock()
        fake_chat.send_message_stream.return_value = [MagicMock(text="Monthly payment is $299.71.")]

        sample_rate = 16000
        waveform = np.zeros(sample_rate * 2, dtype=np.int16)  # 2 seconds of silence

        outputs = list(app.process_audio((sample_rate, waveform), [], fake_chat, {}))
        final_hist, final_local, _ = outputs[-1]

        assert "Calculate a $10,000 loan" in final_hist[-2]["content"]
        assert "Monthly payment is $299.71." in final_hist[-1]["content"]
        assert final_local == final_hist


class TestTransformerPredictionPipelineIntegration:
    def test_predict_stock_price_end_to_end_pipeline(self, monkeypatch):
        """
        Exercise tools.predict_stock_price -> StockManager -> StockDataHandler -> StockTransformer
        against real bundled data/GOOGL.csv (and real models/GOOGL_model.pt when LFS binary is present).
        """
        monkeypatch.setenv("ALLOW_SERVER_KEYS", "false")  # Skips Cloudinary upload cleanly
        model_file = "models/GOOGL_model.pt"
        is_real_checkpoint = os.path.exists(model_file) and os.path.getsize(model_file) > 1000

        if is_real_checkpoint:
            result = tools.predict_stock_price("GOOGL", 5)
        else:
            # In CI checkouts with lfs: false, mock only checkpoint deserialization to keep full pipeline tested
            from neofinance.models.daily_transformer import ModelTrainer

            monkeypatch.setattr(ModelTrainer, "load_model", lambda self, path, seq_len=60: self.create_model(seq_len))
            result = tools.predict_stock_price("GOOGL", 5)

        assert "Prediction:" in result
        assert "GOOGL" in result
        assert "in 5 days" in result
        assert "Current Price:" in result
