"""Unit tests for app.py input validation, streaming resilience, and security controls."""

import sys
import types
from unittest.mock import MagicMock

import numpy as np


def _import_app_safely():
    """Import app.py with lightweight stubs if optional google-genai SDK is absent."""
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


def test_chatting_ignores_empty_message():
    app = _import_app_safely()
    gen = app.chatting("   ", [], None)
    history, state = next(gen)
    assert history == []
    assert state is None


def test_chatting_blocks_oversized_message():
    app = _import_app_safely()
    huge_msg = "A" * (app.MAX_MESSAGE_LENGTH + 50)
    results = list(app.chatting(huge_msg, [], None))
    final_history, _ = results[-1]
    assert "character limit" in final_history[-1]["content"]


def test_chatting_handles_none_stream_chunks():
    app = _import_app_safely()
    fake_chat = MagicMock()
    chunk_none = MagicMock(text=None)
    chunk_hello = MagicMock(text="Hello ")
    chunk_world = MagicMock(text="investor!")
    fake_chat.send_message_stream.return_value = [chunk_none, chunk_hello, chunk_world]

    results = list(app.chatting("What is an ETF?", [], fake_chat))
    final_history, returned_state = results[-1]
    assert returned_state is fake_chat
    assert final_history[-2] == {"role": "user", "content": "What is an ETF?"}
    assert final_history[-1] == {"role": "assistant", "content": "Hello investor!"}


def test_chatting_reports_missing_gemini_key_cleanly(monkeypatch):
    app = _import_app_safely()
    monkeypatch.setattr(app, "GEMINI_API_KEY", None)
    monkeypatch.setattr(app, "_genai_client", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    results = list(app.chatting("Explain compound interest", [], None))
    final_history, _ = results[-1]
    assert "GEMINI_API_KEY is missing" in final_history[-1]["content"]


def test_transcribe_rejects_excessive_audio_duration():
    app = _import_app_safely()
    sample_rate = 16000
    too_long = np.zeros(sample_rate * (app.MAX_AUDIO_SECONDS + 5), dtype=np.float32)
    audio_out, msg = app.transcribe_with_whisper((sample_rate, too_long))
    assert audio_out is None
    assert "limit" in msg.lower()
