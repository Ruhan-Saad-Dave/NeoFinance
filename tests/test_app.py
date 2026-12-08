"""Unit tests for app.py BYOK isolation, local history, input validation, and streaming resilience."""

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
    gen = app.chatting("   ", [], None, {})
    history, local_history, state = next(gen)
    assert history == []
    assert local_history == []
    assert state is None


def test_chatting_blocks_oversized_message():
    app = _import_app_safely()
    huge_msg = "A" * (app.MAX_MESSAGE_LENGTH + 50)
    results = list(app.chatting(huge_msg, [], None, {}))
    final_history, local_history, _ = results[-1]
    assert "character limit" in final_history[-1]["content"]
    assert local_history == final_history


def test_chatting_handles_none_stream_chunks():
    app = _import_app_safely()
    fake_chat = MagicMock()
    chunk_none = MagicMock(text=None)
    chunk_hello = MagicMock(text="Hello ")
    chunk_world = MagicMock(text="investor!")
    fake_chat.send_message_stream.return_value = [chunk_none, chunk_hello, chunk_world]

    results = list(app.chatting("What is an ETF?", [], fake_chat, {}))
    final_history, local_history, returned_state = results[-1]
    assert returned_state is fake_chat
    assert final_history[-2] == {"role": "user", "content": "What is an ETF?"}
    assert final_history[-1] == {"role": "assistant", "content": "Hello investor!"}
    assert local_history == final_history


def test_chatting_reports_missing_gemini_key_cleanly(monkeypatch):
    app = _import_app_safely()
    monkeypatch.setenv("ALLOW_SERVER_KEYS", "false")
    monkeypatch.setattr(app, "GEMINI_API_KEY", "HOST_KEY_SHOULD_NOT_BE_USED")

    results = list(app.chatting("Explain compound interest", [], None, {}))
    final_history, _, _ = results[-1]
    assert "API Key Settings" in final_history[-1]["content"]
    assert "HOST_KEY_SHOULD_NOT_BE_USED" not in final_history[-1]["content"]


def test_byok_clients_are_isolated_per_user_session(monkeypatch):
    app = _import_app_safely()
    monkeypatch.setenv("ALLOW_SERVER_KEYS", "false")
    created_keys = []

    def fake_client(api_key):
        created_keys.append(api_key)
        c = MagicMock()
        c.chats.create.return_value = MagicMock(api_key=api_key)
        return c

    monkeypatch.setattr(app.client, "Client", fake_client)

    chat_a = app.create_chat({"gemini_api_key": "USER_A_GEMINI_KEY"})
    chat_b = app.create_chat({"gemini_api_key": "USER_B_GEMINI_KEY"})

    assert created_keys == ["USER_A_GEMINI_KEY", "USER_B_GEMINI_KEY"]
    assert chat_a is not chat_b


def test_save_and_clear_user_settings():
    app = _import_app_safely()
    saved, chat_state, g_in, a_in, cn_in, ck_in, cs_in, status = app.save_user_settings(
        "AIzaUserSecret1234",
        "AlphaSecret5678",
        "mycloud",
        "ckey",
        "csec",
        "gemini-2.5-pro",
        {},
    )
    assert saved["gemini_api_key"] == "AIzaUserSecret1234"
    assert saved["alpha_api_key"] == "AlphaSecret5678"
    assert saved["gemini_model"] == "gemini-2.5-pro"
    assert chat_state is None  # Forces fresh client bound to new keys
    assert (g_in, a_in, cn_in, ck_in, cs_in) == ("", "", "", "", "")  # Inputs cleared
    assert "AIzaUserSecret1234" not in status  # Never echoes raw key
    assert "••••1234" in status

    cleared, chat_state2, *_ = app.clear_user_settings()
    assert cleared == {}
    assert chat_state2 is None


def test_local_history_restore_and_clear():
    app = _import_app_safely()
    raw = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "system", "content": "ignored"},
        "malformed",
    ]
    restored = app.restore_local_history(raw)
    assert restored == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]

    ui_hist, browser_hist, chat_state = app.clear_chat_history()
    assert ui_hist == []
    assert browser_hist == []
    assert chat_state is None


def test_transcribe_rejects_excessive_audio_duration():
    app = _import_app_safely()
    sample_rate = 16000
    too_long = np.zeros(sample_rate * (app.MAX_AUDIO_SECONDS + 5), dtype=np.float32)
    audio_out, msg = app.transcribe_with_whisper((sample_rate, too_long))
    assert audio_out is None
    assert "limit" in msg.lower()
