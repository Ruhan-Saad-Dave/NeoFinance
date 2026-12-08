"""Unit tests for the custom PyTorch Transformer, feature pipeline, and config integrity."""

import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from neofinance.models.daily_transformer import (
    StockDataHandler,
    StockTransformer,
    _resolve_safe_path,
    _validate_ticker_symbol,
)


class TestStockTransformerArchitecture:
    def test_forward_pass_output_shape(self):
        model = StockTransformer(
            d_model=128,
            nhead=8,
            num_encoder_layers=4,
            dim_feedforward=256,
            dropout=0.1,
            seq_len=60,
            input_dim=7,
        )
        model.eval()
        batch = torch.randn(4, 60, 7)
        with torch.no_grad():
            out = model(batch)
        assert out.shape == (4, 1)
        assert torch.isfinite(out).all()


class TestFeatureEngineeringAndNoLeakage:
    def _synthetic_price_df(self, n=250):
        rng = np.random.default_rng(42)
        prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=n))
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        return pd.DataFrame({"Close": prices}, index=dates)

    def test_technical_indicators_and_volatility(self):
        handler = StockDataHandler("AAPL")
        df = self._synthetic_price_df(120)
        df = handler.calculate_technical_indicators(df)
        df = handler.calculate_volatility(df)
        df["Returns"] = df["Close"].pct_change()
        cleaned = df.dropna()

        required = ["Returns", "MA_10", "MA_30", "MACD", "RSI", "Volatility_10", "Volatility_30"]
        for col in required:
            assert col in cleaned.columns
            assert np.isfinite(cleaned[col].values).all()

        assert (cleaned["RSI"] >= 0).all() and (cleaned["RSI"] <= 100).all()

    def test_scaler_fits_on_training_split_only(self, monkeypatch):
        handler = StockDataHandler("AAPL")
        df = self._synthetic_price_df(200)
        # Inject an extreme price spike ONLY in the final 10 test rows
        df.iloc[-10:, df.columns.get_loc("Close")] = 50000.0

        monkeypatch.setattr(handler, "get_data", lambda: df.copy())
        (x_train, y_train), (x_test, y_test), scaler = handler.prepare_data(seq_len=60, train_split=0.8)

        assert x_train is not None and x_test is not None
        assert x_train.shape[1:] == (60, 7)
        # Because the scaler was fitted only on the first 80% (where prices ~100),
        # the 50,000 spike in the test set must NOT pull the training scaler's MA_10 max up to ~50,000.
        ma10_max = scaler.data_max_[1]
        assert ma10_max < 1000.0


class TestTransformerSecurityAndConfig:
    def test_path_traversal_rejected(self):
        with pytest.raises(ValueError):
            _validate_ticker_symbol("../../etc/passwd")
        with pytest.raises(ValueError):
            StockDataHandler("../secret")
        with pytest.raises(ValueError):
            _resolve_safe_path("models", "../config.json")

    def test_config_json_matches_bundled_models(self):
        with open("config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

        assert "num_decoder_layers" not in cfg["transformer_config"]
        assert len(cfg["stocks"]) >= 1

        for ticker, meta in cfg["stocks"].items():
            model_path = meta["model_path"]
            assert "\\" not in model_path, f"Backslash found in {ticker} model_path"
            assert os.path.exists(model_path), f"Missing checkpoint for {ticker}: {model_path}"
