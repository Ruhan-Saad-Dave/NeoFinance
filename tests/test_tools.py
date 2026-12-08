"""Unit and security tests for financial tools in neofinance/tools.py."""

import json
import math
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from neofinance import tools


# ---------------------------------------------------------------------------
# Financial Calculators & Arithmetic
# ---------------------------------------------------------------------------

class TestCalculation:
    def test_basic_operations(self):
        assert tools.calculation(10, 5, "addition") == 15
        assert tools.calculation(10, 5, "subtraction") == 5
        assert tools.calculation(10, 5, "multiplication") == 50
        assert tools.calculation(10, 4, "division") == 2.5
        assert tools.calculation(10, 4, "floor") == 2
        assert tools.calculation(10, 4, "remainder") == 2

    def test_division_by_zero(self):
        assert "Division by zero" in tools.calculation(10, 0, "division")
        assert "Division by zero" in tools.calculation(10, 0, "floor")
        assert "Division by zero" in tools.calculation(10, 0, "remainder")

    def test_invalid_mode(self):
        assert "Invalid" in tools.calculation(10, 5, "power")


class TestLoanAndMortgageCalculators:
    def test_loan_calculator_standard(self):
        result = tools.loan_calculator(25000, 6.5, 5)
        assert result["Monthly Payment"] == pytest.approx(489.15, abs=0.02)
        assert result["Total Cost"] == pytest.approx(29349.22, abs=0.5)
        assert result["Total Interest Paid"] == pytest.approx(4349.22, abs=0.5)

    def test_loan_calculator_zero_interest(self):
        result = tools.loan_calculator(12000, 0.0, 2)
        assert result["Monthly Payment"] == 500.0
        assert result["Total Cost"] == 12000.0
        assert result["Total Interest Paid"] == 0.0

    @pytest.mark.parametrize(
        "principal,rate,years",
        [(0, 5.0, 5), (-1000, 5.0, 5), (10000, -1.0, 5), (10000, 5.0, 0), (10000, 5.0, -3)],
    )
    def test_loan_calculator_invalid_inputs(self, principal, rate, years):
        result = tools.loan_calculator(principal, rate, years)
        assert "error" in result

    def test_mortgage_calculator_schedule_and_zero_final_balance(self):
        result = tools.mortgage_calculator(200000, 5.0, 30)
        assert result["Monthly Payment"] == pytest.approx(1073.64, abs=0.02)
        schedule = result["Amortization Schedule"]
        assert len(schedule) == 360
        final_balance = schedule[-1]["Remaining Balance"]
        assert final_balance == 0.0
        assert not math.copysign(1.0, final_balance) < 0  # Ensure no -0.0

    def test_mortgage_calculator_invalid_inputs(self):
        assert "error" in tools.mortgage_calculator(-50000, 5.0, 15)
        assert "error" in tools.mortgage_calculator(50000, 5.0, 0)


# ---------------------------------------------------------------------------
# Security: Input Validation, Path Traversal & Secret Redaction
# ---------------------------------------------------------------------------

class TestSecurityGuards:
    @pytest.mark.parametrize("bad_ticker", [
        "../../etc/passwd",
        "..\\windows\\system32",
        "AAPL&apikey=leaked",
        "AAPL; rm -rf /",
        "   ",
        "A" * 25,
    ])
    def test_ticker_validation_rejects_malicious_input(self, bad_ticker):
        with pytest.raises(ValueError):
            tools._validate_ticker(bad_ticker)

    @pytest.mark.parametrize("good_ticker,expected", [
        ("aapl", "AAPL"),
        ("HDFCBANK.NS", "HDFCBANK.NS"),
        ("GC=F", "GC=F"),
        ("BRK-B", "BRK-B"),
        ("^GSPC", "^GSPC"),
    ])
    def test_ticker_validation_accepts_valid_symbols(self, good_ticker, expected):
        assert tools._validate_ticker(good_ticker) == expected

    def test_currency_validation_rejects_injection(self):
        with pytest.raises(ValueError):
            tools._validate_currency("USD&function=OVERVIEW")
        assert tools._validate_currency("btc") == "BTC"

    def test_safe_model_path_blocks_traversal(self):
        with pytest.raises(ValueError):
            tools._safe_model_path("models", "../app.py")

    def test_secret_redaction_masks_api_key(self, monkeypatch):
        monkeypatch.setattr(tools, "ALPHA_API_KEY", "SUPER_SECRET_KEY_12345")
        monkeypatch.setenv("ALPHA_API_KEY", "SUPER_SECRET_KEY_12345")
        redacted = tools._redact_secrets("Connection failed for apikey=SUPER_SECRET_KEY_12345")
        assert "SUPER_SECRET_KEY_12345" not in redacted
        assert "[REDACTED]" in redacted


# ---------------------------------------------------------------------------
# External API Tools (Mocked HTTP / yfinance)
# ---------------------------------------------------------------------------

def _mock_json_response(payload):
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


class TestAlphaVantageTools:
    def test_fetch_stock_info_handles_none_strings(self, monkeypatch):
        monkeypatch.setattr(tools, "ALPHA_API_KEY", "TEST_KEY")
        payload = {"MarketCapitalization": "3000000000000", "RevenueTTM": "None"}
        with patch("neofinance.tools.requests.get", return_value=_mock_json_response(payload)) as mock_get:
            out = tools.fetch_stock_info("AAPL")
            assert "Financial Analysis of AAPL" in out
            assert "$3,000,000,000,000" in out
            # Ensure parameterized request + timeout are used
            _, kwargs = mock_get.call_args
            assert kwargs["timeout"] == tools.REQUEST_TIMEOUT
            assert kwargs["params"]["symbol"] == "AAPL"
            assert kwargs["params"]["apikey"] == "TEST_KEY"

    def test_alpha_vantage_rate_limit_handled_gracefully(self, monkeypatch):
        monkeypatch.setattr(tools, "ALPHA_API_KEY", "SECRET_ALPHA_KEY")
        payload = {"Information": "Thank you for using Alpha Vantage! API rate limit reached."}
        with patch("neofinance.tools.requests.get", return_value=_mock_json_response(payload)):
            out = tools.currency_exchange("USD", "INR")
            assert "rate limit" in out.lower() or "notice" in out.lower()
            assert "SECRET_ALPHA_KEY" not in out

    def test_currency_exchange_daily_respects_days_param(self, monkeypatch):
        monkeypatch.setattr(tools, "ALPHA_API_KEY", "TEST_KEY")
        series = {f"2026-01-{d:02d}": {"4. close": "1.10"} for d in range(1, 15)}
        payload = {"Time Series FX (Daily)": series}
        with patch("neofinance.tools.requests.get", return_value=_mock_json_response(payload)):
            out = json.loads(tools.currency_exchange_daily("EUR", "USD", days=3))
            assert len(out) == 3
            assert list(out.keys()) == ["2026-01-14", "2026-01-13", "2026-01-12"]

    def test_digital_currency_daily_respects_days_param(self, monkeypatch):
        monkeypatch.setattr(tools, "ALPHA_API_KEY", "TEST_KEY")
        series = {f"2026-02-{d:02d}": {"4a. close (USD)": "65000"} for d in range(1, 12)}
        payload = {"Time Series (Digital Currency Daily)": series}
        with patch("neofinance.tools.requests.get", return_value=_mock_json_response(payload)):
            out = json.loads(tools.digital_currency_daily("BTC", "USD", days=4))
            assert len(out) == 4

    def test_get_news_sentiment_handles_missing_timestamp(self, monkeypatch):
        monkeypatch.setattr(tools, "ALPHA_API_KEY", "TEST_KEY")
        payload = {
            "feed": [
                {
                    "title": "Sample Market Update",
                    "url": "https://example.com/news",
                    "time_published": "",
                    "summary": "Summary text",
                    "source": "Example News",
                    "overall_sentiment_label": "Bullish",
                    "ticker_sentiment": [{"ticker": "AAPL", "ticker_sentiment_label": "Bullish"}],
                }
            ]
        }
        with patch("neofinance.tools.requests.get", return_value=_mock_json_response(payload)):
            out = json.loads(tools.get_news_sentiment("AAPL", "technology"))
            assert len(out) == 1
            assert out[0]["published"] == "N/A"

    def test_get_intraday_stock_limits_records(self, monkeypatch):
        monkeypatch.setattr(tools, "ALPHA_API_KEY", "TEST_KEY")
        payload = {
            "Time Series (1min)": {
                "2026-03-01 10:02:00": {"1. open": "100", "2. high": "101", "3. low": "99", "4. close": "100.5", "5. volume": "500"},
                "2026-03-01 10:01:00": {"1. open": "99", "2. high": "100", "3. low": "98", "4. close": "99.5", "5. volume": "400"},
                "2026-03-01 10:00:00": {"1. open": "98", "2. high": "99", "3. low": "97", "4. close": "98.5", "5. volume": "300"},
            }
        }
        with patch("neofinance.tools.requests.get", return_value=_mock_json_response(payload)):
            out = json.loads(tools.get_intraday_stock("AAPL", mins=2))
            assert len(out) == 2

    def test_cloudinary_skipped_when_unconfigured(self, monkeypatch):
        monkeypatch.delenv("CLOUDINARY_CLOUD_NAME", raising=False)
        monkeypatch.delenv("CLOUDINARY_API_KEY", raising=False)
        monkeypatch.delenv("CLOUDINARY_API_SECRET", raising=False)
        assert tools.get_prediction_chart("AAPL", [[100.0], [101.0]], 100.0, 0.2) is None

    def test_byok_only_mode_blocks_server_key_fallback(self, monkeypatch):
        monkeypatch.setenv("ALLOW_SERVER_KEYS", "false")
        monkeypatch.setattr(tools, "ALPHA_API_KEY", "HOST_SERVER_KEY")
        monkeypatch.setenv("ALPHA_API_KEY", "HOST_SERVER_KEY")

        # Without user-provided key, server key must NOT be used
        assert tools.get_active_alpha_api_key() is None
        out = tools.currency_exchange("USD", "INR")
        assert "API Key Settings" in out
        assert "HOST_SERVER_KEY" not in out

        # With user-provided key in session_credentials, it resolves cleanly
        with tools.session_credentials({"alpha_api_key": "VISITOR_KEY_999"}):
            assert tools.get_active_alpha_api_key() == "VISITOR_KEY_999"

    def test_concurrent_users_have_zero_key_cross_connection(self, monkeypatch):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        monkeypatch.setenv("ALLOW_SERVER_KEYS", "false")
        barrier = threading.Barrier(2)
        seen_keys = {}

        def fake_get(url, params=None, timeout=None):
            barrier.wait(timeout=5)  # Force both user threads to overlap
            seen_keys[params["symbol"]] = params["apikey"]
            return _mock_json_response({"MarketCapitalization": "1000", "RevenueTTM": "100"})

        def run_user(ticker, key):
            with tools.session_credentials({"alpha_api_key": key}):
                return tools.fetch_stock_info(ticker)

        with patch("neofinance.tools.requests.get", side_effect=fake_get):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_a = pool.submit(run_user, "AAPL", "USER_A_ALPHA_KEY")
                f_b = pool.submit(run_user, "MSFT", "USER_B_ALPHA_KEY")
                assert "Financial Analysis of AAPL" in f_a.result()
                assert "Financial Analysis of MSFT" in f_b.result()

        assert seen_keys == {"AAPL": "USER_A_ALPHA_KEY", "MSFT": "USER_B_ALPHA_KEY"}
        assert tools.get_active_alpha_api_key() is None  # ContextVar reset cleanly

    def test_session_key_redacted_in_errors(self):
        with tools.session_credentials({"alpha_api_key": "PRIVATE_USER_KEY_777"}):
            redacted = tools._redact_secrets("Request failed with PRIVATE_USER_KEY_777")
            assert "PRIVATE_USER_KEY_777" not in redacted
            assert "[REDACTED]" in redacted

    def test_cloudinary_uses_per_session_credentials(self, monkeypatch):
        monkeypatch.setenv("ALLOW_SERVER_KEYS", "false")
        user_creds = {
            "cloudinary_cloud_name": "user_cloud",
            "cloudinary_api_key": "user_ckey",
            "cloudinary_api_secret": "user_csec",
        }
        with patch("neofinance.tools.cloudinary.uploader.upload", return_value={"secure_url": "https://cdn.example/chart.png"}) as mock_up:
            with tools.session_credentials(user_creds):
                url = tools.get_prediction_chart("AAPL", [[100.0], [102.0]], 100.0, 0.2)
                assert url == "https://cdn.example/chart.png"
                _, kwargs = mock_up.call_args
                assert kwargs["cloud_name"] == "user_cloud"
                assert kwargs["api_key"] == "user_ckey"
                assert kwargs["api_secret"] == "user_csec"


class TestYFinanceTools:
    def test_fetch_stock_history_formats_dates(self):
        df = pd.DataFrame(
            {"Close": [170.123, 172.456]},
            index=pd.to_datetime(["2026-01-02", "2026-01-03"]),
        )
        df.index.name = "Date"
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = df

        with patch("neofinance.tools.yf.Ticker", return_value=mock_ticker):
            out = tools.fetch_stock_history("AAPL", 2)
            assert "2026-01-02" in out
            assert "$170.12" in out

    def test_fetch_commodity_history_serializable(self):
        df = pd.DataFrame(
            {"Open": [2000.0], "High": [2010.0], "Low": [1995.0], "Close": [2005.0], "Volume": [100]},
            index=pd.to_datetime(["2026-01-02"]),
        )
        df.index.name = "Date"
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = df

        with patch("neofinance.tools.yf.Ticker", return_value=mock_ticker):
            out = tools.fetch_commodity_history("GC=F", 1)
            assert isinstance(out, list)
            assert out[0]["Date"] == "2026-01-02"
            assert json.dumps(out)  # Must be JSON serializable
