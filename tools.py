"""Domain-specific financial tools exposed to Gemini function calling."""

import io
import json
import logging
import os
import re
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import cloudinary
import cloudinary.uploader
import matplotlib.pyplot as plt
import numpy as np
import requests
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

ALPHA_API_KEY = os.getenv("ALPHA_API_KEY")
ALPHA_VANTAGE_BASE_URL = "https://www.alphavantage.co/query"
REQUEST_TIMEOUT = 15  # seconds

# Per-request/per-session credentials isolated via ContextVar (never shared across concurrent users)
_session_credentials: ContextVar[Dict[str, str]] = ContextVar("neofinance_session_credentials", default={})

sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def allow_server_keys() -> bool:
    """Return True if server .env keys may be used as fallback when user keys are not provided."""
    return os.getenv("ALLOW_SERVER_KEYS", "true").strip().lower() == "true"


@contextmanager
def session_credentials(creds: Optional[Dict[str, Optional[str]]]):
    """Bind per-user API credentials strictly to the current execution context."""
    cleaned = {
        k: v.strip()
        for k, v in (creds or {}).items()
        if isinstance(v, str) and v.strip()
    }
    token = _session_credentials.set(cleaned)
    try:
        yield
    finally:
        _session_credentials.reset(token)


def get_active_alpha_api_key() -> Optional[str]:
    """Resolve Alpha Vantage API key for the current session without mutating global state."""
    session_key = _session_credentials.get().get("alpha_api_key")
    if session_key:
        return session_key
    if allow_server_keys():
        return ALPHA_API_KEY or os.getenv("ALPHA_API_KEY")
    return None


def get_active_cloudinary_credentials() -> Optional[Dict[str, str]]:
    """Resolve Cloudinary credentials for the current session without mutating global config."""
    creds = _session_credentials.get()
    user_cloud = creds.get("cloudinary_cloud_name")
    user_key = creds.get("cloudinary_api_key")
    user_secret = creds.get("cloudinary_api_secret")
    if user_cloud and user_key and user_secret:
        return {
            "cloud_name": user_cloud,
            "api_key": user_key,
            "api_secret": user_secret,
            "secure": True,
        }

    if allow_server_keys():
        srv_cloud = os.getenv("CLOUDINARY_CLOUD_NAME")
        srv_key = os.getenv("CLOUDINARY_API_KEY")
        srv_secret = os.getenv("CLOUDINARY_API_SECRET")
        if srv_cloud and srv_key and srv_secret:
            return {
                "cloud_name": srv_cloud,
                "api_key": srv_key,
                "api_secret": srv_secret,
                "secure": True,
            }

    return None

# Strict allowlists to prevent path traversal and query-parameter injection
_TICKER_RE = re.compile(r"^[A-Za-z0-9.\-^=]{1,20}$")
_CURRENCY_RE = re.compile(r"^[A-Za-z0-9]{2,10}$")
_TOPIC_RE = re.compile(r"^[A-Za-z0-9_]{1,40}$")

_VALID_TOPICS = {
    "blockchain",
    "manufacturing",
    "real_estate",
    "retail_wholesale",
    "technology",
    "earnings",
    "ipo",
    "mergers_and_acquisitions",
    "financial_markets",
    "economic_monetary",
    "economic_macro",
    "life_sciences",
    "life_science",
    "economy_fiscal",
    "energy_transportation",
    "finance",
}


def _redact_secrets(message: str) -> str:
    """Mask configured and session API keys/secrets so they never leak in logs or UI responses."""
    sanitized = str(message)
    for env_var in ("ALPHA_API_KEY", "GEMINI_API_KEY", "CLOUDINARY_API_SECRET", "CLOUDINARY_API_KEY"):
        secret = os.getenv(env_var)
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    if ALPHA_API_KEY:
        sanitized = sanitized.replace(ALPHA_API_KEY, "[REDACTED]")
    for key_name, secret in _session_credentials.get().items():
        if secret and key_name != "gemini_model":
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


def _validate_ticker(ticker: str) -> str:
    """Validate and normalize a market ticker symbol, rejecting path-traversal or injection input."""
    if not isinstance(ticker, str):
        raise ValueError("Ticker symbol must be a string.")
    cleaned = ticker.strip().upper()
    if not cleaned or ".." in cleaned or not _TICKER_RE.match(cleaned):
        raise ValueError(f"Invalid ticker symbol: '{ticker}'.")
    return cleaned


def _validate_currency(code: str) -> str:
    """Validate and normalize a fiat or cryptocurrency code."""
    if not isinstance(code, str):
        raise ValueError("Currency code must be a string.")
    cleaned = code.strip().upper()
    if not _CURRENCY_RE.match(cleaned):
        raise ValueError(f"Invalid currency code: '{code}'.")
    return cleaned


def _validate_topic(topic: str) -> str:
    """Validate an Alpha Vantage news topic."""
    if not isinstance(topic, str):
        raise ValueError("Topic must be a string.")
    cleaned = topic.strip().lower()
    if not _TOPIC_RE.match(cleaned) or cleaned not in _VALID_TOPICS:
        raise ValueError(f"Invalid news topic: '{topic}'.")
    return cleaned


def _validate_positive_int(value: int, name: str, max_value: int = 3650) -> int:
    """Ensure integer parameters are strictly positive and bounded."""
    try:
        ival = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if ival < 1 or ival > max_value:
        raise ValueError(f"{name} must be between 1 and {max_value}.")
    return ival


def _safe_int(value: Any, default: int = 0) -> int:
    """Safely parse integer strings from external APIs (handles 'None', '', and floats)."""
    if value is None:
        return default
    if isinstance(value, str) and value.strip().lower() in ("", "none", "n/a", "null"):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_model_path(models_dir: str, filename: str) -> str:
    """Resolve a model file path safely inside models_dir, preventing directory traversal."""
    base_dir = os.path.abspath(models_dir)
    target_path = os.path.abspath(os.path.join(base_dir, filename))
    if os.path.commonpath([base_dir, target_path]) != base_dir:
        raise ValueError("Resolved model path escapes the models directory.")
    return target_path


def _fetch_alpha_vantage(params: Dict[str, Any]) -> Dict[str, Any]:
    """Perform a parameterized, timeout-bounded Alpha Vantage API call with rate-limit checks."""
    api_key = get_active_alpha_api_key()
    if not api_key:
        raise RuntimeError(
            "Alpha Vantage API key is missing. Open ⚙️ API Key Settings to enter your own Alpha Vantage key."
        )

    query = dict(params)
    query["apikey"] = api_key

    response = requests.get(ALPHA_VANTAGE_BASE_URL, params=query, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()

    if not isinstance(data, dict):
        raise ValueError("Unexpected response format from Alpha Vantage.")

    if "Error Message" in data:
        raise ValueError(f"Alpha Vantage error: {data['Error Message']}")
    if "Note" in data:
        raise RuntimeError(f"Alpha Vantage rate limit reached: {data['Note']}")
    if "Information" in data:
        raise RuntimeError(f"Alpha Vantage notice: {data['Information']}")

    return data


def fetch_stock_info(symbol: str) -> str:
    """
    Fetches financial metrics like Market Cap, Revenue, and Revenue Multiple using Alpha Vantage.

    Args:
        symbol: Ticker Symbol of the stock whose info to retrieve. Append .NS for National Stock Exchange of India, .BSE for Bombay Stock Exchange of India.
    Returns:
        A string message with all the info.
    """
    try:
        symbol = _validate_ticker(symbol)
        data = _fetch_alpha_vantage({"function": "OVERVIEW", "symbol": symbol})

        if not data or ("MarketCapitalization" not in data and "RevenueTTM" not in data):
            return f"No company overview data found for {symbol}."

        market_cap = _safe_int(data.get("MarketCapitalization"), default=0)
        total_revenue = _safe_int(data.get("RevenueTTM"), default=0)
        revenue_multiple = market_cap / total_revenue if total_revenue > 0 else None

        insights = [
            f"📊 **Financial Analysis of {symbol}**",
            f"Here's an analysis of {symbol}'s financial status based on its market capitalization and total revenue:\n",
            f"💰 **Market Capitalization:** {symbol} is valued at approximately **${market_cap:,.0f}**.",
        ]

        if market_cap > 1_000_000_000_000:
            insights.append("🔹 This places it among the largest global companies, indicating strong investor confidence.")
        elif market_cap > 100_000_000_000:
            insights.append("🔹 This is a large-cap company, showing strong stability and market influence.")
        else:
            insights.append("🔹 This is a mid or small-cap company, which may offer growth opportunities but with higher risk.")

        insights.append(f"\n📈 **Total Revenue:** {symbol} generated **${total_revenue:,.0f}** in revenue.")
        if total_revenue > 500_000_000_000:
            insights.append("🔹 This is an extremely high revenue figure, showing market dominance.")
        elif total_revenue > 50_000_000_000:
            insights.append("🔹 The company has strong revenue streams, indicating stability.")
        else:
            insights.append("🔹 Revenue is moderate, and future growth will depend on market strategy.")

        if revenue_multiple is not None:
            insights.append(f"\n📊 **Revenue Multiple:** ${market_cap:,.0f} ÷ ${total_revenue:,.0f} = **{revenue_multiple:.2f}**")
            if revenue_multiple > 10:
                insights.append("🔹 Investors are pricing in significant future growth, but expectations are high.")
            elif revenue_multiple > 5:
                insights.append("🔹 The stock is fairly valued based on revenue, suggesting balanced growth.")
            else:
                insights.append("🔹 The valuation is relatively low, which may indicate an undervalued opportunity.")

        insights.append("\n### **🚀 Key Takeaways**")
        if revenue_multiple is not None and revenue_multiple > 10:
            insights.append("✅ Strong market confidence but with high expectations.")
        elif revenue_multiple is not None and revenue_multiple > 5:
            insights.append("✅ Stable financials with reasonable growth potential.")
        else:
            insights.append("✅ The company may be undervalued or facing slower growth.")

        return "\n".join(insights)

    except Exception as e:
        return f"Error fetching stock info for {symbol}: {_redact_secrets(str(e))}"


def fetch_stock_history(ticker: str, days: int) -> str:
    """
    Returns the stock price of a stock few days into the past. Data obtained from Yahoo Finance.

    Args:
        ticker: Ticker symbol of the stock to whose historical price to retrieve. Append .NS for National Stock Exchange of India, .BO for Bombay Stock Exchange, .L for London Stock Exchange.
        days: Number of days into the past to fetch.

    Returns:
        A string message containing closing price of the stock.
    """
    try:
        ticker = _validate_ticker(ticker)
        days = _validate_positive_int(days, "days", max_value=3650)

        stock = yf.Ticker(ticker)
        hist = stock.history(period=f"{days}d")

        if hist.empty:
            return f"No historical data found for {ticker}."

        hist = hist.reset_index()
        hist["Date"] = hist["Date"].dt.strftime("%Y-%m-%d")
        result = hist.to_dict(orient="records")

        formatted_data = "\n".join(
            f"📅 Date: {entry['Date']}, Close: ${round(float(entry['Close']), 2)}"
            for entry in result
        )

        return formatted_data if formatted_data.strip() else f"No historical data found for {ticker}."

    except Exception as e:
        return f"Error fetching stock history for {ticker}: {_redact_secrets(str(e))}"


def get_prediction_chart(ticker: str, predictions, current_price: float, volatility: float) -> Optional[str]:
    """Generate a PNG image of stock price predictions and upload to Cloudinary using per-session credentials."""
    cloud_creds = get_active_cloudinary_credentials()
    if not cloud_creds:
        logger.warning("Cloudinary credentials not configured for this session; skipping chart upload.")
        return None

    days = np.arange(len(predictions))
    confidence_intervals = [np.sqrt(i / 252) * volatility * current_price for i in range(len(predictions))]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.fill_between(
        days,
        [p[0] - 2 * confidence_intervals[i] for i, p in enumerate(predictions)],
        [p[0] + 2 * confidence_intervals[i] for i, p in enumerate(predictions)],
        color="lightblue",
        alpha=0.3,
        label="95% Confidence",
    )

    ax.fill_between(
        days,
        [p[0] - confidence_intervals[i] for i, p in enumerate(predictions)],
        [p[0] + confidence_intervals[i] for i, p in enumerate(predictions)],
        color="blue",
        alpha=0.3,
        label="68% Confidence",
    )

    ax.plot(days, [p[0] for p in predictions], marker="o", color="darkblue", label="Predicted Price")

    ax.set_title(f"{ticker} - Price Prediction")
    ax.set_xlabel("Time Steps")
    ax.set_ylabel("Predicted Price")
    ax.grid(True)
    ax.legend()

    img_buffer = io.BytesIO()
    fig.savefig(img_buffer, format="png", bbox_inches="tight")
    plt.close(fig)

    img_buffer.seek(0)
    upload_response = cloudinary.uploader.upload(
        img_buffer,
        folder="stock_predictions",
        **cloud_creds,
    )
    return upload_response.get("secure_url")


def predict_stock_price(ticker: str, days: int) -> str:
    """
    Predicts the stock price of a stock few days into the future. Use this when the time duration is interms of days, weeks , months or year. Model trained on data from Yahoo Finance, using custom built transformer.

    Args:
        ticker: Ticker symbol of the stock to predict. Append .NS for National Stock Exchange of India, .BO for Bombay Stock Exchange, .L for London Stock Exchange.
        days: Number of days into the future to predict.

    Returns:
        A string message containing the prediction price, link to graph plot and other details.
    """
    try:
        ticker = _validate_ticker(ticker)
        days = _validate_positive_int(days, "days", max_value=365)

        from stock_prediction_transformer import StockManager

        stock_manager = StockManager()

        models_dir = "models"
        os.makedirs(models_dir, exist_ok=True)
        model_path = _safe_model_path(models_dir, f"{ticker}_model.pt")

        if not os.path.exists(model_path):
            add_msg = stock_manager.add_stock(ticker)
            if "Failed" in add_msg:
                return f"❌ Failed to add stock {ticker}. Try again."
            stock_manager.train_stock(ticker)
            stock_manager.evaluate_stock(ticker)

        _, predictions, info = stock_manager.predict_stock(ticker, days)

        if predictions is None or len(predictions) == 0:
            return "❌ Model did not generate valid multi-day predictions."

        predicted_price = round(float(predictions[-1][0]), 2)
        current_price = float(info.get("current_price", 0))
        accuracy = round((info.get("accuracy") or 0) * 100, 2)
        volatility = float(info.get("volatility", 0.3))

        img_url = get_prediction_chart(ticker, predictions, current_price, volatility)

        if current_price > 0:
            percent_change = round(((predicted_price - current_price) / current_price) * 100, 2)
            change_str = f"{percent_change:+.2f}% {'increase' if percent_change >= 0 else 'decrease'}"
        else:
            change_str = "change (Current price unavailable)"

        day_label = "day" if days == 1 else "days"
        lines = [
            f"🚀 **Prediction:** The price of **{ticker}** is expected to be **${predicted_price:.2f}** in {days} {day_label}.",
            f"💰 **Current Price:** ${current_price:.2f}, anticipating a {change_str}.",
            f"📊 **Model Accuracy:** {accuracy:.2f}%. While I try to be precise, the market can be unpredictable! 🎢",
        ]
        if img_url:
            lines.append(f"📈 **Prediction Chart:** [View Graph]({img_url})")

        return "\n\n".join(lines)

    except Exception as e:
        logger.exception("Error predicting daily stock price for %s", ticker)
        return f"❌ Error predicting stock price for {ticker}: {_redact_secrets(str(e))}"


def currency_exchange(from_name: str, to_name: str) -> str:
    """
    Obtains the current day's currency exchange price from one to another.

    Args:
        from_name: The currency to get the exchange rate for. It can either be a physical currency or digital/crypto currency. For example: USD or BTC.
        to_name: The destination currency for the exchange rate. It can either be a physical currency or digital/crypto currency. For example: USD or BTC.
    Returns:
        A string message telling the exchange rate.
    """
    try:
        from_code = _validate_currency(from_name)
        to_code = _validate_currency(to_name)

        data = _fetch_alpha_vantage(
            {
                "function": "CURRENCY_EXCHANGE_RATE",
                "from_currency": from_code,
                "to_currency": to_code,
            }
        )

        exchange_rate_info = data.get("Realtime Currency Exchange Rate")
        if not exchange_rate_info:
            return f"Could not retrieve exchange rate for {from_code} to {to_code}."

        from_currency = exchange_rate_info["1. From_Currency Code"]
        to_currency = exchange_rate_info["3. To_Currency Code"]
        exchange_rate = float(exchange_rate_info["5. Exchange Rate"])
        last_refreshed = exchange_rate_info["6. Last Refreshed"]

        return f"Exchange Rate ({from_currency} to {to_currency}): {exchange_rate}, last refreshed on {last_refreshed}"

    except Exception as e:
        return f"Error fetching currency exchange rate: {_redact_secrets(str(e))}"


def currency_exchange_daily(from_name: str, to_name: str, days: int) -> str:
    """
    Returns the past few days currency exchange price from one to another.

    Args:
        from_name: The currency from which to convert. Eg: EUR
        to_name: The currency into which to convert. Eg: JPY
        days: The number of days from the past to get the rates
    Returns:
        A string in json format telling the exchange rates of past few days.
    """
    try:
        from_code = _validate_currency(from_name)
        to_code = _validate_currency(to_name)
        days = _validate_positive_int(days, "days", max_value=365)

        data = _fetch_alpha_vantage(
            {
                "function": "FX_DAILY",
                "from_symbol": from_code,
                "to_symbol": to_code,
            }
        )

        time_series = data.get("Time Series FX (Daily)")
        if not time_series:
            return f"No daily FX data available for {from_code} to {to_code}."

        dates = sorted(time_series.keys(), reverse=True)
        selected_dates = dates[:days]
        formatted_data = {date: time_series[date] for date in selected_dates}
        return json.dumps(formatted_data, indent=4)

    except Exception as e:
        return f"Error fetching daily FX rates: {_redact_secrets(str(e))}"


def crypto_currency_exchange(from_name: str, to_name: str) -> str:
    """
    Obtains the current day's crypto exchange price into the country currency price.

    Args:
        from_name: The crypto currency symbol to get the exchange rate for. For example: BTC.
        to_name: The destination currency for the exchange rate. For example: USD.
    Returns:
        A string message telling the exchange rate.
    """
    return currency_exchange(from_name, to_name)


def digital_currency_daily(from_name: str, to_name: str, days: int) -> str:
    """
    Obtains the past few days exchange price of a digital/crypto currency to a physical one.

    Args:
        from_name: The digital/crypto currency whose price to obtain. Eg: BTC.
        to_name: The exchange market of physical currency to convert to. Eg: EUR.
        days: Number of days into the past to check for the rates.
    Returns:
        A string json messages containing the exchange rates of the past few days.
    In case of error:
        Get the conversion of US dollars and use the currency_exchange_daily function to convert the obtained US dollars into that currency, use the calculator function when necessary.
    """
    try:
        from_code = _validate_currency(from_name)
        to_code = _validate_currency(to_name)
        days = _validate_positive_int(days, "days", max_value=365)

        data = _fetch_alpha_vantage(
            {
                "function": "DIGITAL_CURRENCY_DAILY",
                "symbol": from_code,
                "market": to_code,
            }
        )

        time_series = data.get("Time Series (Digital Currency Daily)")
        if not time_series:
            return f"No daily digital currency data available for {from_code} in {to_code}."

        dates = sorted(time_series.keys(), reverse=True)
        selected_dates = dates[:days]
        formatted_data = {date: time_series[date] for date in selected_dates}
        return json.dumps(formatted_data, indent=4)

    except Exception as e:
        return f"Error fetching daily digital currency rates: {_redact_secrets(str(e))}"


def calculation(num1: float, num2: float, mode: str) -> Union[str, float]:
    """
    Used for basic mathematics calculation.

    Args:
        num1: The first number in the equation.
        num2: The second number in the equation.
        mode: What type of operation to do. Available are Addition, Subtraction, Multiplication, Division, Floor division and Remainder.
    mode:
        addition: returns num1 + num2
        subtraction: returns num1 - num2
        multiplication: returns num1 * num2
        division: returns num1 / num2
        floor: for floor division, returns num1 // num2
        remainder: returns num1 % num2
    Returns:
        A float carrying the result.
    In case of error:
        Will return a string message
    """
    if not isinstance(mode, str):
        return "Invalid operation mode."

    op = mode.strip().lower()
    if op == "addition":
        return num1 + num2
    if op == "subtraction":
        return num1 - num2
    if op == "multiplication":
        return num1 * num2
    if op == "division":
        if num2 == 0:
            return "Division by zero error."
        return num1 / num2
    if op == "floor":
        if num2 == 0:
            return "Division by zero error."
        return num1 // num2
    if op == "remainder":
        if num2 == 0:
            return "Division by zero error."
        return num1 % num2
    return "Invalid symbol, or might not be implemented yet."


def loan_calculator(principal: float, annual_rate: float, years: int) -> Dict[str, Union[float, str]]:
    """
    Calculate monthly loan payment, total payment, and total interest for a general loan like personal loan, auto loan and student loan, but strictly excluding home mortgage. Uses loan amortization formula to calculate the monthly payment.

    Args:
        principal: Total loan amount (P)
        annual_rate: Annual interest rate in percentage (r)
        years: Loan term in years (n)
    Return:
        A dictionary with payment details.
    """
    if principal <= 0:
        return {"error": "Principal must be greater than 0."}
    if annual_rate < 0:
        return {"error": "Annual interest rate cannot be negative."}
    if years <= 0:
        return {"error": "Loan term in years must be greater than 0."}

    monthly_rate = (annual_rate / 100) / 12
    total_payments = int(years * 12)

    if monthly_rate > 0:
        monthly_payment = (
            principal * monthly_rate * (1 + monthly_rate) ** total_payments
        ) / ((1 + monthly_rate) ** total_payments - 1)
    else:
        monthly_payment = principal / total_payments

    total_cost = monthly_payment * total_payments
    total_interest = total_cost - principal

    return {
        "Monthly Payment": round(monthly_payment, 2),
        "Total Cost": round(total_cost, 2),
        "Total Interest Paid": round(total_interest, 2),
    }


def mortgage_calculator(
    principal: float, annual_rate: float, years: int
) -> Dict[str, Union[float, str, List[Dict[str, float]]]]:
    """
    Calculate monthly mortgage payment, total payment, total interest, and provide an amortization schedule only for home mortgage.

    Args:
        principal: Total loan amount (P)
        annual_rate: Annual interest rate in percentage (r)
        years: Loan term in years (n)
    Returns:
        A dictionary with mortgage details and amortization schedule.
    """
    if principal <= 0:
        return {"error": "Principal must be greater than 0."}
    if annual_rate < 0:
        return {"error": "Annual interest rate cannot be negative."}
    if years <= 0:
        return {"error": "Mortgage term in years must be greater than 0."}

    monthly_rate = (annual_rate / 100) / 12
    total_payments = int(years * 12)

    if monthly_rate > 0:
        monthly_payment = (
            principal * monthly_rate * (1 + monthly_rate) ** total_payments
        ) / ((1 + monthly_rate) ** total_payments - 1)
    else:
        monthly_payment = principal / total_payments

    balance = float(principal)
    amortization_schedule: List[Dict[str, float]] = []

    for month in range(1, total_payments + 1):
        interest_payment = balance * monthly_rate
        principal_payment = monthly_payment - interest_payment
        balance = max(0.0, balance - principal_payment)
        rounded_balance = 0.0 if abs(balance) < 0.005 else round(balance, 2)

        amortization_schedule.append(
            {
                "Month": month,
                "Interest Paid": round(interest_payment, 2),
                "Principal Paid": round(principal_payment, 2),
                "Remaining Balance": rounded_balance,
            }
        )

    total_paid = monthly_payment * total_payments
    total_interest = total_paid - principal

    return {
        "Monthly Payment": round(monthly_payment, 2),
        "Total Paid": round(total_paid, 2),
        "Total Interest Paid": round(total_interest, 2),
        "Amortization Schedule": amortization_schedule,
    }


def top_gainers_losers() -> str:
    """
    Returns the top 10 gainers and losers information in the stock market for the current date.
    """
    try:
        data = _fetch_alpha_vantage({"function": "TOP_GAINERS_LOSERS"})

        top_gainers = [
            {
                "Ticker": stock.get("ticker"),
                "Price": stock.get("price"),
                "Change %": stock.get("change_percentage"),
                "Volume": stock.get("volume"),
            }
            for stock in data.get("top_gainers", [])[:10]
        ]
        top_losers = [
            {
                "Ticker": stock.get("ticker"),
                "Price": stock.get("price"),
                "Change %": stock.get("change_percentage"),
                "Volume": stock.get("volume"),
            }
            for stock in data.get("top_losers", [])[:10]
        ]
        most_traded = [
            {
                "Ticker": stock.get("ticker"),
                "Price": stock.get("price"),
                "Volume": stock.get("volume"),
            }
            for stock in data.get("most_actively_traded", [])[:10]
        ]
        extracted_data = {
            "Last Updated": data.get("last_updated", "N/A"),
            "Top Gainers": top_gainers,
            "Top Losers": top_losers,
            "Most Actively Traded": most_traded,
        }

        return json.dumps(extracted_data, indent=2)
    except Exception as e:
        return f"Error fetching top gainers and losers: {_redact_secrets(str(e))}"


def fetch_commodity_history(ticker: str, days: int) -> Union[str, List[dict]]:
    """
    Fetch historical commodity prices for a given ticker and number of days into the past.

    Args:
        ticker (str): Commodity ticker symbol for the stock whose history is to be obtained
            Gold GC=F
            Silver SI=F
            Platinum PL=F
            Copper: HG=F
        days (int): Number of days of historical data to fetch
    Returns:
        json serializable list of dictionaries containing columns Date, Open, High, Low, Close, Volume, Dividends, Stock Splits.
    """
    try:
        ticker = _validate_ticker(ticker)
        days = _validate_positive_int(days, "days", max_value=3650)

        stock = yf.Ticker(ticker)
        hist = stock.history(period=f"{days}d")

        if hist.empty:
            return f"No historical commodity data found for {ticker}."

        hist = hist.reset_index()
        if "Date" in hist.columns:
            hist["Date"] = hist["Date"].dt.strftime("%Y-%m-%d")

        return hist.to_dict(orient="records")

    except Exception as e:
        return f"Error fetching commodity history for {ticker}: {_redact_secrets(str(e))}"


def get_news_sentiment(ticker: str, topic: str) -> str:
    """
    Gives the top 10 news articles on the provided topic on a provided stock company. News data obtained from Alpha Vantage.

    Args:
        ticker: The ticker symbol of the stock company whose news to retrieve. Append .NS for National Stock Exchange of India, .BSE for Bombay Stock Exchange of India.
        topic: The topic of the news required. Available are blockchain, manufacturing, real_estate, retail_wholesale, technology, earnings, ipo, mergers_and_acquisitions, financial_markets, economic_monetary, economic_macro, life_sciences, economy_fiscal, energy_transportation, finance

    Returns:
        A string message containing all the news.
    """
    try:
        ticker = _validate_ticker(ticker)
        topic = _validate_topic(topic)

        data = _fetch_alpha_vantage(
            {
                "function": "NEWS_SENTIMENT",
                "tickers": ticker,
                "topic": topic,
                "limit": 10,
            }
        )

        cleaned_feed = []
        for item in data.get("feed", []):
            raw_time = item.get("time_published", "")
            try:
                published = datetime.strptime(raw_time, "%Y%m%dT%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
            except (TypeError, ValueError):
                published = raw_time or "N/A"

            cleaned_feed.append(
                {
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "published": published,
                    "summary": item.get("summary"),
                    "source": item.get("source"),
                    "overall_sentiment": item.get("overall_sentiment_label"),
                    "tickers": [
                        {
                            "ticker": t.get("ticker"),
                            "sentiment": t.get("ticker_sentiment_label"),
                        }
                        for t in item.get("ticker_sentiment", [])
                    ],
                }
            )

        if not cleaned_feed:
            return f"No news articles found for {ticker} under topic '{topic}'."

        return json.dumps(cleaned_feed, indent=2)
    except Exception as e:
        return f"Error fetching news sentiment: {_redact_secrets(str(e))}"


def get_intraday_stock(ticker: str, mins: int) -> str:
    """
    Gives the intraday stock price of a company few mins in the past, data obtained from Alpha Vantage.

    Args:
        ticker: The ticker symbol of stock whose price to obtain. Append .NS for National Stock Exchange of India, .BSE for Bombay Stock Exchange of India.
        mins: Number of minutes into the past to obtain the data.
    Returns:
        A string message giving all the data.
    """
    try:
        ticker = _validate_ticker(ticker)
        mins = _validate_positive_int(mins, "mins", max_value=1440)

        data = _fetch_alpha_vantage(
            {
                "function": "TIME_SERIES_INTRADAY",
                "symbol": ticker,
                "interval": "1min",
            }
        )

        time_series = data.get("Time Series (1min)", {})
        if not time_series:
            return f"No intraday data found for {ticker}."

        cleaned_data = []
        for timestamp, values in time_series.items():
            cleaned_data.append(
                {
                    "timestamp": timestamp,
                    "open": float(values["1. open"]),
                    "high": float(values["2. high"]),
                    "low": float(values["3. low"]),
                    "close": float(values["4. close"]),
                    "volume": int(values["5. volume"]),
                }
            )
            if len(cleaned_data) >= mins:
                break

        return json.dumps(cleaned_data, indent=2)
    except Exception as e:
        return f"Error fetching intraday stock data: {_redact_secrets(str(e))}"


def predict_stock_intraday_price(ticker: str, mins: int) -> str:
    """
    Predicts the intraday stock price after few minutes of a stock. Use this when time is in terms of mins and hours. Model trained on data from Alpha Vantage, using custom transformer model.

    Args:
        ticker: Ticker symbol of the stock to predict. Append .NS for National Stock Exchange of India, .BSE for Bombay Stock Exchange of India. If .NS doesn't work then try .BSE for the same stock.
        mins: Number of minutes into the future to predict.
    Returns:
        A string message containing the stock price, link to generated graph and other details.
    """
    try:
        ticker = _validate_ticker(ticker)
        mins = _validate_positive_int(mins, "mins", max_value=390)

        from stock_prediction_transformer_intraday import StockManager

        stock_manager = StockManager()

        models_dir = "models"
        os.makedirs(models_dir, exist_ok=True)
        model_path = _safe_model_path(models_dir, f"{ticker}_model_intraday.pt")

        if not os.path.exists(model_path):
            add_msg = stock_manager.add_stock(ticker)
            if "Failed" in add_msg:
                return f"❌ Failed to add stock {ticker}. Try again."
            stock_manager.train_stock(ticker)
            stock_manager.evaluate_stock(ticker)

        _, predictions, info = stock_manager.predict_stock(ticker, mins)

        if predictions is None or len(predictions) == 0:
            return "❌ Model did not generate valid intraday predictions."

        predicted_price = round(float(predictions[-1][0]), 2)
        current_price = float(info.get("current_price", 0))
        accuracy = round((info.get("accuracy") or 0) * 100, 2)
        volatility = float(info.get("volatility", 0.3))

        img_url = get_prediction_chart(ticker, predictions, current_price, volatility)

        if current_price > 0:
            percent_change = round(((predicted_price - current_price) / current_price) * 100, 2)
            change_str = f"{percent_change:+.2f}% {'increase' if percent_change >= 0 else 'decrease'}"
        else:
            change_str = "change (Current price unavailable)"

        min_label = "minute" if mins == 1 else "minutes"
        lines = [
            f"🚀 **Intraday Prediction:** The price of **{ticker}** is expected to be **${predicted_price:.2f}** in {mins} {min_label}.",
            f"💰 **Current Price:** ${current_price:.2f}, anticipating a {change_str}.",
            f"📊 **Model Accuracy:** {accuracy:.2f}%. While I try to be precise, the market can be unpredictable! 🎢",
        ]
        if img_url:
            lines.append(f"📈 **Prediction Chart:** [View Graph]({img_url})")

        return "\n\n".join(lines)

    except Exception as e:
        logger.exception("Error predicting intraday stock price for %s", ticker)
        return f"❌ Error predicting intraday stock price for {ticker}: {_redact_secrets(str(e))}"


if __name__ == "__main__":
    test_ticker = "AAPL"
    print(f"Historical prices for {test_ticker}: {fetch_stock_history(test_ticker, 5)}")
    print(f"Loan sample: {loan_calculator(25000, 6.5, 5)}")
