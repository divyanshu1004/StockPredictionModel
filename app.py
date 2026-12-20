from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

LOOKBACK_WINDOW = 50
TRAIN_RATIO = 0.80
MIN_DATA_POINTS = 125
FUTURE_DAYS = 30
LAG_DAYS = (1, 2, 3, 5, 10, 20)
MA_WINDOWS = (5, 10, 20, 50)


def build_features_from_closes(closes: np.ndarray) -> np.ndarray:
    """Build lag-return, moving-average-ratio, and volatility features from a 1D close array."""
    s = pd.Series(closes, dtype=float)
    ret_1 = s.pct_change()

    cols = {}
    for lag in LAG_DAYS:
        cols[f"ret_{lag}"] = s.pct_change(lag)
    for w in MA_WINDOWS:
        ma = s.rolling(w).mean()
        cols[f"ma_ratio_{w}"] = (s / ma) - 1.0
    cols["vol_10"] = ret_1.rolling(10).std()
    cols["vol_20"] = ret_1.rolling(20).std()

    return pd.DataFrame(cols).to_numpy(dtype=float)


@st.cache_resource
def train_stock_model(symbol: str, train_closes: tuple[float, ...]):
    """Train a fast gradient-boosted model on the searched stock's own training returns."""
    closes = np.asarray(train_closes, dtype=float)
    features = build_features_from_closes(closes)
    next_returns = pd.Series(closes).pct_change().shift(-1).to_numpy(dtype=float)

    valid_mask = ~np.isnan(features).any(axis=1) & ~np.isnan(next_returns)
    x_train = features[valid_mask]
    y_train = next_returns[valid_mask]

    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=20,
        random_state=42,
    )
    model.fit(x_train, y_train)
    return model


@st.cache_data(ttl=300)
def search_yahoo_finance(query: str):
    """Search Yahoo Finance for stock symbols and company names."""
    if not query or len(query) < 1:
        return []

    try:
        url = "https://query2.finance.yahoo.com/v1/finance/search"
        params = {
            "q": query,
            "quotesCount": 10,
            "newsCount": 0,
            "enableFuzzyQuery": True,
            "quotesQueryId": "tss_match_phrase_query",
        }
        headers = {"User-Agent": "Mozilla/5.0"}

        response = requests.get(url, params=params, headers=headers, timeout=5)
        response.raise_for_status()
        data = response.json()
        results = []

        for quote in data.get("quotes", []):
            symbol = quote.get("symbol", "")
            name = quote.get("longname") or quote.get("shortname", "")
            exchange = quote.get("exchDisp", "")
            quote_type = quote.get("quoteType", "")

            if quote_type in ["EQUITY", "ETF", "MUTUALFUND"]:
                display_text = f"{name} ({symbol})"
                if exchange:
                    display_text += f" - {exchange}"
                results.append(
                    {
                        "display": display_text,
                        "symbol": symbol,
                        "name": name,
                    }
                )

        return results
    except Exception as e:
        st.error(f"Search error: {e}")
        return []


@st.cache_data(ttl=300)
def fetch_stock_data(symbol: str) -> pd.DataFrame:
    """Fetch up to the most recent 10 years of daily stock data in a single request."""
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="max", auto_adjust=True)

    if hist.empty:
        return hist

    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = hist.columns.get_level_values(0)

    hist.index = pd.to_datetime(hist.index).tz_localize(None)
    hist = hist.dropna(subset=["Close"]).sort_index()

    if hist.empty:
        return hist

    earliest_date = hist.index.min().date()
    current_date = datetime.now().date()
    ten_years_ago = current_date - timedelta(days=365 * 10)
    start_date = max(earliest_date, ten_years_ago)

    return hist.loc[hist.index.date >= start_date].copy()


st.header("Stock Market Predictor")

# Search Interface
st.subheader("🔍 Search Stock")

if "selected_symbol" not in st.session_state:
    st.session_state.selected_symbol = ""

quick_picks = ["AAPL", "MSFT", "GOOGL", "TSLA", "HDFCBANK.NS", "RELIANCE.NS"]
st.caption("Quick picks:")
pick_cols = st.columns(len(quick_picks))
for col, ticker_symbol in zip(pick_cols, quick_picks):
    if col.button(ticker_symbol, use_container_width=True, key=f"pick_{ticker_symbol}"):
        st.session_state.selected_symbol = ticker_symbol

search_query = st.text_input(
    "Search by company name or ticker symbol",
    value=st.session_state.selected_symbol,
    placeholder="e.g., Apple, Tesla, Microsoft, HDFCBANK.NS...",
).strip()

if search_query != st.session_state.selected_symbol:
    st.session_state.selected_symbol = search_query

stock = None

if search_query:
    with st.spinner("Searching Yahoo Finance..."):
        results = search_yahoo_finance(search_query)

    if results:
        stock_options = [r["display"] for r in results]
        selected_display = st.selectbox(
            f"Matching stocks ({len(results)} found):",
            options=stock_options,
            key="stock_select",
        )
        selected_index = stock_options.index(selected_display)
        stock = results[selected_index]["symbol"]
        st.info(f"✅ Selected: **{selected_display}**")
    else:
        st.info(f"No autocomplete matches found — trying `{search_query.upper()}` directly.")
        stock = search_query.upper()
else:
    st.info("👆 Search by company name/symbol or click a quick pick above to begin.")

if not stock:
    st.warning("⚠️ Please select or enter a stock symbol to continue")
    st.stop()

st.divider()

try:
    with st.spinner(f"Fetching historical data for {stock}..."):
        data = fetch_stock_data(stock)
except Exception as e:
    st.error(f"Failed to fetch data for `{stock}`: {e}")
    st.stop()

if data.empty:
    st.error(f"No historical data found for `{stock}`. Please check the symbol and try again.")
    st.stop()

st.subheader("Stock Data")
st.write(data)

if len(data) < MIN_DATA_POINTS:
    st.error(
        f"Insufficient data for predictions. This stock has only {len(data)} trading days, "
        f"but at least {MIN_DATA_POINTS} trading days are required."
    )
    st.info("Please try a different stock symbol with more historical data.")
    st.stop()

close_prices = data["Close"]
split_index = int(len(data) * TRAIN_RATIO)
train_closes = close_prices.iloc[:split_index].to_numpy(dtype=float)

with st.spinner(f"Training model on {stock} historical data..."):
    model = train_stock_model(stock, tuple(train_closes))

# Moving Average Charts
ma_50_days = close_prices.rolling(50).mean()
ma_100_days = close_prices.rolling(100).mean()
ma_200_days = close_prices.rolling(200).mean()

st.subheader("Price vs MA50")
fig1, ax1 = plt.subplots(figsize=(14, 9))
ax1.plot(ma_50_days, "r", label="MA 50 Days")
ax1.plot(close_prices, "g", label="Close Price")
ax1.set_xlabel("Time")
ax1.set_ylabel("Price")
ax1.legend()
st.pyplot(fig1)
plt.close(fig1)

st.subheader("Price vs MA50 vs MA100")
fig2, ax2 = plt.subplots(figsize=(14, 9))
ax2.plot(ma_50_days, "r", label="MA 50 Days")
ax2.plot(ma_100_days, "b", label="MA 100 Days")
ax2.plot(close_prices, "g", label="Close Price")
ax2.set_xlabel("Time")
ax2.set_ylabel("Price")
ax2.legend()
st.pyplot(fig2)
plt.close(fig2)

st.subheader("Price vs MA100 vs MA200")
if len(data) < 200:
    st.info("Note: MA200 requires at least 200 trading days of history; showing available data only.")
fig3, ax3 = plt.subplots(figsize=(14, 9))
ax3.plot(ma_100_days, "r", label="MA 100 Days")
ax3.plot(ma_200_days, "b", label="MA 200 Days")
ax3.plot(close_prices, "g", label="Close Price")
ax3.set_xlabel("Time")
ax3.set_ylabel("Price")
ax3.legend()
st.pyplot(fig3)
plt.close(fig3)

# Build features across the full series, then evaluate strictly on the test slice
all_closes = close_prices.to_numpy(dtype=float)
all_features = build_features_from_closes(all_closes)

# For test day t (split_index <= t < len), features at t-1 predict return from t-1 to t
x_test = all_features[split_index - 1 : -1]
prev_day_actual = all_closes[split_index - 1 : -1]
y_actual = all_closes[split_index:]

pred_returns = model.predict(x_test)
predict = prev_day_actual * (1.0 + pred_returns)

# Evaluation metrics vs. naive persistence baseline (tomorrow = today)
rmse = float(np.sqrt(mean_squared_error(y_actual, predict)))
mae = float(mean_absolute_error(y_actual, predict))
nonzero_mask = y_actual != 0
mape = float(np.mean(np.abs((y_actual[nonzero_mask] - predict[nonzero_mask]) / y_actual[nonzero_mask])) * 100)

naive_rmse = float(np.sqrt(mean_squared_error(y_actual, prev_day_actual)))
naive_mae = float(mean_absolute_error(y_actual, prev_day_actual))

actual_dir = np.sign(y_actual - prev_day_actual)
pred_dir = np.sign(predict - prev_day_actual)
dir_accuracy = float(np.mean(actual_dir == pred_dir) * 100)

# Recursive 30-business-day forecast using the stock's own recent window
rolling_window = list(all_closes[-LOOKBACK_WINDOW:])
future_predictions = []

for _ in range(FUTURE_DAYS):
    feat = build_features_from_closes(np.asarray(rolling_window, dtype=float))[-1:]
    next_ret = float(model.predict(feat)[0])
    next_price = rolling_window[-1] * (1.0 + next_ret)
    future_predictions.append(next_price)
    rolling_window.append(next_price)
    rolling_window = rolling_window[-LOOKBACK_WINDOW:]

future_predictions = np.asarray(future_predictions, dtype=float)

# Plain-English 30-day outlook
current_price = float(all_closes[-1])
forecast_end_price = float(future_predictions[-1])
forecast_pct = ((forecast_end_price - current_price) / current_price) * 100.0
outlook_word = "Upward" if forecast_pct >= 0 else "Downward"

st.subheader(f"30-Day Outlook for {stock}: {outlook_word} ({forecast_pct:+.2f}%)")
o1, o2, o3 = st.columns(3)
o1.metric("Latest Close", f"{current_price:,.2f}")
o2.metric("30-Day Forecast", f"{forecast_end_price:,.2f}", delta=f"{forecast_pct:+.2f}%")
o3.metric("Model Trained On", f"{len(train_closes)} days of {stock}")

st.subheader("Test Set Evaluation (vs. Naive Baseline)")
m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "RMSE",
    f"{rmse:,.2f}",
    delta=f"{rmse - naive_rmse:+.2f} vs naive",
    delta_color="inverse",
    help="Root Mean Squared Error in price units (penalizes large misses; lower is better).",
)
m2.metric(
    "MAE",
    f"{mae:,.2f}",
    delta=f"{mae - naive_mae:+.2f} vs naive",
    delta_color="inverse",
    help="Mean Absolute Error: average error per day in price units (lower is better).",
)
m3.metric(
    "MAPE",
    f"{mape:.2f}%",
    help="Mean Absolute Percentage Error: average % difference from actual price (lower is better).",
)
m4.metric(
    "Directional Accuracy",
    f"{dir_accuracy:.1f}%",
    help="How often the model correctly predicted whether the price went up or down.",
)

st.subheader("Original Price vs Predicted Price (Next 30 Trading Days)")
test_dates = data.index[split_index:]
last_date = data.index[-1]
future_dates = pd.date_range(
    start=last_date + pd.offsets.BDay(1),
    periods=FUTURE_DAYS,
    freq="B",
)

fig4, ax4 = plt.subplots(figsize=(14, 9))
ax4.plot(test_dates, y_actual, "g", label="Actual Price", linewidth=2)
ax4.plot(test_dates, predict, "r", label="Past Model Fit", linewidth=1.8, alpha=0.85)
ax4.plot(
    np.concatenate([[last_date], future_dates]),
    np.concatenate([[current_price], future_predictions]),
    color="tab:blue",
    linestyle="--",
    linewidth=2.2,
    label="30-Day Forecast",
)
ax4.axvline(x=last_date, color="gray", linestyle="--", linewidth=1, label="Current Date")
ax4.set_xlabel("Date", fontsize=12)
ax4.set_ylabel("Price", fontsize=12)
ax4.set_title(f"{stock} - Stock Price Prediction", fontsize=14, fontweight="bold")
ax4.legend(fontsize=11)
plt.xticks(rotation=45)
ax4.grid(True, alpha=0.3)
ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:,.0f}"))
fig4.tight_layout()
st.pyplot(fig4)
plt.close(fig4)

st.caption(
    f"Model trained on-demand using {stock}'s own historical returns (80% train / 20% test). "
    "Predictions are for educational purposes only and not financial advice."
)
