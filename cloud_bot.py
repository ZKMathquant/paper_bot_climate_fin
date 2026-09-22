# ============================================================================
# CLOUD CLIMATE TRADER BOT (autonomous cloud worker)
# STRATEGY_CONFIG / ASSET_MAP / generate_signal() below were copied verbatim
# from the backtested Colab session via inspect.getsource() — do not
# hand-edit; change parameters in the notebook and redeploy instead.
# ============================================================================
import os
import time
from datetime import datetime, timedelta
import pytz
import requests
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

API_KEY = os.getenv('ALPACA_API_KEY')
API_SECRET = os.getenv('ALPACA_SECRET_KEY')
client = TradingClient(API_KEY, API_SECRET, paper=True)  # paper trading only
forecast_url = "https://api.open-meteo.com/v1/forecast"

STRATEGY_CONFIG = {'window': 15, 'threshold': 1.0, 'qty': 5}
ASSET_MAP = {'US_AGRICULTURE': {'ticker': 'WEAT', 'lat': 41.8781, 'lon': -87.6298, 'name': 'Chicago (Wheat Belt)'}, 'US_ENERGY': {'ticker': 'UNG', 'lat': 29.7604, 'lon': -95.3698, 'name': 'Houston (Energy/Gas Hub)'}}

def generate_signal(temp_series, window=STRATEGY_CONFIG['window'], threshold=STRATEGY_CONFIG['threshold']):
    """
    Rolling z-score weather anomaly signal.

    temp_series: pandas Series of daily max temperature, DatetimeIndex.
    Returns (z_scores, signal) where signal is +1 (long / cold-demand),
    -1 (short / heat-stress), or 0 (hold) for every timestamp.

    This function is reused, unmodified, by the backtester below, the
    interactive live session, and the code shipped to the cloud worker —
    it is copied into cloud_bot.py via inspect.getsource() at deploy time,
    so the deployed code is byte-identical to what you backtested.
    """
    rolling_mean = temp_series.rolling(window).mean()
    rolling_std = temp_series.rolling(window).std()
    z = (temp_series - rolling_mean) / (rolling_std + 1e-8)
    signal = pd.Series(0, index=temp_series.index)
    signal[z > threshold] = -1
    signal[z < -threshold] = 1
    return z, signal


def fetch_latest_weather(lat, lon):
    end_date = datetime.now(pytz.UTC).date()
    start_date = end_date - timedelta(days=max(STRATEGY_CONFIG['window'] * 2, 30))
    params = {'latitude': lat, 'longitude': lon, 'start_date': start_date.isoformat(),
              'end_date': end_date.isoformat(), 'daily': ['temperature_2m_max'], 'timezone': 'auto'}
    try:
        response = requests.get(forecast_url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return pd.Series(data['daily']['temperature_2m_max'],
                              index=pd.to_datetime(data['daily']['time']), name='temp_max')
    except Exception as e:
        print(f"Weather error: {e}")
    return None

def run_trading_window():
    print(f"Cloud trading window started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}")
    end_time = time.time() + (5.5 * 3600)
    # Temperature data is daily-resolution, so scanning every 15 min bought
    # nothing beyond load on the free weather API. Scan hourly instead; the
    # last_signal_day guard below still stops duplicate same-day orders.
    scan_interval = 3600
    last_signal_day = {}

    while time.time() < end_time:
        print(f"\n--- [Scan: {datetime.now().strftime('%H:%M:%S')}] ---")
        try:
            positions = {p.symbol for p in client.get_all_positions()}
        except Exception:
            positions = set()

        for sector, info in ASSET_MAP.items():
            ticker = info['ticker']
            temp_series = fetch_latest_weather(info['lat'], info['lon'])
            if temp_series is None or temp_series.empty:
                continue
            z_scores, signal = generate_signal(temp_series)
            latest_day = temp_series.index[-1]
            z, sig = z_scores.iloc[-1], signal.iloc[-1]
            print(f"  [{info['name']}] Temp: {temp_series.iloc[-1]}C | Z-Score: {z:.2f}")

            if ticker in positions or last_signal_day.get(ticker) == latest_day:
                continue

            if sig == -1:
                client.submit_order(MarketOrderRequest(symbol=ticker, qty=STRATEGY_CONFIG['qty'], side=OrderSide.SELL, time_in_force=TimeInForce.DAY))
                print(f"  [ORDER] Shorted {ticker} (heat stress)")
                last_signal_day[ticker] = latest_day
            elif sig == 1:
                client.submit_order(MarketOrderRequest(symbol=ticker, qty=STRATEGY_CONFIG['qty'], side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
                print(f"  [ORDER] Bought {ticker} (cold demand)")
                last_signal_day[ticker] = latest_day

        time.sleep(min(scan_interval, max(end_time - time.time(), 0)) or 1)

    print("Window ending. Flattening portfolio...")
    client.close_all_positions(cancel_orders=True)
    print("Portfolio flattened. Cloud worker shutting down cleanly.")

if __name__ == "__main__":
    run_trading_window()
