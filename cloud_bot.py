# ============================================================================
# CLOUD MULTI-ASSET CLIMATE TRADER (autonomous cloud worker)
# Everything below STRATEGY_CONFIG was copied verbatim from the backtested/
# Granger-validated Colab session via inspect.getsource() — do not
# hand-edit; change the notebook and redeploy instead.
# ============================================================================
import os
import time
import json as _json
from datetime import datetime, timedelta
from pathlib import Path
import pickle
import pytz
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from statsmodels.tsa.stattools import coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOptionContractsRequest, OptionLegRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, ContractType

API_KEY = os.getenv('ALPACA_API_KEY')
API_SECRET = os.getenv('ALPACA_SECRET_KEY')
client = TradingClient(API_KEY, API_SECRET, paper=True)  # paper trading only
DISCORD_WEBHOOK_URL = os.getenv('DISCORD_WEBHOOK_URL', '').strip()

def notify_discord(message):
    # Optional. If no webhook secret is set this is a silent no-op — the
    # bot still runs and logs to the Actions console either way.
    if not DISCORD_WEBHOOK_URL:
        return
    try:
        requests.post(DISCORD_WEBHOOK_URL, json={'content': message[:1900]}, timeout=10)
    except Exception as e:
        print(f"  [DISCORD NOTIFY FAILED] {e}")

STRATEGY_CONFIG = {'window': 15, 'threshold': 1.0, 'qty': 5, 'allow_short': False}
EXPANDED_UNIVERSE = {'WEAT': {'asset_class': 'agriculture', 'lat': 41.8781, 'lon': -87.6298, 'weather_hub': 'Chicago (Wheat Belt)', 'causal_story': 'Heat stress at flowering hurts wheat yield -> tighter supply -> price up on heat', 'hedge_role': None, 'options_eligible': False}, 'CORN': {'asset_class': 'agriculture', 'lat': 41.5868, 'lon': -93.625, 'weather_hub': 'Des Moines (Corn Belt)', 'causal_story': 'Heat/drought stress during pollination hurts corn yield -> tighter supply -> price up on heat', 'hedge_role': None, 'options_eligible': False}, 'SOYB': {'asset_class': 'agriculture', 'lat': 40.6331, 'lon': -89.3985, 'weather_hub': 'Illinois (Soy Belt)', 'causal_story': 'Heat/drought during pod-fill hurts soybean yield -> tighter supply -> price up on heat', 'hedge_role': None, 'options_eligible': False}, 'UNG': {'asset_class': 'energy', 'lat': 29.7604, 'lon': -95.3698, 'weather_hub': 'Houston (Energy/Gas Hub)', 'causal_story': 'Heat -> AC load -> power-gen gas demand up -> price up on heat (opposite mechanism to ag)', 'hedge_role': 'directional + hedge leg', 'options_eligible': True}, 'USO': {'asset_class': 'energy', 'lat': 29.7604, 'lon': -95.3698, 'weather_hub': 'Houston (Energy/Gas Hub)', 'causal_story': 'Correlated energy-complex exposure; also used as UNG hedge leg in stat-arb pair', 'hedge_role': 'directional + hedge leg', 'options_eligible': True}, 'XLU': {'asset_class': 'utilities', 'lat': 39.8283, 'lon': -98.5795, 'weather_hub': 'CONUS grid-load proxy', 'causal_story': 'Extreme heat/cold -> grid load up -> utility revenue/earnings tailwind -> price up on anomaly either direction', 'hedge_role': 'directional + hedge leg', 'options_eligible': True}, 'JETS': {'asset_class': 'airlines', 'lat': 41.9742, 'lon': -87.9073, 'weather_hub': "O'Hare (Weather-Delay Chokepoint)", 'causal_story': 'Extreme weather -> delays/cancellations + fuel-cost volatility -> price down on anomaly either direction', 'hedge_role': None, 'options_eligible': False}, 'SPY': {'asset_class': 'hedge_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'No weather signal — pure market-beta hedge vehicle for the DeltaHedgedPortfolioHedger', 'hedge_role': 'primary market-beta hedge', 'options_eligible': True}, 'QQQ': {'asset_class': 'hedge_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'No weather signal — secondary beta-hedge vehicle / cross-check against SPY hedge sizing', 'hedge_role': 'secondary market-beta hedge', 'options_eligible': True}}
DIRECTION_MAP = {'WEAT': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 264}, 'CORN': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 264}, 'SOYB': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 264}, 'UNG': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 264}, 'USO': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 264}, 'XLU': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 264}, 'JETS': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 264}}
CANDIDATE_PAIRS = [('WEAT', 'CORN'), ('CORN', 'SOYB'), ('UNG', 'USO')]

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


class WeatherDerivativePricingEngine:
    """Prices CDD, HDD, Precipitation Futures, and Weather Options using Burn Analysis & Index Simulation."""

    def __init__(self, base_temp=18.33):  # 65 Fahrenheit standard
        self.base_temp = base_temp

    def calculate_hdd_cdd(self, daily_temps):
        """Calculate Heating Degree Days (HDD) and Cooling Degree Days (CDD)."""
        cdd = np.maximum(0, daily_temps - self.base_temp)
        hdd = np.maximum(0, self.base_temp - daily_temps)
        return hdd, cdd

    def burn_analysis_pricing(self, historical_indices, strike, payout_per_unit=1000, option_type='call', tick_size=10):
        """Pricing via historical burn analysis (actuarial fair value)."""
        payoffs = []
        for idx_val in historical_indices:
            if option_type == 'call':
                payoff = max(0, idx_val - strike) * payout_per_unit
            else:
                payoff = max(0, strike - idx_val) * payout_per_unit
            payoffs.append(payoff)
        fair_premium = np.mean(payoffs)
        std_error = np.std(payoffs) / np.sqrt(len(payoffs))
        return {
            'fair_premium': fair_premium,
            'std_error': std_error,
            'max_payout': max(payoffs),
            'probability_of_exercise': np.mean([1 if p > 0 else 0 for p in payoffs])
        }

    def black76_weather_option(self, F, K, T, r, sigma, option_type='call'):
        """Black-76 model for weather-indexed options."""
        from scipy.stats import norm
        if T <= 0 or sigma <= 0:
            return max(0, (F - K) if option_type == 'call' else (K - F))
        d1 = (np.log(F / K) + (0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        if option_type == 'call':
            price = np.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d2))
        else:
            price = np.exp(-r * T) * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
        return price

class ClimatePortfolioHedger:
    """Multi-asset portfolio construction with geographical weather hedging constraints."""

    def __init__(self, risk_free_rate=0.04):
        self.rf = risk_free_rate

    def optimize_hedged_portfolio(self, returns_df, weather_beta_vector):
        """Mean-variance portfolio optimization incorporating weather beta hedging."""
        n_assets = returns_df.shape[1]
        mu = returns_df.mean().values * 252
        cov = returns_df.cov().values * 252

        def objective(weights):
            portfolio_return = np.dot(weights, mu)
            portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov, weights)))
            # Penalty for weather exposure misalignment
            weather_exposure_penalty = (np.dot(weights, weather_beta_vector)) ** 2
            sharpe = (portfolio_return - self.rf) / (portfolio_vol + 1e-8)
            return -sharpe + 5.0 * weather_exposure_penalty

        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
        bounds = tuple((0.0, 1.0) for _ in range(n_assets))
        init_weights = np.array([1.0 / n_assets] * n_assets)

        res = minimize(objective, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
        return res.x if res.success else init_weights

class OptionsAwarePricingEngine(WeatherDerivativePricingEngine):
    """Adds standard equity-option Black-Scholes delta on top of the existing
    weather-derivative Black-76 pricer. Kept as a subclass so the original
    weather-derivative pricing (HDD/CDD, burn analysis) is untouched."""

    def black_scholes_delta(self, S, K, T, r, sigma, option_type='call'):
        if T <= 0 or sigma <= 0:
            return 1.0 if (option_type == 'call' and S > K) else (
                   -1.0 if (option_type == 'put' and S < K) else 0.0)
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        return _norm.cdf(d1) if option_type == 'call' else _norm.cdf(d1) - 1.0

class DeltaHedgedPortfolioHedger(ClimatePortfolioHedger):
    def __init__(self, risk_free_rate=0.04, max_net_delta_pct=0.15):
        super().__init__(risk_free_rate)
        # Net portfolio delta (as a fraction of gross exposure) allowed
        # before the hedge layer must act. 15% is a starting point, not a
        # law of physics — tune this once live P&L exists to check against.
        self.max_net_delta_pct = max_net_delta_pct

    def compute_market_beta(self, returns_df, spy_returns):
        """OLS beta of each asset's returns against SPY. Assets with no
        listed weather relationship (SPY/QQQ themselves) are excluded from
        the input by the caller."""
        betas = {}
        common = returns_df.index.intersection(spy_returns.index)
        spy = spy_returns.loc[common]
        for col in returns_df.columns:
            asset = returns_df.loc[common, col].dropna()
            c2 = asset.index.intersection(spy.index)
            if len(c2) < 30:
                betas[col] = np.nan
                continue
            X = add_constant(spy.loc[c2])
            betas[col] = OLS(asset.loc[c2], X).fit().params.iloc[1]
        return betas

    def net_delta_exposure(self, equity_positions, option_positions):
        """equity_positions: {ticker: shares (signed)}.
        option_positions: {ticker: [{'qty': signed contracts, 'delta': per-
        contract delta, 'multiplier': 100}, ...]}.
        Returns net delta-equivalent shares per ticker — this is what
        'hedged' actually has to be measured in once options exist."""
        net = {t: float(shares) for t, shares in equity_positions.items()}
        for t, legs in option_positions.items():
            option_delta_shares = sum(leg['qty'] * leg['delta'] * leg.get('multiplier', 100)
                                       for leg in legs)
            net[t] = net.get(t, 0.0) + option_delta_shares
        return net

    def suggest_hedge_size(self, net_delta_by_ticker, prices, portfolio_value,
                            hedge_ticker='SPY', hedge_delta=1.0):
        """Aggregate net delta-equivalent DOLLAR exposure across the book,
        convert to a suggested hedge_ticker put quantity (delta ~ -1 per
        share-equivalent for a protective put) to bring net exposure back
        under max_net_delta_pct of portfolio value.
        Returns 0 if already within tolerance — this must not manufacture
        hedge trades that aren't needed just to look 'active'."""
        gross_dollar_delta = sum(net_delta_by_ticker.get(t, 0.0) * prices.get(t, 0.0)
                                  for t in net_delta_by_ticker)
        limit = self.max_net_delta_pct * portfolio_value
        if abs(gross_dollar_delta) <= limit:
            return {'action': 'none', 'reason': f'net delta ${gross_dollar_delta:,.0f} within '
                    f'{self.max_net_delta_pct:.0%} limit (${limit:,.0f})'}
        excess = abs(gross_dollar_delta) - limit
        hedge_price = prices.get(hedge_ticker, 0.0)
        if hedge_price <= 0:
            return {'action': 'none', 'reason': f'no price for hedge instrument {hedge_ticker}'}
        # Direction: net long delta -> buy puts (negative delta) to offset;
        # net short delta -> buy calls (positive delta) to offset.
        option_type = 'put' if gross_dollar_delta > 0 else 'call'
        contracts_needed = int(np.ceil(excess / (hedge_price * abs(hedge_delta) * 100)))
        return {
            'action': 'hedge',
            'instrument': hedge_ticker,
            'option_type': option_type,
            'contracts': contracts_needed,
            'excess_dollar_delta': round(excess, 2),
            'reason': f'net delta ${gross_dollar_delta:,.0f} exceeds {self.max_net_delta_pct:.0%} '
                      f'limit (${limit:,.0f}) by ${excess:,.0f}',
        }

class CommodityMarketDataCollector:
    """Fetches commodity futures and financial data via yfinance."""

    def __init__(self, cache_dir="./data"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.commodities = {
            'ZW=F': 'Wheat Futures',
            'ZC=F': 'Corn Futures',
            'ZS=F': 'Soybean Futures',
            'CL=F': 'WTI Crude Oil',
            'NG=F': 'Natural Gas',
            'GC=F': 'Gold',
            '^GSPC': 'S&P 500',
            '^VIX': 'Volatility Index'
        }

    def fetch_commodity_data(self, ticker, start_date, end_date):
        cache_path = self.cache_dir / f"{ticker.replace('=', '_').replace('.', '_')}.pkl"
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    cached = pickle.load(f)
                    if cached['end_date'] == end_date:
                        return cached['df']
            except:
                pass
        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False, interval='1d')
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty:
                return None
            df['returns'] = df['Close'].pct_change()
            df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
            df['volatility_30'] = df['returns'].rolling(30).std()
            with open(cache_path, 'wb') as f:
                pickle.dump({'df': df, 'ticker': ticker, 'end_date': end_date}, f)
            print(f"  ✓ Loaded {ticker}: {len(df)} records")
            return df
        except Exception as e:
            print(f"  ✗ Error {ticker}: {e}")
            return None

    def get_all_commodity_data(self, days_back=365):
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days_back)
        all_data = {}
        for ticker, name in self.commodities.items():
            df = self.fetch_commodity_data(ticker, start_date, end_date)
            if df is not None:
                all_data[ticker] = {'name': name, 'data': df, 'returns': df['returns'].dropna()}
        return all_data

class StatArbPairsEngine:
    def __init__(self, significance=0.05):
        self.significance = significance

    def test_pair(self, price_a, price_b):
        """Engle-Granger cointegration test. Returns None if not cointegrated —
        caller must NOT trade a pair that fails this, no fallback to 'trade
        anyway with lower confidence'."""
        common = price_a.index.intersection(price_b.index)
        a, b = price_a.loc[common].dropna(), price_b.loc[common].dropna()
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        if len(a) < 60:
            return None
        score, p_value, _ = coint(a, b)
        if p_value >= self.significance:
            return None
        hedge_ratio = OLS(a, add_constant(b)).fit().params.iloc[1]
        return {'p_value': p_value, 'hedge_ratio': hedge_ratio}

    def spread_signal(self, price_a, price_b, hedge_ratio, window=30):
        """Z-score of the cointegrated spread. Positive z: A rich vs B ->
        short A / long B. Negative z: A cheap vs B -> long A / short B."""
        common = price_a.index.intersection(price_b.index)
        spread = price_a.loc[common] - hedge_ratio * price_b.loc[common]
        z = (spread - spread.rolling(window, min_periods=10).mean()) / \
            (spread.rolling(window, min_periods=10).std() + 1e-8)
        signal_a = np.clip(-z / 2.0, -1, 1)   # A's stat-arb component
        signal_b = np.clip(z * hedge_ratio / 2.0, -1, 1)  # B's, scaled by hedge ratio
        return signal_a, signal_b

def build_stat_arb_signals(price_data, pairs=CANDIDATE_PAIRS, engine=None):
    """price_data: dict ticker -> Close price Series. Returns dict ticker ->
    combined stat-arb Series (tickers in multiple pairs get their signals
    averaged; tickers in no cointegrated pair get an all-zero series)."""
    engine = engine or StatArbPairsEngine()
    per_ticker_signals = {}
    for a, b in pairs:
        if a not in price_data or b not in price_data:
            print(f"  ⚠ Skipping pair ({a},{b}): price data missing for one leg")
            continue
        result = engine.test_pair(price_data[a], price_data[b])
        if result is None:
            print(f"  - ({a},{b}): not cointegrated at 5% — pair dropped, no signal")
            continue
        print(f"  ✓ ({a},{b}) cointegrated: p={result['p_value']:.4f}, hedge_ratio={result['hedge_ratio']:.3f}")
        sig_a, sig_b = engine.spread_signal(price_data[a], price_data[b], result['hedge_ratio'])
        per_ticker_signals.setdefault(a, []).append(sig_a)
        per_ticker_signals.setdefault(b, []).append(sig_b)

    combined = {}
    for ticker in price_data:
        if ticker in per_ticker_signals:
            combined[ticker] = pd.concat(per_ticker_signals[ticker], axis=1).mean(axis=1)
        else:
            combined[ticker] = pd.Series(0.0, index=price_data[ticker].index)
    return combined


class MultiSignalEngine:
    def __init__(self, derivative_pricing_engine, anomaly_predictor):
        self.pricing_engine = derivative_pricing_engine
        self.predictor = anomaly_predictor

    def weather_component(self, daily_temp_max, direction_sign, window=15, threshold=1.0):
        """Direction-corrected version of the original generate_signal().
        direction_sign of 0 (no validated relationship) returns an all-zero
        series — a ticker with no confirmed causal link does not get a
        weather bet, full stop."""
        if direction_sign == 0:
            return pd.Series(0.0, index=daily_temp_max.index)
        z, _ = generate_signal(daily_temp_max, window=window, threshold=threshold)
        # original generate_signal encodes hot=-1/cold=+1 (the WEAT/UNG-shared
        # rule). direction_sign flips that per-ticker based on the measured
        # relationship instead of assuming it.
        raw_signal = np.clip(-z / max(threshold, 1e-8), -1, 1)  # continuous, not just +-1/0
        return raw_signal * direction_sign

    def derivative_deviation_component(self, daily_temp_max, base_temp=18.33, window=90):
        """Rolling HDD/CDD anomaly vs its own trailing fair-value average —
        captures degree-day nonlinearity (CDD/HDD floor at 0) that a plain
        temperature z-score misses entirely."""
        hdd, cdd = self.pricing_engine.calculate_hdd_cdd(daily_temp_max)
        degree_day_index = cdd - hdd  # net cooling-minus-heating exposure, signed
        rolling_mean = degree_day_index.rolling(window, min_periods=20).mean()
        rolling_std = degree_day_index.rolling(window, min_periods=20).std()
        z = (degree_day_index - rolling_mean) / (rolling_std + 1e-8)
        return np.clip(z / 2.0, -1, 1)  # scaled to roughly [-1, 1]

    def nowcast_surprise_component(self, hourly_df, train_frac=0.8):
        """One-time fit per call (re-fit monthly by the caller in walk-forward
        loops, not daily — refitting an XGBoost model every day is compute
        for no benefit and invites overfitting to daily noise).
        Returns a full-length series; pre-train-cutoff values are 0 (no
        surprise signal available yet, not silently backfilled)."""
        daily = hourly_df.resample('D').agg({
            'temperature_2m': 'max', 'humidity': 'mean', 'wind_speed': 'mean',
            'pressure': 'mean', 'radiation': 'mean',
        }).dropna()
        if len(daily) < 60:
            return pd.Series(0.0, index=hourly_df.index.normalize().unique())

        result = self.predictor.fit_predict_temperature(daily, target_col='temperature_2m')
        surprise = pd.Series(0.0, index=daily.index)
        if result is not None:
            split = int(len(daily) * train_frac)
            test_idx = daily.index[split:]
            diff = (result['actuals'].values - result['predictions'])
            rmse = max(result['rmse'], 1e-6)
            surprise.loc[test_idx] = np.clip(diff / (2 * rmse), -1, 1)
        return surprise

    def combine(self, ticker, direction_info, weather_comp, deriv_comp, nowcast_comp, stat_arb_comp=None,
                weights=None):
        """Confidence-weighted sum. Default weights favor the validated
        weather relationship when confidence is high, and lean on
        derivative/stat-arb components when it isn't."""
        conf = direction_info['confidence'] if direction_info else 0.0
        if weights is None:
            weights = {
                'weather': 0.40 * conf,
                'derivative': 0.20,
                'nowcast': 0.15 * conf,
                'stat_arb': 0.25,
            }
        components = pd.DataFrame({'weather': weather_comp, 'derivative': deriv_comp,
                                    'nowcast': nowcast_comp}).fillna(0.0)
        if stat_arb_comp is not None:
            components['stat_arb'] = stat_arb_comp.reindex(components.index).fillna(0.0)
        else:
            components['stat_arb'] = 0.0
            weights = {**weights, 'stat_arb': 0.0}

        total_w = sum(weights.values()) or 1.0
        combined = sum(components[k] * w for k, w in weights.items()) / total_w
        attribution = {k: (components[k] * w / total_w) for k, w in weights.items()}
        return np.clip(combined, -1, 1), attribution

def probe_options_api_surface():
    """Fails loud and early if the installed alpaca-py doesn't match what
    this cell assumes, instead of discovering it mid-session."""
    required = {
        'alpaca.trading.requests': ['GetOptionContractsRequest', 'OptionLegRequest', 'MarketOrderRequest'],
        'alpaca.trading.enums': ['OrderClass', 'ContractType'],
    }
    import alpaca.trading.requests as _req, alpaca.trading.enums as _enums
    missing = []
    for name in required['alpaca.trading.requests']:
        if not hasattr(_req, name):
            missing.append(f'alpaca.trading.requests.{name}')
    for name in required['alpaca.trading.enums']:
        if not hasattr(_enums, name):
            missing.append(f'alpaca.trading.enums.{name}')
    if missing:
        print(f"⚠ Options API surface mismatch — missing: {missing}")
        print("  Options hedge orders will be SKIPPED (logged, not silently dropped) until this is fixed.")
        return False
    print("✓ Options API surface verified against installed alpaca-py — options orders enabled.")
    return True


class IntradayClimateTrader:
    def __init__(self, trading_client):
        self.client = trading_client
        self.forecast_url = "https://api.open-meteo.com/v1/forecast"

    def fetch_latest_weather(self, lat, lon):
        end_date = datetime.now(pytz.UTC).date()
        start_date = end_date - timedelta(days=max(STRATEGY_CONFIG['window'] * 2, 30))
        params = {
            'latitude': lat, 'longitude': lon,
            'start_date': start_date.isoformat(), 'end_date': end_date.isoformat(),
            'daily': ['temperature_2m_max'], 'timezone': 'auto'
        }
        try:
            response = requests.get(self.forecast_url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                return pd.Series(data['daily']['temperature_2m_max'],
                                  index=pd.to_datetime(data['daily']['time']), name='temp_max')
        except Exception as e:
            print(f"  ✗ Weather fetch error: {e}")
        return None

    def evaluate_and_trade(self):
        print(f"\n--- [Scan Time: {datetime.now().strftime('%H:%M:%S')}] Running Climate Model Scan ---")
        for sector, info in ASSET_MAP.items():
            temp_series = self.fetch_latest_weather(info['lat'], info['lon'])
            if temp_series is None or temp_series.empty:
                continue
            z_scores, signal = generate_signal(temp_series)
            z, sig = z_scores.iloc[-1], signal.iloc[-1]
            print(f"  [{info['name']}] Temp: {temp_series.iloc[-1]}°C | Z-Score: {z:.2f}")
            if sig == -1:
                self._place_order(info['ticker'], OrderSide.SELL, "Heat Stress / Short Signal")
            elif sig == 1:
                self._place_order(info['ticker'], OrderSide.BUY, "Cold Demand / Long Signal")
            else:
                print(f"  - {info['ticker']}: Normal conditions (HOLD)")

    def _place_order(self, ticker, side, reason):
        try:
            order_data = MarketOrderRequest(symbol=ticker, qty=STRATEGY_CONFIG['qty'], side=side, time_in_force=TimeInForce.DAY)
            self.client.submit_order(order_data=order_data)
            print(f"  ✓ [ORDER PLACED] {side.value} {STRATEGY_CONFIG['qty']} shares of {ticker} | Reason: {reason}")
        except Exception as e:
            print(f"  ✗ Order failed for {ticker}: {e}")

    def flatten_portfolio(self):
        print("\n" + "="*60)
        print("SESSION ENDED: FLATTENING PORTFOLIO")
        print("="*60)
        try:
            self.client.close_all_positions(cancel_orders=True)
            print("  ✓ All positions closed and pending orders canceled.")
            account = self.client.get_account()
            print(f"  Final Cash Balance:   ${float(account.cash):,.2f}")
            print(f"  Final Portfolio Value:${float(account.portfolio_value):,.2f}")
        except Exception as e:
            print(f"  ✗ Error during cleanup: {e}")

class MultiAssetClimateTrader(IntradayClimateTrader):
    def __init__(self, trading_client, signal_engine, hedger, direction_map,
                 stat_arb_signals=None, max_qty_per_trade=10):
        super().__init__(trading_client)
        self.signal_engine = signal_engine
        self.hedger = hedger
        self.direction_map = direction_map
        self.stat_arb_signals = stat_arb_signals or {}
        self.max_qty_per_trade = max_qty_per_trade
        self.trade_log = []  # every trade, tagged with which signal(s) fired

    def compute_live_score(self, ticker, info):
        """Scalar combined score for right now — same MultiSignalEngine
        logic as the backtest, so a live reading means what it meant there."""
        direction_info = self.direction_map.get(ticker)
        if info['lat'] is None or direction_info is None:
            weather_val = deriv_val = nowcast_val = 0.0
        else:
            temp_series = self.fetch_latest_weather(info['lat'], info['lon'])
            if temp_series is None or temp_series.empty:
                return None, {}
            weather_comp = self.signal_engine.weather_component(temp_series, direction_info['direction_sign'])
            deriv_comp = self.signal_engine.derivative_deviation_component(temp_series)
            weather_val = float(weather_comp.iloc[-1])
            deriv_val = float(deriv_comp.iloc[-1])
            nowcast_val = 0.0  # nowcast needs the full hourly feature set; refreshed
                                # on the walk-forward schedule elsewhere, not every scan

        stat_arb_series = self.stat_arb_signals.get(ticker)
        stat_arb_val = float(stat_arb_series.iloc[-1]) if stat_arb_series is not None and len(stat_arb_series) else 0.0

        conf = direction_info['confidence'] if direction_info else 0.0
        weights = {'weather': 0.40 * conf, 'derivative': 0.20, 'nowcast': 0.15 * conf, 'stat_arb': 0.25}
        total_w = sum(weights.values()) or 1.0
        score = (weather_val * weights['weather'] + deriv_val * weights['derivative'] +
                  nowcast_val * weights['nowcast'] + stat_arb_val * weights['stat_arb']) / total_w
        attribution = {'weather': weather_val, 'derivative': deriv_val,
                        'nowcast': nowcast_val, 'stat_arb': stat_arb_val}
        return float(np.clip(score, -1, 1)), attribution

    def evaluate_and_trade_multi_asset(self, score_threshold=0.3):
        print(f"\n--- [Scan: {datetime.now().strftime('%H:%M:%S')}] Multi-asset combined-signal scan ---")
        equity_positions = {}
        for ticker, info in EXPANDED_UNIVERSE.items():
            score, attribution = self.compute_live_score(ticker, info)
            if score is None:
                continue
            print(f"  [{ticker}] combined score: {score:+.3f} | {attribution}")
            if abs(score) < score_threshold:
                print(f"    - HOLD (below threshold {score_threshold})")
                continue
            qty = max(1, int(round(abs(score) * self.max_qty_per_trade)))
            side = OrderSide.BUY if score > 0 else OrderSide.SELL
            reason = f"combined_score={score:+.3f} attribution={attribution}"
            self._place_order(ticker, side, reason)
            self.trade_log.append({
                'time': datetime.now(), 'ticker': ticker, 'side': side.value,
                'qty': qty, 'score': score, **attribution,
            })
            equity_positions[ticker] = qty if side == OrderSide.BUY else -qty

        self._check_and_place_hedge(equity_positions)

    def _check_and_place_hedge(self, equity_positions):
        """Runs the DeltaHedgedPortfolioHedger and places a protective option
        order ONLY if net delta exceeds the configured limit. Never places a
        hedge trade just to demonstrate activity."""
        if not equity_positions:
            return
        try:
            account = self.client.get_account()
            portfolio_value = float(account.portfolio_value)
        except Exception as e:
            print(f"  ⚠ Could not fetch account value for hedge sizing: {e}")
            return

        prices = {}
        for t in list(equity_positions.keys()) + ['SPY']:
            try:
                latest = self.client.get_all_positions()
                prices[t] = next((float(p.current_price) for p in latest if p.symbol == t), None)
            except Exception:
                prices[t] = None
        prices = {k: v for k, v in prices.items() if v is not None}
        if 'SPY' not in prices:
            print("  ⚠ No SPY price available — skipping hedge check this scan")
            return

        net_delta = self.hedger.net_delta_exposure(equity_positions, option_positions={})
        hedge_decision = self.hedger.suggest_hedge_size(net_delta, prices, portfolio_value, hedge_ticker='SPY')
        print(f"  [HEDGE CHECK] {hedge_decision['reason']}")

        if hedge_decision['action'] != 'hedge' or not OPTIONS_API_AVAILABLE:
            if hedge_decision['action'] == 'hedge' and not OPTIONS_API_AVAILABLE:
                print("  ⚠ Hedge needed but options API unavailable this session — logged, not executed.")
            return

        self._place_options_hedge(hedge_decision)

    def _place_options_hedge(self, hedge_decision):
        """Buys a single protective option contract sized by hedge_decision.
        Deliberately single-leg (Level 2), not a spread — a spread caps both
        the cost AND the protection, and the point of a portfolio hedge is
        protection, not premium optimization. Multi-leg (Level 3, available
        on paper) is left for a deliberate future strategy choice, not
        defaulted into here."""
        try:
            contracts_request = GetOptionContractsRequest(
                underlying_symbols=[hedge_decision['instrument']],
                type=ContractType.PUT if hedge_decision['option_type'] == 'put' else ContractType.CALL,
                status='active',
                limit=5,
            )
            contracts = self.client.get_option_contracts(contracts_request)
            if not contracts or not getattr(contracts, 'option_contracts', None):
                print(f"  ✗ No option contracts found for {hedge_decision['instrument']}")
                return
            contract = contracts.option_contracts[0]  # nearest-dated, at/near-the-money from the query
            order_data = MarketOrderRequest(
                symbol=contract.symbol,
                qty=hedge_decision['contracts'],
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
            )
            self.client.submit_order(order_data=order_data)
            print(f"  ✓ [HEDGE PLACED] BUY {hedge_decision['contracts']}x {contract.symbol} "
                  f"({hedge_decision['option_type']}) | {hedge_decision['reason']}")
            self.trade_log.append({'time': datetime.now(), 'ticker': contract.symbol, 'side': 'hedge_buy',
                                    'qty': hedge_decision['contracts'], 'reason': hedge_decision['reason']})
        except Exception as e:
            print(f"  ✗ Options hedge order failed: {e}")

def build_live_stat_arb_signals(lookback_days=120):
    """Computed once at window start from fresh yfinance pulls, then held
    fixed for the run — not refetched every scan (see notes above the
    deploy cell that generated this file)."""
    collector = CommodityMarketDataCollector()
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=lookback_days)
    tickers = sorted({t for pair in CANDIDATE_PAIRS for t in pair})
    price_data = {}
    for t in tickers:
        df = collector.fetch_commodity_data(t, start_date, end_date)
        if df is not None and not df.empty:
            price_data[t] = df['Close']
    if not price_data:
        print("  ⚠ No price data for stat-arb pairs — stat-arb signals disabled this run")
        return {}
    return build_stat_arb_signals(price_data)

def report_and_notify(trader, label):
    """Rich per-scan status: account equity/cash/PnL vs session start, and
    every open position with its current unrealized P&L — this is what
    was missing from the raw Actions log before (orders happened, but the
    log never said what the resulting position/PnL picture looked like)."""
    try:
        account = client.get_account()
        equity = float(account.portfolio_value)
        cash = float(account.cash)
    except Exception as e:
        print(f"  ⚠ Could not fetch account: {e}")
        return
    pnl = equity - SESSION_START_EQUITY
    pnl_pct = (pnl / SESSION_START_EQUITY * 100) if SESSION_START_EQUITY else 0.0
    try:
        positions = client.get_all_positions()
    except Exception:
        positions = []
    pos_lines = [f"{p.symbol}: {p.qty} @ ${float(p.current_price):.2f} "
                 f"(unrealized ${float(p.unrealized_pl):+.2f})" for p in positions]

    print(f"  [{label}] Equity: ${equity:,.2f} | Cash: ${cash:,.2f} | "
          f"Session PnL: ${pnl:+,.2f} ({pnl_pct:+.2f}%)")
    for line in pos_lines:
        print(f"    - {line}")
    if not pos_lines:
        print("    - (flat, no open positions)")

    msg = (f"**{label}**\nEquity: ${equity:,.2f} | Cash: ${cash:,.2f} | "
           f"PnL: ${pnl:+,.2f} ({pnl_pct:+.2f}%)\n"
           + ("\n".join(pos_lines) if pos_lines else "(flat)"))
    notify_discord(msg)

def run_trading_window(hours=5.5, scan_interval_seconds=3600):
    print(f"Cloud trading window started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"Universe: {list(EXPANDED_UNIVERSE.keys())}")

    global SESSION_START_EQUITY
    try:
        SESSION_START_EQUITY = float(client.get_account().portfolio_value)
    except Exception:
        SESSION_START_EQUITY = 0.0

    stat_arb_signals = build_live_stat_arb_signals()

    pricing_engine = OptionsAwarePricingEngine()
    hedger = DeltaHedgedPortfolioHedger()
    trader = MultiAssetClimateTrader(
        client, MultiSignalEngine(pricing_engine, anomaly_predictor=None),
        hedger, DIRECTION_MAP, stat_arb_signals=stat_arb_signals,
    )

    notify_discord(f"🚀 **Trading window started** | Universe: {list(EXPANDED_UNIVERSE.keys())} "
                    f"| Starting equity: ${SESSION_START_EQUITY:,.2f}")

    end_time = time.time() + (hours * 3600)
    try:
        while time.time() < end_time:
            try:
                trader.evaluate_and_trade_multi_asset()
            except Exception as e:
                print(f"  [SCAN FAILED] {e} — continuing to next scan, not crashing the window.")
            report_and_notify(trader, f"Scan {datetime.now().strftime('%H:%M:%S')}")
            time.sleep(min(scan_interval_seconds, max(end_time - time.time(), 0)) or 1)
    finally:
        print("Window ending. Flattening portfolio...")
        try:
            client.close_all_positions(cancel_orders=True)
            print("Portfolio flattened. Cloud worker shutting down cleanly.")
        except Exception as e:
            print(f"  [FLATTEN FAILED] {e} -- check open positions manually in the Alpaca dashboard.")
        report_and_notify(trader, "Final (post-flatten)")
        notify_discord("🛑 **Trading window ended** — portfolio flattened.")

if __name__ == "__main__":
    run_trading_window()
