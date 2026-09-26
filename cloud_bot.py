# ============================================================================
# CLOUD MULTI-ASSET CLIMATE TRADER (autonomous cloud worker)
# Everything below STRATEGY_CONFIG was copied verbatim from the backtested/
# Granger-validated Colab session via inspect.getsource() — do not
# hand-edit; change the notebook and redeploy instead.
#
# Runs in one of two modes, chosen entirely by env vars at process start
# (same file, same code, either deployment target):
#   RUN_MODE unset / "window"  -> GitHub Actions: trades for WINDOW_HOURS,
#                                  flattens, exits (job would be killed at ~6h
#                                  regardless, so this is designed around that)
#   RUN_MODE="continuous"      -> GCP VM under systemd: runs until a graceful
#                                  SIGTERM (systemctl stop), only flattening then
# ============================================================================
import os
import re
import sys
import time
import threading
import urllib.parse
import json as _json
from datetime import datetime, timedelta, date
from pathlib import Path
import pickle
import pytz
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from scipy.stats import spearmanr
from statsmodels.tsa.stattools import coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOptionContractsRequest, OptionLegRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, ContractType, AssetStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest, OptionLatestQuoteRequest

API_KEY = os.getenv('ALPACA_API_KEY')
API_SECRET = os.getenv('ALPACA_SECRET_KEY')
client = TradingClient(API_KEY, API_SECRET, paper=True)  # paper trading only

STRATEGY_CONFIG = {'window': 15, 'threshold': 1.0, 'qty': 5, 'allow_short': False}
EXPANDED_UNIVERSE = {'WEAT': {'asset_class': 'agriculture', 'lat': 41.8781, 'lon': -87.6298, 'weather_hub': 'Chicago (Wheat Belt)', 'causal_story': 'Heat stress at flowering hurts wheat yield -> tighter supply -> price up on heat', 'hedge_role': None, 'options_eligible': False}, 'CORN': {'asset_class': 'agriculture', 'lat': 41.5868, 'lon': -93.625, 'weather_hub': 'Des Moines (Corn Belt)', 'causal_story': 'Heat/drought stress during pollination hurts corn yield -> tighter supply -> price up on heat', 'hedge_role': None, 'options_eligible': False}, 'SOYB': {'asset_class': 'agriculture', 'lat': 40.6331, 'lon': -89.3985, 'weather_hub': 'Illinois (Soy Belt)', 'causal_story': 'Heat/drought during pod-fill hurts soybean yield -> tighter supply -> price up on heat', 'hedge_role': None, 'options_eligible': False}, 'UNG': {'asset_class': 'energy', 'lat': 29.7604, 'lon': -95.3698, 'weather_hub': 'Houston (Energy/Gas Hub)', 'causal_story': 'Heat -> AC load -> power-gen gas demand up -> price up on heat (opposite mechanism to ag)', 'hedge_role': 'directional + hedge leg', 'options_eligible': True}, 'USO': {'asset_class': 'energy', 'lat': 29.7604, 'lon': -95.3698, 'weather_hub': 'Houston (Energy/Gas Hub)', 'causal_story': 'Correlated energy-complex exposure; also used as UNG hedge leg in stat-arb pair', 'hedge_role': 'directional + hedge leg', 'options_eligible': True}, 'XLU': {'asset_class': 'utilities', 'lat': 39.8283, 'lon': -98.5795, 'weather_hub': 'CONUS grid-load proxy', 'causal_story': 'Extreme heat/cold -> grid load up -> utility revenue/earnings tailwind -> price up on anomaly either direction', 'hedge_role': 'directional + hedge leg', 'options_eligible': True}, 'JETS': {'asset_class': 'airlines', 'lat': 41.9742, 'lon': -87.9073, 'weather_hub': "O'Hare (Weather-Delay Chokepoint)", 'causal_story': 'Extreme weather -> delays/cancellations + fuel-cost volatility -> price down on anomaly either direction', 'hedge_role': None, 'options_eligible': False}, 'SPY': {'asset_class': 'hedge_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'No weather signal — pure market-beta hedge vehicle for the DeltaHedgedPortfolioHedger', 'hedge_role': 'primary market-beta hedge', 'options_eligible': True}, 'QQQ': {'asset_class': 'hedge_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'No weather signal — secondary beta-hedge vehicle / cross-check against SPY hedge sizing', 'hedge_role': 'secondary market-beta hedge', 'options_eligible': True}, 'SH': {'asset_class': 'hedge_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': '-1x inverse S&P 500 ETF: a long-only way to hold negative market beta when the account cannot short and options are unavailable or too expensive', 'hedge_role': 'inverse-ETF beta hedge (no margin/options needed)', 'options_eligible': False}, 'DBA': {'asset_class': 'arb_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'Diversified ag-futures fund: WEAT/CORN/SOYB sit inside the same complex, so their spread to DBA is a stat-arb candidate with no weather claim attached', 'hedge_role': None, 'options_eligible': False}, 'XLE': {'asset_class': 'arb_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'Energy equities vs crude: the USO/XLE spread is a stat-arb candidate with no weather claim attached', 'hedge_role': None, 'options_eligible': True}}
DIRECTION_MAP = {'WEAT': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'CORN': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'SOYB': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'UNG': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'USO': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'XLU': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'JETS': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}}
CANDIDATE_PAIRS = [('WEAT', 'CORN'), ('CORN', 'SOYB'), ('WEAT', 'SOYB'), ('CORN', 'DBA'), ('UNG', 'USO'), ('USO', 'XLE'), ('JETS', 'USO')]
ARB_UNIVERSE = {'pairs': [('WEAT', 'CORN', 'substitute grains; shared weather exposure but different hubs'), ('CORN', 'SOYB', 'crop-rotation substitutes; shared Midwest input costs'), ('WEAT', 'SOYB', 'grains complex; competing acreage'), ('CORN', 'DBA', 'CORN is a constituent-type exposure of the DBA ag basket'), ('UNG', 'USO', 'energy-complex co-movement'), ('USO', 'XLE', 'crude vs energy equities'), ('JETS', 'USO', 'airlines vs fuel cost (expect a NEGATIVE hedge ratio)')], 'arb_only_tickers': ['DBA', 'XLE']}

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

class BetaNeutralHedger(DeltaHedgedPortfolioHedger):
    """Beta-adjusted hedging on top of the delta hedger. Three moves, all evaluated
    (and printed) every scan whether or not a trade results:

      1. SPY protective put   -- when the core book carries more net market beta
                                 than the tolerance. Needs options approval.
      2. SH inverse-ETF shares -- the same beta cut with plain shares: works on a
                                 cash account, needs no options, used when the put
                                 isn't available or fails its premium cap.
      3. SPY shares (long)    -- the mirror case: a net SHORT beta book (only
                                 possible once allow_short is on) is hedged by
                                 buying SPY.

    Exposure is beta-adjusted dollars, not raw share/delta counts: beta comes from
    trailing OLS vs SPY (shrunk 1/3 of the way to 1.0, the usual Vasicek-style
    adjustment, so a noisy 120-day estimate can't dominate). SH and SPY shares are
    the "hedge book"; everything else is the "core book". Once the core book is back
    inside tolerance, leftover SH/SPY shares are unwound so the hedge can't outlive
    the risk it covered."""
    HEDGE_SHARES = ('SH', 'SPY')

    def __init__(self, risk_free_rate=0.04, max_net_delta_pct=0.15, target_fraction=0.5,
                 beta_window=120, beta_shrink=0.33):
        super().__init__(risk_free_rate, max_net_delta_pct)
        self.target_fraction = target_fraction   # hedge back to this share of the limit, not just under it
        self.beta_window = beta_window
        self.beta_shrink = beta_shrink

    def estimate_betas(self, price_history, benchmark='SPY'):
        rets = {t: s.pct_change().dropna() for t, s in price_history.items() if s is not None and len(s) > 30}
        if benchmark not in rets:
            return {}
        core = pd.DataFrame({t: r for t, r in rets.items() if t != benchmark and t not in self.HEDGE_SHARES})
        raw = self.compute_market_beta(core.tail(self.beta_window), rets[benchmark].tail(self.beta_window))
        return {t: (1 - self.beta_shrink) * b + self.beta_shrink * 1.0 if np.isfinite(b) else 1.0
                for t, b in raw.items()}

    def beta_exposure(self, stock_pos, option_legs, prices, betas):
        """Returns (core_beta_dollars, hedge_book_beta_dollars)."""
        core = hedge = 0.0
        for t, shares in stock_pos.items():
            p = prices.get(t)
            if not p:
                continue
            if t == 'SH':
                hedge += shares * p * -1.0
            elif t == 'SPY':
                hedge += shares * p * 1.0
            else:
                core += shares * p * betas.get(t, 1.0)
        for und, legs in option_legs.items():
            p = prices.get(und)
            if not p:
                continue
            dollars = sum(l['qty'] * l['delta'] * l.get('multiplier', 100) for l in legs) * p
            if und == 'SPY':
                hedge += dollars
            else:
                core += dollars * betas.get(und, 1.0)
        return core, hedge

    def plan(self, core, hedge, portfolio_value, prices, put_delta=0.5, held_hedge_shares=None):
        """Decide what (if anything) to do. Returns a dict with 'action' in
        {'none','hedge','unwind'}; 'hedge' carries ordered 'candidates' the caller
        tries in turn: [('put', contracts), ('inverse_etf', shares)] or [('spy_shares', n)]."""
        limit = self.max_net_delta_pct * portfolio_value
        target = self.target_fraction * limit
        net = core + hedge
        summary = (f"core beta-adj ${core:,.0f} | hedge book ${hedge:,.0f} | net ${net:,.0f} "
                   f"| tolerance ±${limit:,.0f}")
        if abs(core) <= limit:
            if held_hedge_shares:
                return {'action': 'unwind', 'symbols': sorted(held_hedge_shares), 'reason': summary + ' — core back inside tolerance, unwinding hedge shares'}
            return {'action': 'none', 'reason': summary + ' — within tolerance'}
        if abs(net) <= limit:
            return {'action': 'none', 'reason': summary + ' — hedged within tolerance'}
        excess = abs(net) - target
        cands = []
        if net > 0:
            spy = prices.get('SPY')
            if spy:
                cands.append(('put', int(np.ceil(excess / (spy * 100 * put_delta)))))
            sh = prices.get('SH')
            if sh:
                cands.append(('inverse_etf', int(np.ceil(excess / sh))))
        else:
            spy = prices.get('SPY')
            if spy:
                cands.append(('spy_shares', int(np.ceil(excess / spy))))
        if not cands:
            return {'action': 'none', 'reason': summary + ' — needs a hedge but no hedge-instrument price available'}
        return {'action': 'hedge', 'candidates': cands, 'reason': summary + f' — reducing by ~${excess:,.0f}'}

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

class PriceSignalSuite:
    """Three price-only signal families. Every value at date t uses data up to
    and including t only (no lookahead), scaled to [-1, 1]."""
    FAMILIES = ('momentum', 'mean_rev', 'seasonal')

    def momentum(self, close, window=60):
        ret = close.pct_change(window)
        vol = close.pct_change().rolling(window).std() * np.sqrt(window)
        return np.clip(ret / (vol + 1e-8) / 2.0, -1, 1)          # 2-sigma move -> full scale

    def mean_reversion(self, close, window=10):
        z = (close - close.rolling(window).mean()) / (close.rolling(window).std() + 1e-8)
        return np.clip(-z / 2.5, -1, 1)                          # fade stretches

    def seasonality(self, close, min_years=4):
        """t-stat of this calendar month's return in PRIOR years only."""
        periods = close.index.to_period('M')
        monthly = close.groupby(periods).last().pct_change().dropna()
        vals = {}
        for p in periods.unique():
            prior = monthly[(monthly.index.month == p.month) & (monthly.index < p)]
            if len(prior) >= min_years and prior.std() > 0:
                t = prior.mean() / (prior.std() / np.sqrt(len(prior)))
                vals[p] = float(np.clip(t / 3.0, -1, 1))
            else:
                vals[p] = 0.0
        return pd.Series(periods, index=close.index).map(vals).astype(float)

    def compute_all(self, close):
        return {'momentum': self.momentum(close),
                'mean_rev': self.mean_reversion(close),
                'seasonal': self.seasonality(close)}

class SignalValidator:
    """Out-of-sample-style test of a price signal: rank correlation (IC) between
    the signal at t and the return from t to t+1, over the trailing window.
    A signal passes only if ALL hold:
      * IC > 0                      (predicts in its stated direction)
      * t-stat >= min_t             (deflated for autocorrelation shared by signal and returns)
      * IC > 0 in BOTH halves       (guards against one lucky stretch)
      * effective sample >= min_n_eff
    Multiple testing: ~20 (ticker, family) tests per run. At min_t=2.0 the t-test alone
    passes ~2% of pure-noise tests one-sided; the split-half rule cuts that further, but
    with this many tests an occasional spurious pass is expected. Raise min_t to be
    stricter; the confidence it reports scales with t. Default window 1260 days (5y)."""

    def __init__(self, min_t=2.0, min_n_eff=40, window=1260, max_lag=30):
        self.min_t, self.min_n_eff, self.window, self.max_lag = min_t, min_n_eff, window, max_lag

    @staticmethod
    def _ic(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0                     # a constant input has no rank correlation
        r = spearmanr(a, b)[0]
        return float(r) if np.isfinite(r) else 0.0

    def validate(self, signal, fwd_ret):
        out = {'ic': 0.0, 't_stat': 0.0, 'n': 0, 'n_eff': 0.0, 'validated': False, 'confidence': 0.0}
        df = pd.concat([signal, fwd_ret], axis=1, keys=['s', 'r']).dropna().tail(self.window)
        out['n'] = len(df)
        if len(df) < 60 or df['s'].std() < 1e-9:
            return out
        ic = self._ic(df['s'], df['r'])
        # Sampling variance of a correlation between two serially-correlated series is
        # inflated by 1 + 2*sum_k rho_signal(k)*rho_return(k) (Bartlett). Returns are
        # close to white noise, so slow signals such as 60d momentum are NOT penalised
        # for being smooth -- only for overlap that both series actually share.
        rho_s = [df['s'].autocorr(k) for k in range(1, self.max_lag + 1)]
        rho_r = [df['r'].autocorr(k) for k in range(1, self.max_lag + 1)]
        inflation = max(1.0 + 2.0 * float(np.nansum(np.array(rho_s) * np.array(rho_r))), 1.0)
        n_eff = len(df) / inflation
        t = ic * np.sqrt(max(n_eff - 2.0, 0.0) / max(1.0 - ic ** 2, 1e-8))
        half = len(df) // 2
        stable = self._ic(df['s'].iloc[:half], df['r'].iloc[:half]) > 0 and \
                 self._ic(df['s'].iloc[half:], df['r'].iloc[half:]) > 0
        ok = ic > 0 and t >= self.min_t and stable and n_eff >= self.min_n_eff
        out.update({'ic': round(ic, 4), 't_stat': round(float(t), 2), 'n_eff': round(float(n_eff), 1),
                    'validated': bool(ok), 'confidence': round(float(np.clip(t / 4.0, 0.0, 1.0)), 3) if ok else 0.0})
        return out

class SignalArbiter:
    """THE exact rule for turning a set of signals into one decision. Deterministic:
    the same inputs always give the same output, and the output says which rule fired.

    Input: {name: {'value': [-1,1], 'validated': bool, 'confidence': [0,1]}}

    Step 1  ELIGIBLE = validated AND confidence > 0 AND |value| >= MIN_VALUE.
            Everything else is listed as ignored, with the reason.
    Step 2  No eligible signal                  -> HOLD.            rule NO_ELIGIBLE_SIGNAL
    Step 3  One or more, all on the same side   -> trade that side. rule SINGLE_VALIDATED / AGREEMENT
              group_score = (sum conf_i*value_i / sum conf_i) * (1 - prod(1 - conf_i))
              i.e. confidence-weighted mean value, times the chance at least one is right.
              (One signal: value*conf. Agreeing signals raise it automatically.)
    Step 4  Eligible signals on BOTH sides:
              mass(side) = sum conf_i*|value_i|;  dominance = |mass_L - mass_S| / (mass_L + mass_S)
              dominance < CONFLICT_MARGIN       -> HOLD.            rule CONFLICT_STAND_ASIDE
              else winning side's group_score * dominance.          rule CONFLICT_RESOLVED_BY_EVIDENCE
    The caller then trades only if |score| >= its own score threshold."""
    PRIORITY = ('stat_arb', 'weather', 'derivative', 'momentum', 'seasonal', 'mean_rev', 'nowcast')
    MIN_VALUE = 0.35
    CONFLICT_MARGIN = 0.15

    @staticmethod
    def _group_score(group):
        den = sum(c for _, _, c in group)
        if den <= 0:
            return 0.0
        mean_value = sum(c * v for _, v, c in group) / den
        p_any_right = 1.0 - float(np.prod([1.0 - c for _, _, c in group]))
        return mean_value * p_any_right

    def resolve(self, signals):
        order = {n: i for i, n in enumerate(self.PRIORITY)}
        eligible, ignored = [], []
        for name in sorted(signals, key=lambda n: (order.get(n, len(order)), n)):
            s = signals[name]
            v = float(np.nan_to_num(s.get('value', 0.0)))
            c = float(np.clip(np.nan_to_num(s.get('confidence', 0.0)), 0.0, 1.0))
            if not s.get('validated'):
                ignored.append((name, 'not validated'))
            elif c <= 0:
                ignored.append((name, 'zero confidence'))
            elif abs(v) < self.MIN_VALUE:
                ignored.append((name, 'too weak'))
            else:
                eligible.append((name, v, c))

        def result(score, rule):
            score = float(np.clip(score, -1, 1))
            return {'score': score, 'action': 'long' if score > 0 else ('short' if score < 0 else 'hold'),
                    'rule': rule, 'eligible': eligible, 'ignored': ignored}

        if not eligible:
            return result(0.0, 'NO_ELIGIBLE_SIGNAL')
        longs = [e for e in eligible if e[1] > 0]
        shorts = [e for e in eligible if e[1] < 0]
        if not longs or not shorts:
            group = longs or shorts
            return result(self._group_score(group), 'SINGLE_VALIDATED' if len(group) == 1 else 'AGREEMENT')
        mass_l = sum(c * abs(v) for _, v, c in longs)
        mass_s = sum(c * abs(v) for _, v, c in shorts)
        dominance = abs(mass_l - mass_s) / (mass_l + mass_s)
        if dominance < self.CONFLICT_MARGIN:
            return result(0.0, 'CONFLICT_STAND_ASIDE')
        winners = longs if mass_l > mass_s else shorts
        return result(self._group_score(winners) * dominance, 'CONFLICT_RESOLVED_BY_EVIDENCE')

class PriceSignalBook:
    """Price history + per-(ticker, family) validation records, and live values.
    Validation is recomputed from the history each run, so it can't go stale the
    way the frozen Granger map can."""

    def __init__(self, history, suite=None, validator=None):
        self.history = {t: s.dropna() for t, s in history.items() if s is not None and len(s.dropna())}
        self.suite = suite or PriceSignalSuite()
        self.validator = validator or SignalValidator()
        self.validation = {}

    def validate_all(self, tickers=None):
        for t, close in self.history.items():
            if tickers is not None and t not in tickers:
                continue
            fams = self.suite.compute_all(close)
            fwd = close.pct_change().shift(-1)
            self.validation[t] = {f: self.validator.validate(fams[f], fwd) for f in fams}
        return self.validation

    def live_signals(self, ticker, last_price=None):
        close = self.history.get(ticker)
        if close is None or ticker not in self.validation:
            return {}
        if last_price:
            close = close.copy()
            today = pd.Timestamp.today().normalize()
            close.loc[today] = float(last_price)           # overwrite today's bar, or append it
            close = close.sort_index()
        fams = self.suite.compute_all(close)
        return {f: {'value': float(np.nan_to_num(fams[f].iloc[-1])),
                    'validated': self.validation[ticker][f]['validated'],
                    'confidence': self.validation[ticker][f]['confidence']} for f in fams}

    def summary_lines(self):
        lines = []
        for t, recs in self.validation.items():
            parts = [f"{f}: IC {r['ic']:+.3f} t={r['t_stat']:+.1f} {'VALID' if r['validated'] else '-'}" for f, r in recs.items()]
            lines.append(f"  {t:5s} " + " | ".join(parts))
        return lines

def build_price_history(tickers, years=5):
    """Daily Close series per ticker straight from yfinance (bypasses the on-disk
    cache used elsewhere, which is keyed by end date only and can hand back a
    shorter history than the one requested)."""
    end = datetime.now().date() + timedelta(days=1)
    start = end - timedelta(days=int(365.25 * years))
    out = {}
    for t in tickers:
        try:
            df = yf.download(t, start=start, end=end, progress=False, interval='1d', auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            close = df['Close'].dropna()
            close.index = pd.to_datetime(close.index).tz_localize(None)
            if len(close):
                out[t] = close
                print(f"  ✓ history {t}: {len(close)} days")
            else:
                print(f"  ✗ history {t}: no data")
        except Exception as e:
            print(f"  ✗ history {t}: {e}")
    return out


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

def build_stat_arb_signals(price_data, pairs=CANDIDATE_PAIRS, engine=None, return_meta=False):
    """price_data: dict ticker -> Close price Series. Returns dict ticker ->
    combined stat-arb Series (tickers in multiple pairs get their signals
    averaged; tickers in no cointegrated pair get an all-zero series).
    With return_meta=True also returns {ticker: {'confidence','p_value','pairs'}}
    for tickers that sit in at least one cointegrated pair -- the arbiter uses
    that as the signal's validation record."""
    engine = engine or StatArbPairsEngine()
    per_ticker_signals = {}
    per_ticker_meta = {}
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
        conf = float(np.clip(1.0 - result['p_value'] / 0.10, 0.0, 1.0))   # p=0.01 -> 0.9, p=0.049 -> 0.51
        for tkr in (a, b):
            per_ticker_meta.setdefault(tkr, []).append({'pair': f'{a}/{b}', 'p_value': float(result['p_value']), 'confidence': conf})

    combined = {}
    for ticker in price_data:
        if ticker in per_ticker_signals:
            combined[ticker] = pd.concat(per_ticker_signals[ticker], axis=1).mean(axis=1)
        else:
            combined[ticker] = pd.Series(0.0, index=price_data[ticker].index)
    if not return_meta:
        return combined
    meta = {t: {'confidence': float(np.mean([m['confidence'] for m in ms])),
                'p_value': float(min(m['p_value'] for m in ms)),
                'pairs': [m['pair'] for m in ms]} for t, ms in per_ticker_meta.items()}
    return combined, meta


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
        # direction_sign (from the Granger cell) is +1 when hot -> price UP and
        # -1 when hot -> price DOWN, so a hot anomaly (z > 0) is a LONG signal for
        # +1 tickers and a SHORT signal for -1 tickers. (An earlier version negated
        # z here, which inverted every validated ticker's direction.)
        raw_signal = np.clip(z / max(threshold, 1e-8), -1, 1)  # continuous, not just +-1/0
        return raw_signal * direction_sign

    def derivative_deviation_component(self, daily_temp_max, base_temp=18.33, window=90,
                                        direction_sign=1):
        """Rolling HDD/CDD anomaly vs its own trailing fair-value average —
        captures degree-day nonlinearity (CDD/HDD floor at 0) that a plain
        temperature z-score misses entirely. Multiplied by direction_sign so a
        hot anomaly means "up" or "down" per the ticker's validated relationship
        (previously it was raw: every ticker read heat as bullish, and a ticker
        with NO validated relationship still traded on it)."""
        hdd, cdd = self.pricing_engine.calculate_hdd_cdd(daily_temp_max)
        degree_day_index = cdd - hdd  # net cooling-minus-heating exposure, signed
        rolling_mean = degree_day_index.rolling(window, min_periods=20).mean()
        rolling_std = degree_day_index.rolling(window, min_periods=20).std()
        z = (degree_day_index - rolling_mean) / (rolling_std + 1e-8)
        return np.clip(z / 2.0, -1, 1) * direction_sign  # scaled to roughly [-1, 1]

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
        """LEGACY fixed-weight blend, kept only for old experiments. The live bot and
        the arbiter backtest use SignalArbiter (see the signal-families cell), which
        has an exact, documented rule for combining several signals."""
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
    import alpaca.trading.requests as _req, alpaca.trading.enums as _enums
    import alpaca.data.requests as _dreq
    required = {
        _req: ['GetOptionContractsRequest', 'OptionLegRequest', 'MarketOrderRequest', 'LimitOrderRequest'],
        _enums: ['OrderClass', 'ContractType', 'AssetStatus'],
        _dreq: ['OptionLatestQuoteRequest', 'StockLatestTradeRequest'],
    }
    missing = [f'{mod.__name__}.{name}' for mod, names in required.items()
               for name in names if not hasattr(mod, name)]
    if missing:
        print(f"⚠ Options API surface mismatch — missing: {missing}")
        print("  Options orders will be SKIPPED (logged, not silently dropped) until this is fixed.")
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
    PUT_DELTA_ASSUMPTION = -0.5   # contracts are picked near-the-money, so ~ -0.5 per share
    OCC_PATTERN = r'^([A-Z]{1,6})(\d{6})([CP])(\d{8})$'   # ROOT + YYMMDD + C/P + strike*1000

    MIN_WEATHER_CONFIDENCE = 0.3   # Granger confidence needed before weather/derivative count as validated

    def __init__(self, trading_client, signal_engine, hedger, direction_map,
                 stat_arb_signals=None, max_qty_per_trade=10, notifier=None,
                 api_key=None, api_secret=None, option_contracts_per_signal=1,
                 min_option_dte=7, max_option_dte=45, max_premium_pct_equity=0.01,
                 stat_arb_meta=None, price_book=None, arbiter=None, betas=None):
        super().__init__(trading_client)
        self.signal_engine = signal_engine
        self.hedger = hedger
        self.direction_map = direction_map
        self.stat_arb_signals = stat_arb_signals or {}
        self.stat_arb_meta = stat_arb_meta or {}      # {ticker: {'confidence', ...}} for cointegrated names
        self.price_book = price_book                   # PriceSignalBook or None
        self.arbiter = arbiter or SignalArbiter()
        self.betas = betas or {}
        self.max_qty_per_trade = max_qty_per_trade
        self.notify = notifier or (lambda msg: None)   # "filled orders" channel hook
        self.api_key = api_key or os.getenv('ALPACA_API_KEY')
        self.api_secret = api_secret or os.getenv('ALPACA_SECRET_KEY')
        self.option_contracts_per_signal = option_contracts_per_signal
        self.min_option_dte = min_option_dte
        self.max_option_dte = max_option_dte
        self.max_premium_pct_equity = max_premium_pct_equity   # cap on premium per option buy
        self.trade_log = []          # every trade, tagged with which signal(s) fired
        self._pending_orders = {}    # order_id -> label, until we've reported the outcome
        self._price_cache = {}
        self._stock_data = None
        self._option_data = None

    # ------------------------------------------------------------------ data
    def _market_is_open(self):
        try:
            return bool(self.client.get_clock().is_open)
        except Exception as e:
            print(f"  ⚠ Could not read market clock ({e}) — treating market as closed.")
            return False

    def _last_price(self, ticker):
        if ticker in self._price_cache:
            return self._price_cache[ticker]
        price = None
        try:
            if self._stock_data is None:
                self._stock_data = StockHistoricalDataClient(self.api_key, self.api_secret)
            trade = self._stock_data.get_stock_latest_trade(
                StockLatestTradeRequest(symbol_or_symbols=ticker))[ticker]
            price = float(trade.price)
        except Exception:
            try:
                price = float(yf.Ticker(ticker).fast_info['last_price'])
            except Exception:
                price = None
        if price is not None and price > 0:
            self._price_cache[ticker] = price
            return price
        return None

    def _positions_snapshot(self):
        """Returns (stock_positions {ticker: signed qty}, option_positions
        {underlying: [{'symbol','qty','type'}]}), or (None, None) if the
        broker call failed (caller must then NOT trade on guesses)."""
        try:
            positions = self.client.get_all_positions()
        except Exception as e:
            print(f"  ⚠ Could not read positions: {e}")
            return None, None
        stock, options = {}, {}
        for p in positions:
            qty = float(p.qty)
            side = str(getattr(getattr(p, 'side', None), 'value', getattr(p, 'side', ''))).lower()
            if side == 'short' and qty > 0:
                qty = -qty
            m = re.match(self.OCC_PATTERN, p.symbol)
            if m:
                options.setdefault(m.group(1), []).append(
                    {'symbol': p.symbol, 'qty': qty, 'type': m.group(3)})
            else:
                stock[p.symbol] = qty
        return stock, options

    # --------------------------------------------------------------- signals
    def collect_signals(self, ticker, info):
        """Every family's current reading for this ticker, each with its own
        validated flag and confidence. A missing weather feed no longer skips the
        ticker -- the price-based families can still speak."""
        di = self.direction_map.get(ticker) or {}
        sign = di.get('direction_sign', 0)
        conf = float(di.get('confidence', 0.0))
        weather_ok = sign != 0 and conf >= self.MIN_WEATHER_CONFIDENCE
        weather_val = deriv_val = 0.0
        if info['lat'] is not None and di:
            temp_series = self.fetch_latest_weather(info['lat'], info['lon'])
            if temp_series is None or temp_series.empty:
                print(f"    (no weather data for {ticker} this scan — weather/derivative abstain)")
                weather_ok = False
            else:
                weather_val = float(self.signal_engine.weather_component(temp_series, sign).iloc[-1])
                deriv_val = float(self.signal_engine.derivative_deviation_component(temp_series, direction_sign=sign).iloc[-1])
        sigs = {
            'weather': {'value': weather_val, 'validated': weather_ok, 'confidence': conf},
            'derivative': {'value': deriv_val, 'validated': weather_ok, 'confidence': conf},
            'nowcast': {'value': 0.0, 'validated': False, 'confidence': 0.0},  # not computed live
        }
        sa_series = self.stat_arb_signals.get(ticker)
        sa_val = float(sa_series.iloc[-1]) if sa_series is not None and len(sa_series) else 0.0
        sa_meta = self.stat_arb_meta.get(ticker)
        sigs['stat_arb'] = {'value': sa_val, 'validated': sa_meta is not None,
                            'confidence': float(sa_meta['confidence']) if sa_meta else 0.0}
        if self.price_book is not None:
            sigs.update(self.price_book.live_signals(ticker, self._last_price(ticker)))
        return sigs

    def compute_live_score(self, ticker, info):
        """Returns (score, decision, signals). decision comes from SignalArbiter and
        names the rule that fired plus which signals were eligible/ignored."""
        sigs = self.collect_signals(ticker, info)
        decision = self.arbiter.resolve(sigs)
        return decision['score'], decision, sigs

    @staticmethod
    def _fmt_signals(sigs):
        order = SignalArbiter.PRIORITY
        names = sorted(sigs, key=lambda n: order.index(n) if n in order else len(order))
        return " ".join(f"{n}{float(np.nan_to_num(sigs[n]['value'])) + 0.0:+.2f}{'*' if sigs[n]['validated'] else ''}" for n in names)

    # ---------------------------------------------------------------- orders
    def _track_order(self, order, label):
        try:
            self._pending_orders[str(order.id)] = label
        except Exception:
            pass

    def poll_order_fills(self):
        """Call on a timer. Reports each tracked order to the notifier exactly
        once, when it reaches a terminal state -- so the 'fills' channel shows
        what actually filled, not what was merely submitted."""
        for oid, label in list(self._pending_orders.items()):
            try:
                o = self.client.get_order_by_id(oid)
            except Exception:
                continue
            status = str(getattr(o.status, 'value', o.status)).lower()
            if status == 'filled':
                self.notify(f"✅ **FILLED** {label} | {o.filled_qty} @ ${float(o.filled_avg_price):,.2f}")
                del self._pending_orders[oid]
            elif status in ('canceled', 'expired', 'rejected'):
                self.notify(f"⚠️ **NOT FILLED ({status})** {label}")
                del self._pending_orders[oid]

    def _submit_stock_order(self, ticker, side, qty, reason):
        qty = int(qty)
        if qty <= 0:
            return False
        try:
            order = self.client.submit_order(order_data=MarketOrderRequest(
                symbol=ticker, qty=qty, side=side, time_in_force=TimeInForce.DAY))
            print(f"  ✓ [ORDER SUBMITTED] {side.value} {qty} {ticker} | {reason}")
            self._track_order(order, f"{side.value.upper()} {qty} {ticker}")
            self.trade_log.append({'time': datetime.now(), 'ticker': ticker, 'side': side.value,
                                    'qty': qty, 'reason': reason})
            return True
        except Exception as e:
            print(f"  ✗ Order failed for {ticker}: {e}")
            return False

    def _select_option_contract(self, underlying, option_type):
        """Nearest expiry that is at least min_option_dte away, strike closest to
        spot. (The old version took whatever contract the API happened to list
        first -- any expiry, any strike.)"""
        spot = self._last_price(underlying)
        if not spot:
            print(f"  ✗ No price for {underlying} — can't pick an option strike.")
            return None, None
        today = datetime.now().date()
        try:
            resp = self.client.get_option_contracts(GetOptionContractsRequest(
                underlying_symbols=[underlying],
                type=ContractType.PUT if option_type == 'put' else ContractType.CALL,
                status=AssetStatus.ACTIVE,
                expiration_date_gte=today + timedelta(days=self.min_option_dte),
                expiration_date_lte=today + timedelta(days=self.max_option_dte),
                strike_price_gte=str(round(spot * 0.95, 2)),
                strike_price_lte=str(round(spot * 1.05, 2)),
                limit=1000,
            ))
        except Exception as e:
            print(f"  ✗ Option contract lookup failed for {underlying}: {e}")
            return None, spot
        contracts = [c for c in (getattr(resp, 'option_contracts', None) or []) if getattr(c, 'tradable', True)]
        if not contracts:
            print(f"  ✗ No tradable {option_type} contracts for {underlying} in the "
                  f"{self.min_option_dte}-{self.max_option_dte} day window near ${spot:,.2f}.")
            return None, spot
        nearest_expiry = min(c.expiration_date for c in contracts)
        same_expiry = [c for c in contracts if c.expiration_date == nearest_expiry]
        return min(same_expiry, key=lambda c: abs(float(c.strike_price) - spot)), spot

    def _option_ask(self, symbol):
        try:
            if self._option_data is None:
                self._option_data = OptionHistoricalDataClient(self.api_key, self.api_secret)
            quote = self._option_data.get_option_latest_quote(
                OptionLatestQuoteRequest(symbol_or_symbols=symbol))[symbol]
            ask = float(quote.ask_price or 0)
            return round(ask, 2) if ask > 0 else None
        except Exception as e:
            print(f"  ✗ No option quote for {symbol}: {e}")
            return None

    def _buy_option(self, underlying, option_type, contracts, reason):
        """Single-leg long option (Level 2). Limit at the current ask -- a market
        order on a thin options book can fill anywhere -- and capped at
        max_premium_pct_equity of the account per order."""
        if not OPTIONS_API_AVAILABLE:
            print(f"  ⚠ Options API unavailable this session — {option_type} on {underlying} logged, not placed.")
            return False
        contract, spot = self._select_option_contract(underlying, option_type)
        if contract is None:
            return False
        ask = self._option_ask(contract.symbol)
        if ask is None:
            print(f"  ✗ Skipping {contract.symbol}: no usable ask (order not placed, not guessed).")
            return False
        premium = ask * 100 * contracts
        try:
            equity = float(self.client.get_account().portfolio_value)
        except Exception:
            equity = 0.0
        cap = equity * self.max_premium_pct_equity
        if equity and premium > cap:
            print(f"  ✗ Skipping {contract.symbol}: premium ${premium:,.0f} exceeds "
                  f"{self.max_premium_pct_equity:.1%} of equity (${cap:,.0f}).")
            return False
        try:
            order = self.client.submit_order(order_data=LimitOrderRequest(
                symbol=contract.symbol, qty=contracts, side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY, limit_price=ask))
            print(f"  ✓ [OPTION SUBMITTED] BUY {contracts}x {contract.symbol} ({option_type}, "
                  f"strike {float(contract.strike_price):g}, exp {contract.expiration_date}) "
                  f"@ ≤${ask:.2f} | {reason}")
            self._track_order(order, f"BUY {contracts}x {contract.symbol}")
            self.trade_log.append({'time': datetime.now(), 'ticker': contract.symbol, 'side': 'option_buy',
                                    'qty': contracts, 'reason': reason})
            return True
        except Exception as e:
            print(f"  ✗ Option order failed for {contract.symbol}: {e}")
            return False

    def _close_option(self, symbol, reason):
        try:
            self.client.close_position(symbol)
            print(f"  ✓ [OPTION CLOSE SUBMITTED] {symbol} | {reason}")
            self.trade_log.append({'time': datetime.now(), 'ticker': symbol, 'side': 'option_close',
                                    'qty': 0, 'reason': reason})
        except Exception as e:
            print(f"  ✗ Could not close {symbol}: {e}")

    # ------------------------------------------------------------------ scan
    def evaluate_and_trade_multi_asset(self, score_threshold=0.3):
        print(f"\n--- [Scan: {datetime.now().strftime('%H:%M:%S')}] Multi-asset combined-signal scan ---")
        self._price_cache = {}
        allow_short = bool(STRATEGY_CONFIG.get('allow_short', False))

        can_trade = self._market_is_open()
        stock_pos, option_pos = {}, {}
        if not can_trade:
            print("  ⏸ US equity market is CLOSED — scoring only, no orders this scan.")
        else:
            stock_pos, option_pos = self._positions_snapshot()
            if stock_pos is None:
                can_trade, stock_pos, option_pos = False, {}, {}
                print("  ⏸ Positions unavailable — scoring only, no orders this scan.")

        print("  (* = validated signal; only validated signals can trade)")
        for ticker, info in EXPANDED_UNIVERSE.items():
            if info['asset_class'] == 'hedge_only':
                continue   # SPY/QQQ/SH are hedge vehicles, never signal-traded
            score, decision, sigs = self.compute_live_score(ticker, info)
            print(f"  [{ticker}] score {score:+.3f} | {decision['rule']} | {self._fmt_signals(sigs)}")

            if decision['action'] == 'hold':
                print(f"    - HOLD ({decision['rule']})")
                continue
            if abs(score) < score_threshold:
                print(f"    - HOLD (|score| {abs(score):.3f} below threshold {score_threshold}; {decision['rule']})")
                continue
            if not can_trade:
                print("    - Signal noted; not acting (market closed / positions unavailable).")
                continue
            self._act_on_signal(ticker, info, score, decision, stock_pos, option_pos, allow_short)

        self._check_and_place_hedge(can_trade)

    def _act_on_signal(self, ticker, info, score, decision, stock_pos, option_pos, allow_short):
        qty = max(1, int(round(abs(score) * self.max_qty_per_trade)))
        held = stock_pos.get(ticker, 0.0)
        drivers = ", ".join(f"{n}{v:+.2f}x{c:.2f}" for n, v, c in decision['eligible'])
        reason = f"score={score:+.3f} rule={decision['rule']} drivers=[{drivers}]"
        long_puts = [o for o in option_pos.get(ticker, []) if o['type'] == 'P' and o['qty'] > 0]

        if score > 0:
            for o in long_puts:   # the bearish put substitute no longer matches the view
                self._close_option(o['symbol'], "score flipped bullish")
            if held < qty:
                self._submit_stock_order(ticker, OrderSide.BUY, qty - held, reason)
            else:
                print(f"    - Already long {held:g} (target {qty}) — no order.")
            return

        # ---- bearish ----
        if allow_short:
            sell_qty = qty + held          # held>0 flips long->short in one order
            if held > -qty:
                self._submit_stock_order(ticker, OrderSide.SELL, sell_qty, reason)
            else:
                print(f"    - Already short {abs(held):g} (target {qty}) — no order.")
            return

        # cash account / shorting disabled: never send a SELL that would open a short
        if held > 0:
            self._submit_stock_order(ticker, OrderSide.SELL, held, reason + " | closing long (no short access)")
        if info.get('options_eligible') and OPTIONS_API_AVAILABLE:
            if long_puts:
                print(f"    - Already holding {sum(o['qty'] for o in long_puts):g} put(s) on {ticker} — no order.")
            else:
                self._buy_option(ticker, 'put', self.option_contracts_per_signal,
                                 reason + " | put instead of short")
        elif held <= 0:
            print(f"    - Bearish, but shorting is off and {ticker} isn't options-eligible — staying flat.")

    # ----------------------------------------------------------------- hedge
    def _check_and_place_hedge(self, can_trade=True):
        """Beta-adjusted hedge check. ALWAYS evaluated and printed (even when the
        market is closed or nothing is held) so the hedge layer is visibly alive;
        orders only go out when the market is open and exposure needs it."""
        stock_pos, option_pos = self._positions_snapshot()
        if stock_pos is None:
            print("  [HEDGE] positions unavailable — no hedge evaluation this scan.")
            return
        try:
            portfolio_value = float(self.client.get_account().portfolio_value)
        except Exception as e:
            print(f"  [HEDGE] could not fetch account value ({e}) — skipped.")
            return

        option_legs = {}
        for und, legs in option_pos.items():
            option_legs[und] = [{'qty': o['qty'],
                                  'delta': self.PUT_DELTA_ASSUMPTION * (1 if o['type'] == 'P' else -1),
                                  'multiplier': 100} for o in legs]
        tickers = set(stock_pos) | set(option_legs) | {'SPY', 'SH'}
        prices = {t: self._last_price(t) for t in tickers}
        prices = {k: v for k, v in prices.items() if v}
        core, hedge = self.hedger.beta_exposure(stock_pos, option_legs, prices, self.betas)
        held_hedge_shares = [t for t in self.hedger.HEDGE_SHARES if stock_pos.get(t, 0) > 0]
        plan = self.hedger.plan(core, hedge, portfolio_value, prices,
                                put_delta=abs(self.PUT_DELTA_ASSUMPTION), held_hedge_shares=held_hedge_shares)
        print(f"  [HEDGE] {plan['reason']}")
        if plan['action'] == 'none' or not can_trade:
            return
        if plan['action'] == 'unwind':
            for sym in plan['symbols']:
                self._submit_stock_order(sym, OrderSide.SELL, stock_pos[sym], "hedge unwind")
            return
        for kind, qty in plan['candidates']:
            if kind == 'put':
                if self._buy_option('SPY', 'put', qty, f"hedge | {plan['reason']}"):
                    return
                print("    - SPY put hedge not placed; trying the next hedge instrument.")
            elif kind == 'inverse_etf':
                if self._submit_stock_order('SH', OrderSide.BUY, qty, f"hedge | {plan['reason']}"):
                    return
            elif kind == 'spy_shares':
                if self._submit_stock_order('SPY', OrderSide.BUY, qty, f"hedge | {plan['reason']}"):
                    return

class DiscordWebhook:
    def __init__(self, url):
        self.url = (url or '').strip()
        self.enabled = bool(self.url)

    def request(self, method, url, **kwargs):
        """One retry on HTTP 429 (honours retry_after, capped). Failures are
        reported on the ORIGINAL stderr so a Discord problem can never feed
        back into the mirrored log and loop."""
        for _ in range(2):
            try:
                r = requests.request(method, url, timeout=10, **kwargs)
            except Exception as e:
                sys.__stderr__.write(f"[discord] {method} failed: {e}\n")
                return None
            if r.status_code == 429:
                try:
                    wait = float(r.json().get('retry_after', 1.0))
                except Exception:
                    wait = 1.0
                time.sleep(min(wait, 5.0))
                continue
            return r
        return None

    def post(self, content, wait=False):
        """wait=True returns the created message dict (id, channel_id, ...)."""
        if not self.enabled:
            return None
        r = self.request('POST', self.url, params={'wait': 'true'} if wait else None,
                         json={'content': content[:1990]})
        if r is None or r.status_code >= 300:
            if r is not None:
                sys.__stderr__.write(f"[discord] post -> HTTP {r.status_code} {r.text[:120]}\n")
            return None
        if wait:
            try:
                return r.json()
            except Exception:
                return None
        return {'ok': True}

    def edit(self, message_id, content):
        if not self.enabled or not message_id:
            return False
        base = self.url.split('?')[0].rstrip('/')
        r = self.request('PATCH', f"{base}/messages/{message_id}", json={'content': content[:1990]})
        return bool(r is not None and r.status_code < 300)

class DiscordLogStream:
    """Mirrors sys.stdout to a Discord channel in batches (a few seconds of
    output per message, inside a code block) so the existing print() calls show
    up live without being touched. Console output is unchanged."""

    def __init__(self, webhook, flush_seconds=4.0, max_chunk_chars=1800):
        self.webhook = webhook
        self.flush_seconds = flush_seconds
        self.max_chunk_chars = max_chunk_chars
        self._orig = sys.stdout
        self._buf = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._started = False

    def start(self):
        if not self.webhook.enabled or self._started:
            return
        self._orig = sys.stdout
        sys.stdout = self
        self._started = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        if not self._started:
            return
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        self._drain()
        sys.stdout = self._orig
        self._started = False

    def write(self, s):
        self._orig.write(s)
        with self._lock:
            self._buf.append(s)
        return len(s)

    def flush(self):
        self._orig.flush()

    def __getattr__(self, name):          # isatty(), encoding, ... -> real stdout
        return getattr(self._orig, name)

    def _loop(self):
        while not self._stop.wait(self.flush_seconds):
            self._drain()

    def _post_chunk(self, lines):
        body = "\n".join(lines).replace("```", "'''")
        self.webhook.post("```\n" + body + "\n```")

    def _drain(self):
        with self._lock:
            text = "".join(self._buf)
            self._buf.clear()
        if not text.strip():
            return
        chunk, size = [], 0
        for line in text.splitlines():
            line = line[:500]
            if size + len(line) + 1 > self.max_chunk_chars and chunk:
                self._post_chunk(chunk)
                chunk, size = [], 0
            chunk.append(line)
            size += len(line) + 1
        if chunk:
            self._post_chunk(chunk)

class LiquidationControl:
    """One message that shows run PnL and doubles as the liquidate buttons.
    Webhook posts it and keeps editing it; a bot token reads who reacted."""
    LOSS_EMOJI = '\U0001F6D1'      # 🛑  liquidate: too much loss
    PROFIT_EMOJI = '\U0001F4B0'    # 💰  liquidate: decent profit
    API = 'https://discord.com/api/v10'

    def __init__(self, webhook, bot_token=None, allowed_user_ids=None):
        self.webhook = webhook
        self.bot_token = (bot_token or '').strip()
        self.allowed = {s.strip() for s in (allowed_user_ids or '').split(',') if s.strip()}
        self.message_id = None
        self.channel_id = None
        self._read_state = None

    @property
    def enabled(self):
        return self.webhook.enabled

    def _headers(self):
        return {'Authorization': f'Bot {self.bot_token}',
                'User-Agent': 'DiscordBot (climate-trading-bot, 1.0)'}

    def open_panel(self, text):
        msg = self.webhook.post(text, wait=True)
        if not msg or 'id' not in msg:
            print("  ⚠ [CONTROL] Could not create the control message — liquidation buttons unavailable.")
            return False
        self.message_id, self.channel_id = msg['id'], msg.get('channel_id')
        if not self.bot_token:
            print("  ⚠ [CONTROL] DISCORD_BOT_TOKEN not set — panel shows PnL but reactions can't be read.")
            return True
        for emoji in (self.LOSS_EMOJI, self.PROFIT_EMOJI):   # best-effort; you can also add them by hand
            url = (f"{self.API}/channels/{self.channel_id}/messages/{self.message_id}"
                   f"/reactions/{urllib.parse.quote(emoji)}/@me")
            r = self.webhook.request('PUT', url, headers=self._headers())
            if r is None or r.status_code >= 300:
                print(f"  ⚠ [CONTROL] Bot couldn't pre-add {emoji} (needs Add Reactions) — add it yourself to the panel.")
            time.sleep(0.4)
        return True

    def update_panel(self, text):
        return self.webhook.edit(self.message_id, text)

    def check(self):
        """Returns {'kind': 'loss'|'profit', 'user': name} if an allowed human has
        reacted, else None. Never raises."""
        if not (self.message_id and self.channel_id and self.bot_token):
            return None
        for kind, emoji in (('loss', self.LOSS_EMOJI), ('profit', self.PROFIT_EMOJI)):
            url = (f"{self.API}/channels/{self.channel_id}/messages/{self.message_id}"
                   f"/reactions/{urllib.parse.quote(emoji)}")
            r = self.webhook.request('GET', url, headers=self._headers(), params={'limit': 100})
            if r is None:
                continue
            if r.status_code != 200:
                state = f"HTTP {r.status_code}"
                if self._read_state != state:      # log on change only, not every poll
                    print(f"  ⚠ [CONTROL] Can't read reactions ({state}) — check bot permissions/channel access.")
                    self._read_state = state
                continue
            if self._read_state != 'ok':
                print("  ✓ [CONTROL] Reaction polling working.")
                self._read_state = 'ok'
            for u in r.json():
                if u.get('bot'):
                    continue
                if self.allowed and str(u.get('id')) not in self.allowed:
                    continue
                return {'kind': kind, 'user': u.get('username') or str(u.get('id'))}
        return None

class CloudRunner:
    LIQUIDATE_LABELS = {'loss': 'too much loss — cutting it', 'profit': 'decent profit — locking it in'}

    def __init__(self, client, trader, notify_main, control, poll_seconds=60):
        self.client = client
        self.trader = trader
        self.notify_main = notify_main
        self.control = control
        self.poll_seconds = poll_seconds
        self.start_equity = 0.0
        self.liquidated = None      # {'kind','user','at'} once a liquidation succeeded

    # ------------------------------------------------------------- reporting
    def snapshot(self):
        try:
            account = self.client.get_account()
            equity, cash = float(account.portfolio_value), float(account.cash)
        except Exception as e:
            print(f"  ⚠ Could not fetch account: {e}")
            return None
        try:
            positions = self.client.get_all_positions()
        except Exception:
            positions = []
        pnl = equity - self.start_equity
        pnl_pct = (pnl / self.start_equity * 100) if self.start_equity else 0.0
        lines = [f"{p.symbol}: {p.qty} @ ${float(p.current_price):.2f} "
                 f"(unrealized ${float(p.unrealized_pl):+.2f})" for p in positions]
        return {'equity': equity, 'cash': cash, 'pnl': pnl, 'pnl_pct': pnl_pct, 'lines': lines}

    def report(self, label):
        snap = self.snapshot()
        if snap is None:
            return None
        print(f"  [{label}] Equity: ${snap['equity']:,.2f} | Cash: ${snap['cash']:,.2f} | "
              f"Session PnL: ${snap['pnl']:+,.2f} ({snap['pnl_pct']:+.2f}%)")
        for line in snap['lines']:
            print(f"    - {line}")
        if not snap['lines']:
            print("    - (flat, no open positions)")
        self.notify_main.post(
            f"**{label}**\nEquity: ${snap['equity']:,.2f} | Cash: ${snap['cash']:,.2f} | "
            f"PnL: ${snap['pnl']:+,.2f} ({snap['pnl_pct']:+.2f}%)\n"
            + ("\n".join(snap['lines']) if snap['lines'] else "(flat)"))
        return snap

    def _panel_text(self, snap, status='LIVE'):
        now = datetime.now(pytz.UTC).strftime('%H:%M:%S')
        arrow = '📈' if snap['pnl'] >= 0 else '📉'
        pos = snap['lines'][:8]
        more = f"\n…and {len(snap['lines']) - 8} more" if len(snap['lines']) > 8 else ""
        text = (f"🎛️ **Run control — {status}**\n"
                f"{arrow} **Run PnL: ${snap['pnl']:+,.2f} ({snap['pnl_pct']:+.2f}%)**\n"
                f"Equity ${snap['equity']:,.2f} · run started at ${self.start_equity:,.2f}\n"
                f"Open positions: {len(snap['lines'])}\n"
                + ("\n".join(pos) if pos else "(flat)") + more +
                f"\n_Updated {now} UTC — reactions checked every {self.poll_seconds}s_")
        if status == 'LIVE':
            text += (f"\n\n**React to liquidate everything and stop trading for this run:**\n"
                     f"{LiquidationControl.LOSS_EMOJI} — liquidate, too much loss\n"
                     f"{LiquidationControl.PROFIT_EMOJI} — liquidate, decent profit made")
        return text

    # ------------------------------------------------------------ liquidation
    def liquidate(self, request):
        why = self.LIQUIDATE_LABELS[request['kind']]
        snap = self.snapshot()
        pnl_txt = f"${snap['pnl']:+,.2f} ({snap['pnl_pct']:+.2f}%)" if snap else "n/a"
        print(f"  [CONTROL] Liquidation requested by {request['user']}: {why} | run PnL {pnl_txt}")
        try:
            self.client.close_all_positions(cancel_orders=True)
        except Exception as e:
            print(f"  ✗ [CONTROL] Liquidation FAILED ({e}) — will retry next poll; check Alpaca manually.")
            self.notify_main.post(f"🚨 **Liquidation requested but FAILED**: {e}")
            return False
        self.liquidated = {**request, 'at': datetime.now(pytz.UTC).strftime('%H:%M:%S')}
        print("  ✓ [CONTROL] All positions closed / pending orders cancelled. Trading halted for this run.")
        self.notify_main.post(f"🧯 **LIQUIDATED** at run PnL {pnl_txt} — {why} (by {request['user']}). "
                              f"Trading halted for the rest of this run.")
        return True

    def _control_tick(self):
        self.trader.poll_order_fills()
        snap = self.snapshot()
        if snap and self.control.message_id:
            self.control.update_panel(self._panel_text(snap))
        return self.control.check()

    # -------------------------------------------------------------------- run
    def run(self, hours=5.5, scan_interval_seconds=3600):
        """hours=None means CONTINUOUS: run until a graceful SIGTERM/SIGINT
        (e.g. `systemctl stop`) or a Discord liquidation, never on a timer.
        This is what the GCP always-on VM uses; GitHub Actions passes a
        real `hours` and behaves exactly as before.

        Flatten-on-exit rule, so a crash-restart loop (systemd `Restart=always`)
        can't repeatedly flatten a book it never meant to touch:
          * liquidated via Discord              -> already flattened, nothing to do
          * bounded run (hours set)              -> ALWAYS flattens at the end,
                                                     timer or crash, same as before
          * continuous run, graceful stop signal -> flattens (this is the
                                                     intentional "shut it down" path)
          * continuous run, unexpected exception -> does NOT flatten; logs it,
                                                     lets systemd restart with
                                                     positions intact
        """
        continuous = hours is None
        print(f"Universe: {list(EXPANDED_UNIVERSE.keys())}")
        print(f"Run mode: {'CONTINUOUS (until stopped)' if continuous else f'WINDOWED ({hours:.2f}h then flatten)'}"
              f" | scan every {scan_interval_seconds}s | control poll every {self.poll_seconds}s")
        try:
            self.start_equity = float(self.client.get_account().portfolio_value)
        except Exception:
            self.start_equity = 0.0
        self.notify_main.post(f"🚀 **Trading {'session' if continuous else 'window'} started** | "
                              f"Universe: {list(EXPANDED_UNIVERSE.keys())} "
                              f"| Starting equity: ${self.start_equity:,.2f}"
                              + ("" if continuous else f" | window: {hours:.2f}h"))
        if self.control.enabled:
            snap = self.snapshot()
            if snap:
                self.control.open_panel(self._panel_text(snap, status='LIVE' if not continuous else 'LIVE (continuous)'))
        else:
            print("  ℹ [CONTROL] DISCORD_CONTROL_WEBHOOK_URL not set — no liquidation panel this run.")

        end_time = None if continuous else time.time() + hours * 3600
        next_scan = 0.0
        graceful_stop = False
        crashed = False
        try:
            while end_time is None or time.time() < end_time:
                if time.time() >= next_scan:
                    scan_started = time.time()
                    try:
                        self.trader.evaluate_and_trade_multi_asset()
                    except Exception as e:
                        print(f"  [SCAN FAILED] {e} — continuing to next scan, not crashing the {'session' if continuous else 'window'}.")
                    self.report(f"Scan {datetime.now().strftime('%H:%M:%S')}")
                    next_scan = scan_started + scan_interval_seconds

                request = self._control_tick()
                if request and self.liquidate(request):
                    break

                sleep_for = [self.poll_seconds, next_scan - time.time()]
                if end_time is not None:
                    remaining = end_time - time.time()
                    if remaining <= 0:
                        break
                    sleep_for.append(remaining)
                time.sleep(max(0.0, min(sleep_for)))
        except KeyboardInterrupt:
            # our SIGTERM/SIGINT handler (installed in run_from_env) raises this --
            # an intentional, graceful shutdown request, not a crash.
            graceful_stop = True
            print("\n[SIGNAL] graceful stop requested — flattening and exiting.")
        except Exception as e:
            crashed = True
            print(f"  [FATAL] unhandled error in the run loop: {e}")
        finally:
            # Every step below is best-effort and independently guarded: a failure
            # reporting the outcome (a Discord hiccup, a stale order id) must never
            # itself raise and turn a clean, intentional shutdown into an unhandled
            # crash -- that would corrupt the exact graceful-vs-crash distinction
            # this method exists to make (systemd would then see "crashed" and NOT
            # flatten next time, for a shutdown that actually completed fine).
            if self.liquidated:
                print("Window ending early (liquidated on request).")
            elif crashed and continuous:
                print("Session ending after an unexpected error — NOT flattening: continuous mode assumes "
                      "systemd (Restart=always) will bring the process back up with positions intact. "
                      "Use the Discord control panel or the Alpaca dashboard if you need to close them by hand.")
            else:
                print(("Session ending (graceful stop). " if continuous else "Window ending. ") + "Flattening portfolio...")
                try:
                    self.client.close_all_positions(cancel_orders=True)
                    print("Portfolio flattened. Cloud worker shutting down cleanly.")
                except Exception as e:
                    print(f"  [FLATTEN FAILED] {e} -- check open positions manually in the Alpaca dashboard.")
            try:
                self.trader.poll_order_fills()
            except Exception as e:
                print(f"  [SHUTDOWN] poll_order_fills failed ({e}) — continuing shutdown.")
            not_flattened = crashed and continuous and not self.liquidated
            try:
                final = self.report("Final (unexpected stop, not flattened)" if not_flattened else "Final (post-flatten)")
            except Exception as e:
                print(f"  [SHUTDOWN] final report() failed ({e}) — continuing shutdown.")
                final = None
            how = (f"liquidated at {self.liquidated['at']} UTC by {self.liquidated['user']} "
                   f"({self.LIQUIDATE_LABELS[self.liquidated['kind']]})" if self.liquidated
                   else "crashed, positions left open — restarting" if not_flattened
                   else "graceful stop, portfolio flattened" if continuous
                   else "window ended, portfolio flattened")
            if final and self.control.message_id:
                try:
                    self.control.update_panel(self._panel_text(final, status=f"ENDED — {how}"))
                except Exception as e:
                    print(f"  [SHUTDOWN] control panel update failed ({e}) — continuing shutdown.")
            try:
                self.notify_main.post(("🧯" if not_flattened else "🛑") + f" **Trading {'session' if continuous else 'window'} ended** — "
                                      + ("liquidated early on request." if self.liquidated
                                         else "crashed — positions left open, restarting." if not_flattened
                                         else "portfolio flattened."))
            except Exception as e:
                print(f"  [SHUTDOWN] final Discord notification failed ({e}).")

def build_live_stat_arb_signals(price_history, window_days=252):
    """Cointegration is tested on the trailing year of the history already
    downloaded for this run (no second download), then held fixed for the run.
    The arb universe is printed every run, whether or not any pair passes."""
    pairs = ARB_UNIVERSE['pairs']
    print(f"Arb universe: {len(pairs)} candidate pairs, arb-only names {ARB_UNIVERSE['arb_only_tickers']}")
    for a, b, story in pairs:
        print(f"  {a}/{b}: {story}")
    closes = {t: s.tail(window_days) for t, s in price_history.items()}
    if not closes:
        print("  ⚠ No price history — stat-arb disabled this run")
        return {}, {}
    return build_stat_arb_signals(closes, return_meta=True)


def run_from_env(client, hours=5.5, scan_interval_seconds=3600, poll_seconds=60):
    """Entry point for cloud_bot.py. Webhooks/bot token come from env vars
    (GitHub Actions secrets); any that are unset just switch that feature off."""
    import signal
    main_hook = DiscordWebhook(os.getenv('DISCORD_WEBHOOK_URL'))
    log_hook = DiscordWebhook(os.getenv('DISCORD_LOG_WEBHOOK_URL'))
    control = LiquidationControl(DiscordWebhook(os.getenv('DISCORD_CONTROL_WEBHOOK_URL')),
                                 os.getenv('DISCORD_BOT_TOKEN'), os.getenv('DISCORD_ALLOWED_USER_IDS'))
    log_stream = DiscordLogStream(log_hook)

    def _on_sigterm(signum, frame):        # workflow cancel / systemctl stop / VM shutdown -> graceful flatten in `finally`
        raise KeyboardInterrupt()
    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _on_sigterm)
        except Exception:
            pass

    log_stream.start()
    try:
        print(f"Cloud trading window started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}")
        try:
            print("Downloading price history (signals, validation, stat-arb and hedge betas all use it)...")
            history = build_price_history(sorted(EXPANDED_UNIVERSE.keys()))
            signal_tickers = {t for t, i in EXPANDED_UNIVERSE.items() if i['asset_class'] != 'hedge_only'}
            book = PriceSignalBook(history)
            book.validate_all(signal_tickers)
            print("Price-signal validation (rank-IC vs next-day return over the trailing ~5y; VALID = allowed to trade on its own):")
            for line in book.summary_lines():
                print(line)
            stat_arb_signals, stat_arb_meta = build_live_stat_arb_signals(history)
            hedger = BetaNeutralHedger()
            betas = hedger.estimate_betas(history)
            print(f"Hedge betas vs SPY (shrunk): { {t: round(b, 2) for t, b in betas.items()} }")
            n_valid = sum(r['validated'] for recs in book.validation.values() for r in recs.values())
            weather_valid = [t for t, d in DIRECTION_MAP.items() if d.get('direction_sign') and d.get('confidence', 0) >= MultiAssetClimateTrader.MIN_WEATHER_CONFIDENCE]
            main_hook.post(f"🧭 **Signal status** | validated price signals: {n_valid} | weather-validated tickers: "
                           f"{weather_valid or 'none'} | cointegrated names: {sorted(stat_arb_meta) or 'none'}")
            trader = MultiAssetClimateTrader(
                client, MultiSignalEngine(OptionsAwarePricingEngine(), anomaly_predictor=None),
                hedger, DIRECTION_MAP, stat_arb_signals=stat_arb_signals, stat_arb_meta=stat_arb_meta,
                price_book=book, betas=betas,
                notifier=main_hook.post, api_key=os.getenv('ALPACA_API_KEY'),
                api_secret=os.getenv('ALPACA_SECRET_KEY'))
        except KeyboardInterrupt:
            # SIGTERM/SIGINT arrived during startup (price history / cointegration /
            # validation), before the trading loop -- and therefore before
            # CloudRunner.run()'s own graceful-stop handling -- even exists yet.
            # Still honour "graceful stop -> flatten": there may be positions left
            # open from a PREVIOUS run of this same continuously-restarting service.
            print("\n[SIGNAL] graceful stop requested during startup (before the trading loop began) — "
                  "flattening any existing positions and exiting.")
            try:
                client.close_all_positions(cancel_orders=True)
                print("Portfolio flattened (best effort) before exit.")
            except Exception as e:
                print(f"  [FLATTEN FAILED] {e} -- check open positions manually in the Alpaca dashboard.")
            main_hook.post("🛑 **Stopped during startup** (graceful) — flattened any existing positions.")
            return
        CloudRunner(client, trader, main_hook, control, poll_seconds).run(hours, scan_interval_seconds)
    finally:
        log_stream.stop()


OPTIONS_API_AVAILABLE = probe_options_api_surface()

if __name__ == "__main__":
    _run_mode = (os.getenv('RUN_MODE') or 'window').strip().lower()
    _hours = None if _run_mode == 'continuous' else float(os.getenv('WINDOW_HOURS') or '2.25')
    _scan_interval = int(os.getenv('SCAN_INTERVAL_SECONDS') or '3600')
    run_from_env(client, hours=_hours, scan_interval_seconds=_scan_interval)
