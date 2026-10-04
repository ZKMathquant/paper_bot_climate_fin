# ============================================================================
# CLOUD ALPHA-STACK CLIMATE TRADER (v7) -- autonomous cloud worker, PAPER TRADING ONLY
# Everything after the imports was copied verbatim from the tested Colab session. Do not hand-edit:
# change the notebook and redeploy. Start-up self-tests gate trading (failure => exit 2, no orders).
# ============================================================================
import os, re, sys, time, threading, urllib.parse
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
from scipy.stats import spearmanr, norm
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
client = TradingClient(API_KEY, API_SECRET, paper=True) if API_KEY and API_SECRET else None  # paper only

STRATEGY_CONFIG = {'window': 15, 'threshold': 1.0, 'qty': 5, 'allow_short': False}
EXPANDED_UNIVERSE = {'WEAT': {'asset_class': 'agriculture', 'lat': 41.8781, 'lon': -87.6298, 'weather_hub': 'Chicago (Wheat Belt)', 'causal_story': 'Heat stress at flowering hurts wheat yield -> tighter supply -> price up on heat', 'hedge_role': None, 'options_eligible': False}, 'CORN': {'asset_class': 'agriculture', 'lat': 41.5868, 'lon': -93.625, 'weather_hub': 'Des Moines (Corn Belt)', 'causal_story': 'Heat/drought stress during pollination hurts corn yield -> tighter supply -> price up on heat', 'hedge_role': None, 'options_eligible': False}, 'SOYB': {'asset_class': 'agriculture', 'lat': 40.6331, 'lon': -89.3985, 'weather_hub': 'Illinois (Soy Belt)', 'causal_story': 'Heat/drought during pod-fill hurts soybean yield -> tighter supply -> price up on heat', 'hedge_role': None, 'options_eligible': False}, 'UNG': {'asset_class': 'energy', 'lat': 29.7604, 'lon': -95.3698, 'weather_hub': 'Houston (Energy/Gas Hub)', 'causal_story': 'Heat -> AC load -> power-gen gas demand up -> price up on heat (opposite mechanism to ag)', 'hedge_role': 'directional + hedge leg', 'options_eligible': True}, 'USO': {'asset_class': 'energy', 'lat': 29.7604, 'lon': -95.3698, 'weather_hub': 'Houston (Energy/Gas Hub)', 'causal_story': 'Correlated energy-complex exposure; also used as UNG hedge leg in stat-arb pair', 'hedge_role': 'directional + hedge leg', 'options_eligible': True}, 'XLU': {'asset_class': 'utilities', 'lat': 39.8283, 'lon': -98.5795, 'weather_hub': 'CONUS grid-load proxy', 'causal_story': 'Extreme heat/cold -> grid load up -> utility revenue/earnings tailwind -> price up on anomaly either direction', 'hedge_role': 'directional + hedge leg', 'options_eligible': True}, 'JETS': {'asset_class': 'airlines', 'lat': 41.9742, 'lon': -87.9073, 'weather_hub': "O'Hare (Weather-Delay Chokepoint)", 'causal_story': 'Extreme weather -> delays/cancellations + fuel-cost volatility -> price down on anomaly either direction', 'hedge_role': None, 'options_eligible': False}, 'SPY': {'asset_class': 'hedge_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'No weather signal — pure market-beta hedge vehicle for the DeltaHedgedPortfolioHedger', 'hedge_role': 'primary market-beta hedge', 'options_eligible': True}, 'QQQ': {'asset_class': 'hedge_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'No weather signal — secondary beta-hedge vehicle / cross-check against SPY hedge sizing', 'hedge_role': 'secondary market-beta hedge', 'options_eligible': True}, 'SH': {'asset_class': 'hedge_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': '-1x inverse S&P 500 ETF: a long-only way to hold negative market beta when the account cannot short and options are unavailable or too expensive', 'hedge_role': 'inverse-ETF beta hedge (no margin/options needed)', 'options_eligible': False}, 'DBA': {'asset_class': 'arb_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'Diversified ag-futures fund: WEAT/CORN/SOYB sit inside the same complex, so their spread to DBA is a stat-arb candidate with no weather claim attached', 'hedge_role': None, 'options_eligible': False}, 'XLE': {'asset_class': 'arb_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'Energy equities vs crude: the USO/XLE spread is a stat-arb candidate with no weather claim attached', 'hedge_role': None, 'options_eligible': True}, 'KRBN': {'asset_class': 'arb_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'Carbon-allowance basket: error-correction vs EU gas / Brent / EURUSD (strategy 3)', 'hedge_role': None, 'options_eligible': False}, 'VST': {'asset_class': 'arb_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'Merchant power generator: earnings leveraged to the clean spark spread (strategy 4)', 'hedge_role': None, 'options_eligible': True}, 'NRG': {'asset_class': 'arb_only', 'lat': None, 'lon': None, 'weather_hub': None, 'causal_story': 'Merchant power generator / retailer: spark-spread exposure (strategy 4)', 'hedge_role': None, 'options_eligible': True}}
DIRECTION_MAP = {'WEAT': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'CORN': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'SOYB': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'UNG': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'USO': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'XLU': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}, 'JETS': {'direction_sign': 0, 'confidence': 0.0, 'min_p_value': None, 'n_obs': 263}}
CANDIDATE_PAIRS = [('WEAT', 'CORN'), ('CORN', 'SOYB'), ('WEAT', 'SOYB'), ('CORN', 'DBA'), ('UNG', 'USO'), ('USO', 'XLE'), ('JETS', 'USO')]
ARB_UNIVERSE = {'pairs': [('WEAT', 'CORN', 'substitute grains; shared weather exposure but different hubs'), ('CORN', 'SOYB', 'crop-rotation substitutes; shared Midwest input costs'), ('WEAT', 'SOYB', 'grains complex; competing acreage'), ('CORN', 'DBA', 'CORN is a constituent-type exposure of the DBA ag basket'), ('UNG', 'USO', 'energy-complex co-movement'), ('USO', 'XLE', 'crude vs energy equities'), ('JETS', 'USO', 'airlines vs fuel cost (expect a NEGATIVE hedge ratio)')], 'arb_only_tickers': ['DBA', 'XLE']}
ALPHA_CONFIG = {'roll_yield': {'enabled': True, 'haircut_start': -0.05, 'substitute_below': -0.1, 'min_size_mult': 0.25, 'min_beta_to_substitute': 0.4, 'proxy_window': 252, 'proxy_min_t': 1.0, 'curve_contracts': 3}, 'letf_decay': {'enabled': True, 'pairs': [('UCO', 'SCO', 'WTI crude +/-2x'), ('DIG', 'DUG', 'US oil & gas +/-2x'), ('BOIL', 'KOLD', 'natural gas +/-2x')], 'er_window': 20, 'er_enter': 0.25, 'er_exit': 0.45, 'vol_window': 20, 'vol_lookback': 252, 'max_hold': 20, 'stop_pct': 0.08, 'borrow_fee_ann': 0.08, 'cost_bps': 5.0, 'rebal_tol': 0.1, 'history_years': 3}, 'carbon_ect': {'enabled': True, 'target': 'KRBN', 'drivers': ['TTF=F', 'BZ=F', 'EURUSD=X'], 'window': 504, 'min_obs': 252, 'refit_every': 21, 'coint_p': 0.1, 'hl_min': 2.0, 'hl_max': 60.0, 'ecm_t_max': -3.0, 'one_way_cost_bps': 15.0, 'event_dates': [], 'event_pre_days': 1, 'event_post_days': 3}, 'spark_spread': {'enabled': True, 'power_csv': 'data/power_prices.csv', 'heat_rate': 7.0, 'carbon_intensity': 0.0, 'strike_K': 0.0, 'targets': ['VST', 'NRG'], 'window': 90}, 'partial_hedge': {'enabled': True, 'hedge_map': {'UNG': 'KOLD', 'UNL': 'KOLD', 'USO': 'SCO', 'USL': 'SCO', 'XLE': 'SCO'}, 'inverse_beta': {'KOLD': -2.0, 'SCO': -2.0}, 'alpha': 0.95, 'window': 250, 'min_r2': 0.2, 'cvar_budget_pct': 0.01, 'max_hedge_pct': 0.1, 'rebalance_band': 0.25}}
ALPHA_AUX_TICKERS = ['USL', 'UNL', 'KOLD', 'SCO', 'UCO', 'DIG', 'BOIL', 'DUG']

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
    PRIORITY = ('stat_arb', 'carbon_ect', 'spark', 'weather', 'derivative', 'momentum', 'seasonal', 'mean_rev', 'nowcast')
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

class RollYieldEngine:
    FUTURES_MAP = {
        'USO':  {'root': 'CL', 'suffix': '.NYM', 'months': 'FGHJKMNQUVXZ', 'alt': 'USL'},
        'UNG':  {'root': 'NG', 'suffix': '.NYM', 'months': 'FGHJKMNQUVXZ', 'alt': 'UNL'},
        'WEAT': {'root': 'ZW', 'suffix': '.CBT', 'months': 'HKNUZ',        'alt': None},
        'CORN': {'root': 'ZC', 'suffix': '.CBT', 'months': 'HKNUZ',        'alt': None},
        'SOYB': {'root': 'ZS', 'suffix': '.CBT', 'months': 'FHKNQUX',      'alt': None},
    }
    MONTH_CODES = 'FGHJKMNQUVXZ'

    def __init__(self, cfg=None):
        self.cfg = dict(ALPHA_CONFIG['roll_yield'])
        if cfg:
            self.cfg.update(cfg)

    # ---------------------------------------------------------------- curve
    @staticmethod
    def approx_expiry(root, year, month):
        """Approximate last-trade date of the contract delivering in (year, month).
        Business-day arithmetic only (no exchange holiday calendar) -> off by a day or two
        at worst, which is <5% of a one-month contract spacing."""
        d = lambda y, m, dd: np.datetime64(f'{y:04d}-{m:02d}-{dd:02d}')
        if root == 'CL':     # 3 business days before the 25th of the PRIOR month
            y, m = (year, month - 1) if month > 1 else (year - 1, 12)
            out = np.busday_offset(d(y, m, 25), -3, roll='backward')
        elif root == 'NG':   # 3 business days before the 1st of the delivery month
            out = np.busday_offset(d(year, month, 1), -3, roll='backward')
        else:                # grains: business day before the 15th of the delivery month
            out = np.busday_offset(d(year, month, 15), -1, roll='backward')
        return pd.Timestamp(out)

    def curve_tickers(self, etf, asof=None, n=None):
        spec = self.FUTURES_MAP[etf]
        asof = pd.Timestamp(asof or datetime.now().date())
        n = n or self.cfg['curve_contracts']
        out, year = [], asof.year
        for y in (year, year + 1, year + 2):
            for code in spec['months']:
                month = self.MONTH_CODES.index(code) + 1
                exp = self.approx_expiry(spec['root'], y, month)
                if exp > asof + pd.Timedelta(days=1):
                    out.append((exp, f"{spec['root']}{code}{str(y)[-2:]}{spec['suffix']}"))
        out.sort()
        return out[:n]

    @staticmethod
    def _yf_last_close(ticker):
        try:
            h = yf.Ticker(ticker).history(period='7d')['Close'].dropna()
            return float(h.iloc[-1]) if len(h) else None
        except Exception:
            return None

    def fetch_curve(self, etf, asof=None, downloader=None):
        """[(expiry, price), ...] for the next listed contracts; contracts that fail
        to download are simply absent. `downloader(ticker)->float|None` is injectable."""
        downloader = downloader or self._yf_last_close
        curve = []
        for exp, tkr in self.curve_tickers(etf, asof):
            px = downloader(tkr)
            if px and px > 0:
                curve.append((exp, px))
        return curve

    @staticmethod
    def roll_yield_from_curve(curve):
        """Annualized roll yield from the two nearest listed contracts (None if unusable)."""
        if len(curve) < 2:
            return None
        (t1, f1), (t2, f2) = curve[0], curve[1]
        gap = (t2 - t1).days
        if f1 <= 0 or f2 <= 0 or gap < 7:
            return None
        return float(np.log(f1 / f2) / (gap / 365.0))

    # ---------------------------------------------------------------- proxy
    def proxy_carry(self, front, strip, window=None):
        """Trailing realized relative carry of front ETF vs strip ETF.
        carry_ann = 252*mean(r_front - r_strip). Negative = front lags strip = contango drag.
        t_stat = mean / (std/sqrt(n)): the proxy is ignored unless |t| >= proxy_min_t."""
        window = window or self.cfg['proxy_window']
        df = pd.concat([np.log(front).diff(), np.log(strip).diff()], axis=1, keys=['f', 's']).dropna().tail(window)
        if len(df) < int(0.8 * window):
            return None
        d = df['f'] - df['s']
        sd = float(d.std())
        if sd <= 0:
            return None
        return {'carry_ann': float(252 * d.mean()), 't_stat': float(d.mean() / (sd / np.sqrt(len(d)))),
                'n': int(len(d)), 'source': 'proxy'}

    def beta_to_front(self, front, alt, window=250):
        """OLS beta of the strip ETF's returns on the front ETF's: how much front-month
        price sensitivity the strip ETF retains. (Strip ETFs move much less than front.)"""
        df = pd.concat([front.pct_change(), alt.pct_change()], axis=1, keys=['f', 'a']).dropna().tail(window)
        if len(df) < 60 or df['f'].var() <= 0:
            return None
        return float(df['a'].cov(df['f']) / df['f'].var())

    # --------------------------------------------------------------- decide
    def decide(self, ticker, score, carry):
        """Overlay for a LONG entry. carry = {'carry_ann', ...} or None.
        Returns {'action': proceed|haircut|substitute, 'symbol', 'size_mult', 'why'}."""
        c = self.cfg
        keep = {'action': 'proceed', 'symbol': ticker, 'size_mult': 1.0}
        if not c.get('enabled', True) or score <= 0 or not carry or carry.get('carry_ann') is None:
            return {**keep, 'why': 'no carry adjustment (bearish, disabled, or no carry data)'}
        if carry.get('source') == 'proxy' and abs(carry.get('t_stat', 0.0)) < c['proxy_min_t']:
            return {**keep, 'why': f"proxy carry {carry['carry_ann']:+.1%}/yr not significant (t={carry.get('t_stat', 0):+.1f}) — ignored"}
        ry = carry['carry_ann']
        if ry >= c['haircut_start']:
            return {**keep, 'why': f'carry {ry:+.1%}/yr is above {c["haircut_start"]:.0%} — no adjustment'}
        alt = self.FUTURES_MAP.get(ticker, {}).get('alt')
        beta = carry.get('beta_alt')
        if ry <= c['substitute_below'] and alt and beta is not None and beta >= c['min_beta_to_substitute']:
            mult = float(min(2.0, 1.0 / max(beta, 0.25)))      # keep roughly equal price exposure
            return {'action': 'substitute', 'symbol': alt, 'size_mult': mult,
                    'why': f'carry {ry:+.1%}/yr <= {c["substitute_below"]:.0%}: hold {alt} (12-mo strip, beta {beta:.2f}) x{mult:.2f}'}
        span = c['haircut_start'] - c['substitute_below']
        frac = float(np.clip((c['haircut_start'] - ry) / span, 0.0, 1.0))
        mult = 1.0 - frac * (1.0 - c['min_size_mult'])
        why = f'carry {ry:+.1%}/yr: size x{mult:.2f}'
        if alt and (beta is None or beta < c['min_beta_to_substitute']):
            why += f' (no substitution: {alt} keeps too little sensitivity, beta={beta})'
        return {'action': 'haircut', 'symbol': ticker, 'size_mult': mult, 'why': why}

    # ------------------------------------------------------------- backtest
    def rotation_returns(self, front, strip, window=None, enter_strip_below=None, exit_above=None, cost_bps=5.0):
        """ETF-level 'optimum yield' backtest: hold FRONT unless trailing relative carry says
        contango is steep, then hold STRIP; hysteresis between the two thresholds. The carry
        estimate at day t uses returns through t-1 only (shifted), and a switch costs cost_bps
        per leg. Returns DataFrame[rotation, hold_front, in_strip]."""
        window = window or self.cfg['proxy_window']
        enter_strip_below = self.cfg['substitute_below'] if enter_strip_below is None else enter_strip_below
        exit_above = self.cfg['haircut_start'] if exit_above is None else exit_above
        df = pd.concat([front, strip], axis=1, keys=['f', 's']).dropna()
        rf, rs = df['f'].pct_change(), df['s'].pct_change()
        carry = (np.log(df['f']).diff() - np.log(df['s']).diff()).rolling(window).mean() * 252
        carry = carry.shift(1)
        in_strip, state = [], False
        for c in carry.values:
            if np.isfinite(c):
                if not state and c <= enter_strip_below:
                    state = True
                elif state and c >= exit_above:
                    state = False
            in_strip.append(state)
        in_strip = pd.Series(in_strip, index=df.index)
        ret = np.where(in_strip, rs, rf)
        out = pd.DataFrame({'rotation': ret, 'hold_front': rf.values, 'in_strip': in_strip.values}, index=df.index).dropna()
        switch = out['in_strip'].astype(int).diff().abs().fillna(0)
        out['rotation'] = out['rotation'] - switch * 2 * cost_bps / 1e4
        return out

class LETFDecay:
    @staticmethod
    def pair_payoff_exact(r, b_long=2.0, b_short=-2.0):
        """Exact payoff of shorting $1 of each LETF over a path of underlying daily simple returns."""
        r = np.asarray(r, dtype=float)
        return float(2.0 - np.prod(1.0 + b_long * r) - np.prod(1.0 + b_short * r))

    @staticmethod
    def pair_payoff_second_order(r):
        """Eq. 1:  4 (V - u^2)."""
        r = np.asarray(r, dtype=float)
        V = float(np.sum(r ** 2))
        u = float(np.sum(np.log1p(r)))
        return 4.0 * (V - u ** 2)

    @staticmethod
    def expected_payoff_gbm(mu, T):
        """Exact continuous-rebalancing expectation under GBM drift mu over horizon T (years):
        E[2 - L+ - L-] = 2 - e^{2 mu T} - e^{-2 mu T}  <= 0  (zero at mu = 0). No free lunch."""
        return float(2.0 - np.exp(2.0 * mu * T) - np.exp(-2.0 * mu * T))

    @staticmethod
    def build_letf(underlying_close, beta):
        """Synthetic daily-rebalanced LETF price from an underlying close series."""
        r = underlying_close.pct_change().fillna(0.0)
        return 100.0 * (1.0 + beta * r).cumprod()

    @staticmethod
    def efficiency_ratio(close, n):
        """Kaufman efficiency ratio on log price: |net move| / path length. 1 = straight trend, ~0 = chop."""
        lp = np.log(close)
        net = (lp - lp.shift(n)).abs()
        path = lp.diff().abs().rolling(n).sum()
        return net / (path + 1e-12)

    @staticmethod
    def regime_persistence_test(price_long, price_short, horizon=20, er_window=20):
        """Does a choppy regime at entry predict a better pair payoff over the NEXT `horizon` days?
        Non-overlapping blocks (no autocorrelation inflation). Returns {'ic','t_stat','n_blocks'}.
        IC is rank corr of (-ER at block start) with realized pair payoff (Eq. 1 exact). Positive
        IC = low ER at entry -> higher payoff = the regime timing works."""
        px = pd.concat([price_long, price_short], axis=1, keys=['l', 's']).dropna()
        er = LETFDecay.efficiency_ratio(px['l'], er_window)
        rl, rs = px['l'].pct_change(), px['s'].pct_change()
        xs, ys = [], []
        for i in range(er_window + 1, len(px) - horizon, horizon):
            e = er.iloc[i]
            if not np.isfinite(e):
                continue
            Lp = float(np.prod(1 + rl.iloc[i + 1:i + 1 + horizon].values))
            Lm = float(np.prod(1 + rs.iloc[i + 1:i + 1 + horizon].values))
            xs.append(-e)
            ys.append(2.0 - Lp - Lm)
        n = len(xs)
        if n < 8:
            return {'ic': 0.0, 't_stat': 0.0, 'n_blocks': n}
        ic = float(spearmanr(xs, ys)[0])
        ic = 0.0 if not np.isfinite(ic) else ic
        t = ic * np.sqrt((n - 2) / max(1 - ic ** 2, 1e-8))
        return {'ic': round(ic, 3), 't_stat': round(float(t), 2), 'n_blocks': n}

class DoubleShortBacktester:
    """Day-by-day replay of the pair strategy on REAL LETF prices (long-leg +2x, short-leg -2x).
    Convention matches the rest of the notebook: a decision made on the close of day t-1
    is held through day t (no look-ahead). Return is expressed on the GROSS short notional
    at entry (2 units); Reg-T margin would be ~1.5x that, so real return-on-capital is lower.
      entry : ER_n <= er_enter  AND  realized vol >= its trailing-median
      exit  : ER_n >= er_exit  OR  held >= max_hold  OR  loss >= stop_pct of gross
      rebal : if the two short notionals drift apart by > rebal_tol, reset to equal dollars
      costs : cost_bps per $ traded + borrow_fee_ann/252 per day on both legs' notional"""

    def __init__(self, cfg=None):
        self.cfg = dict(ALPHA_CONFIG['letf_decay'])
        if cfg:
            self.cfg.update(cfg)

    def run(self, price_long, price_short):
        c = self.cfg
        px = pd.concat([price_long, price_short], axis=1, keys=['l', 's']).dropna()
        rl, rs = px['l'].pct_change().fillna(0.0), px['s'].pct_change().fillna(0.0)
        er = LETFDecay.efficiency_ratio(px['l'], c['er_window'])
        vol = np.log(px['l']).diff().rolling(c['vol_window']).std() * np.sqrt(252)
        vol_med = vol.rolling(c['vol_lookback'], min_periods=60).median()
        fee_d, cost = c['borrow_fee_ann'] / 252.0, c['cost_bps'] / 1e4
        rows, trades = [], []
        in_pos, Nl, Ns, held, cum, entry_i = False, 1.0, 1.0, 0, 0.0, None
        for i, (d, l_ret, s_ret) in enumerate(zip(px.index, rl.values, rs.values)):
            pnl = 0.0
            if in_pos:                                    # position set at close of t-1 earns day t
                pnl = -(Nl * l_ret + Ns * s_ret) - fee_d * (Nl + Ns)
                Nl *= (1.0 + l_ret)
                Ns *= (1.0 + s_ret)
                held += 1
                if abs(Nl - Ns) / (Nl + Ns) > c['rebal_tol']:        # reset to equal dollars
                    m = 0.5 * (Nl + Ns)
                    pnl -= cost * (abs(Nl - m) + abs(Ns - m))
                    Nl = Ns = m
                cum += pnl
                e, v = er.iloc[i], vol.iloc[i]
                stop = cum / 2.0 <= -c['stop_pct']
                if (np.isfinite(e) and e >= c['er_exit']) or held >= c['max_hold'] or stop:
                    pnl -= cost * (Nl + Ns)
                    trades.append({'entry': px.index[entry_i], 'exit': d, 'days': held,
                                   'pnl_pct_gross': (cum - cost * (Nl + Ns)) / 2.0,
                                   'why': 'stop' if stop else ('max_hold' if held >= c['max_hold'] else 'er_exit')})
                    in_pos, Nl, Ns, held, cum, entry_i = False, 1.0, 1.0, 0, 0.0, None
            else:
                e, v, vm = er.iloc[i], vol.iloc[i], vol_med.iloc[i]
                if np.isfinite(e) and np.isfinite(v) and np.isfinite(vm) and e <= c['er_enter'] and v >= vm:
                    in_pos, Nl, Ns, held, cum, entry_i = True, 1.0, 1.0, 0, 0.0, i
                    pnl -= cost * 2.0
                    cum += -cost * 2.0
            rows.append((d, pnl / 2.0, in_pos))
        out = pd.DataFrame(rows, columns=['date', 'ret', 'in_pos']).set_index('date')
        return out, pd.DataFrame(trades)

    @staticmethod
    def metrics(out, trades):
        r = out['ret']
        eq = (1 + r).cumprod()
        total = float(eq.iloc[-1] - 1)
        ann_vol = float(r.std() * np.sqrt(252))
        yrs = max(len(r) / 252.0, 1e-9)
        ann = float((1 + total) ** (1 / yrs) - 1) if total > -1 else -1.0
        dd = float(((eq - eq.cummax()) / eq.cummax()).min())
        m = {'Total Return (%)': total * 100, 'Annualized Return (%)': ann * 100,
             'Annualized Volatility (%)': ann_vol * 100,
             'Sharpe Ratio': (ann - 0.04) / (ann_vol + 1e-8) if ann_vol > 0 else 0.0,
             'Max Drawdown (%)': dd * 100, 'Days Invested (%)': float(out['in_pos'].mean() * 100),
             'Trades': int(len(trades))}
        if len(trades):
            m['Win Rate (%)'] = float((trades['pnl_pct_gross'] > 0).mean() * 100)
            m['Worst Trade (%)'] = float(trades['pnl_pct_gross'].min() * 100)
        return m

class DoubleShortSleeve:
    """Deterministic SHADOW ledger for every configured LETF pair: replays the backtester over the
    trailing history and reports the state the strategy would be in today. Places NO orders."""

    def __init__(self, cfg=None):
        self.cfg = dict(ALPHA_CONFIG['letf_decay'])
        if cfg:
            self.cfg.update(cfg)
        self.bt = DoubleShortBacktester(self.cfg)

    @staticmethod
    def tradable_check(client, symbols):
        """Would a LIVE version even be possible? Reads Alpaca's shortable / easy_to_borrow flags.
        Never raises -- a failed probe just reports 'unknown'."""
        out = {}
        for s in symbols:
            try:
                a = client.get_asset(s)
                out[s] = {'shortable': bool(getattr(a, 'shortable', False)),
                          'easy_to_borrow': bool(getattr(a, 'easy_to_borrow', False))}
            except Exception:
                out[s] = {'shortable': None, 'easy_to_borrow': None}
        return out

    def ledger_lines(self, history, client=None):
        lines = []
        for long_t, short_t, label in self.cfg['pairs']:
            if long_t not in history or short_t not in history:
                lines.append(f"  {long_t}/{short_t} ({label}): no price history — skipped")
                continue
            pl, ps = history[long_t].dropna(), history[short_t].dropna()
            out, trades = self.bt.run(pl, ps)
            if len(out) < 120:
                lines.append(f"  {long_t}/{short_t}: only {len(out)} days of history — skipped")
                continue
            m = self.bt.metrics(out, trades)
            test = LETFDecay.regime_persistence_test(pl, ps, horizon=self.cfg['max_hold'], er_window=self.cfg['er_window'])
            state = 'IN POSITION (shadow)' if bool(out['in_pos'].iloc[-1]) else 'flat'
            flag = ''
            if client is not None:
                chk = self.tradable_check(client, [long_t, short_t])
                flag = ' | borrow: ' + ', '.join(f"{s}={'ok' if v['shortable'] and v['easy_to_borrow'] else 'HARD/NO' if v['shortable'] is not None else '?'}" for s, v in chk.items())
            lines.append(f"  {long_t}/{short_t} ({label}): {state} | replay {m['Total Return (%)']:+.1f}% on gross, "
                         f"Sharpe {m['Sharpe Ratio']:.2f}, maxDD {m['Max Drawdown (%)']:.1f}%, {m['Trades']} trades | "
                         f"regime-timing IC {test['ic']:+.2f} (t={test['t_stat']:+.1f}, n={test['n_blocks']}){flag}")
        return lines

class OUSwitching:
    def __init__(self, beta=0.995, n=181, xmax=4.5, tol=1e-10, max_iter=40000):
        self.beta, self.n, self.xmax, self.tol, self.max_iter = beta, n, xmax, tol, max_iter

    def solve(self, phi, cost, hold_cost=0.0):
        """Returns {'entry': z_e (<0), 'exit': z_x, 'iters': k, 'converged': bool}."""
        phi = float(np.clip(phi, 0.0, 0.999))
        s = np.sqrt(max(1.0 - phi ** 2, 1e-6))
        x = np.linspace(-self.xmax, self.xmax, self.n)
        P = np.exp(-0.5 * ((x[None, :] - phi * x[:, None]) / s) ** 2)
        P /= P.sum(axis=1, keepdims=True)
        gain = P @ x - x - hold_cost                       # expected one-step P&L of being long
        A = np.zeros(self.n)
        B = np.zeros(self.n)
        converged, k = False, 0
        for k in range(1, self.max_iter + 1):
            B_new = np.maximum(gain + self.beta * (P @ B), A - cost)
            A_new = np.maximum(self.beta * (P @ A), B_new - cost)
            gap = max(np.max(np.abs(B_new - B)), np.max(np.abs(A_new - A)))
            A, B = A_new, B_new
            if gap < self.tol:
                converged = True
                break
        wait, hold = self.beta * (P @ A), gain + self.beta * (P @ B)
        enter = (B - cost) > wait + 1e-9                   # entering strictly beats waiting
        leave = (A - cost) > hold + 1e-9                   # exiting strictly beats holding
        z_e = float(x[enter].max()) if enter.any() else float('-inf')
        z_x = float(x[leave].min()) if leave.any() else float('inf')
        return {'entry': z_e, 'exit': z_x, 'iters': k, 'converged': converged}

    @staticmethod
    def apply_band(z, entry, exit_):
        """Stateful replay: +1 (long) after z <= entry until z >= exit; -1 (short) mirror image
        (entry -> -entry, exit -> -exit); else 0. Deterministic, so a stateless cloud run can
        rebuild today's state from history."""
        state, out = 0, []
        for v in np.asarray(z, dtype=float):
            if np.isfinite(v):
                if state == 0:
                    if v <= entry:
                        state = 1
                    elif v >= -entry:
                        state = -1
                elif state == 1 and v >= exit_:
                    state = 0
                elif state == -1 and v <= -exit_:
                    state = 0
            out.append(state)
        return np.array(out)

    @staticmethod
    def simulate_pnl(phi, cost, entry, exit_, n=200000, seed=7):
        """Average net P&L per step of a long-only band policy on a simulated z-process."""
        g = np.random.default_rng(seed)
        s = np.sqrt(1 - phi ** 2)
        eps = g.normal(size=n)
        z, pos, pnl = 0.0, 0, 0.0
        for e in eps:
            z_new = phi * z + s * e
            if pos:
                pnl += z_new - z
            z = z_new
            if pos == 0 and z <= entry:
                pos, pnl = 1, pnl - cost
            elif pos == 1 and z >= exit_:
                pos, pnl = 0, pnl - cost
        return pnl / n

class CrossHedger:
    def __init__(self, cfg=None):
        self.cfg = dict(ALPHA_CONFIG['partial_hedge'])
        if cfg:
            self.cfg.update(cfg)

    @staticmethod
    def empirical_cvar(losses, alpha=0.95):
        """Mean of the worst (1-alpha) share of losses (positive = loss)."""
        l = np.sort(np.asarray(losses, dtype=float))
        k = max(1, int(np.ceil((1.0 - alpha) * len(l))))
        return float(l[-k:].mean())

    def plan(self, notionals, rets, portfolio_value, held_hedge=None):
        """notionals: {ticker: signed $ position} (long > 0); rets: DataFrame of daily simple
        returns with columns for core tickers and hedge instruments; held_hedge: {sym: $ held}.
        Returns a dict (see keys) -- 'targets' maps hedge symbol -> target $ notional."""
        c = self.cfg
        rets = rets.tail(c['window'])
        out = {'targets': {}, 'lambda': 0.0, 'cvar_unhedged': 0.0, 'cvar_hedged': 0.0,
               'budget': c['cvar_budget_pct'] * portfolio_value, 'breached': False,
               'decay_cost_ann': 0.0, 'reason': ''}
        core = {t: n for t, n in notionals.items() if n > 0 and t in rets.columns}
        if not core or portfolio_value <= 0:
            out['reason'] = 'no long core positions to hedge'
            return out
        pnl_core = sum(n * rets[t] for t, n in core.items())
        H = {}
        for t, n in core.items():
            b = c['hedge_map'].get(t)
            if not b or b not in rets.columns:
                continue
            pair = rets[[t, b]].dropna()
            if len(pair) < 60 or pair[b].var() <= 0:
                continue
            beta_ab = pair[t].cov(pair[b]) / pair[b].var()
            r2 = float(pair[t].corr(pair[b]) ** 2)
            h = -beta_ab                                    # $ of B per $ of A
            if h <= 0 or r2 < c['min_r2']:
                continue                                    # would need a short, or too weakly related
            H[b] = H.get(b, 0.0) + h * n
        out['cvar_unhedged'] = self.empirical_cvar(-pnl_core.dropna().values, c['alpha'])
        if not H:
            out['reason'] = 'no hedge instrument with a long-only-feasible, sufficiently correlated hedge'
            out['cvar_hedged'] = out['cvar_unhedged']
            return out
        pnl_hedge = sum(h * rets[b] for b, h in H.items())
        df = pd.concat([pnl_core, pnl_hedge], axis=1, keys=['c', 'h']).dropna()
        cvar = lambda lam: self.empirical_cvar(-(df['c'] + lam * df['h']).values, c['alpha'])
        grid = np.linspace(0.0, 1.0, 21)
        vals = np.array([cvar(l) for l in grid])
        if vals[0] <= out['budget']:
            lam, out['reason'] = 0.0, 'tail risk already inside the CVaR budget — no hedge'
        else:
            ok = np.where(vals <= out['budget'])[0]
            if len(ok):
                lam = float(grid[ok[0]])                    # smallest lambda meeting the budget
                out['reason'] = f'smallest lambda={lam:.2f} meeting the CVaR budget'
            else:
                lam = float(grid[int(np.argmin(vals))])
                out['breached'] = True
                out['reason'] = f'CVaR budget NOT reachable with these instruments; using lambda={lam:.2f} (best available)'
        cap = c['max_hedge_pct'] * portfolio_value
        gross = lam * sum(H.values())
        if gross > cap and gross > 0:
            lam *= cap / gross
            out['reason'] += f' | scaled to the {c["max_hedge_pct"]:.0%}-of-equity hedge cap'
        out['lambda'] = lam
        out['cvar_hedged'] = cvar(lam)
        if out['cvar_hedged'] > out['budget'] * 1.0001:      # also catches shortfall caused by the notional cap
            out['breached'] = True
        out['targets'] = {b: lam * h for b, h in H.items()}
        for b, tgt in out['targets'].items():
            beta_b = c['inverse_beta'].get(b, -1.0)
            sig2 = float(rets[b].var() * 252)
            out['decay_cost_ann'] += tgt * ((beta_b ** 2 - beta_b) / 2.0) * sig2
        return out

class CarbonEquilibriumEngine:
    def __init__(self, cfg=None):
        self.cfg = dict(ALPHA_CONFIG['carbon_ect'])
        if cfg:
            self.cfg.update(cfg)

    # ---------------------------------------------------------------- ridge
    @staticmethod
    def _fit_params(X, y, alpha_rel):
        xmu, xsd = X.mean(axis=0), X.std(axis=0)
        xsd = np.where(xsd < 1e-12, 1.0, xsd)
        ymu = float(y.mean())
        Z = (X - xmu) / xsd
        n, k = Z.shape
        beta = np.linalg.solve(Z.T @ Z + alpha_rel * n * np.eye(k), Z.T @ (y - ymu))
        return {'xmu': xmu, 'xsd': xsd, 'ymu': ymu, 'beta': beta, 'alpha_rel': alpha_rel}

    @staticmethod
    def _predict(p, X):
        return p['ymu'] + ((X - p['xmu']) / p['xsd']) @ p['beta']

    def _select_alpha(self, X, y, grid=(1e-4, 1e-3, 1e-2, 1e-1, 1.0), folds=3):
        """Expanding-window forward CV (never trains on the future of the fold it scores)."""
        n, best = len(y), (np.inf, grid[0])
        for a in grid:
            errs = []
            for f in range(1, folds + 1):
                cut, end = int(n * f / (folds + 1)), int(n * (f + 1) / (folds + 1))
                if cut < 40 or end - cut < 10:
                    continue
                p = self._fit_params(X[:cut], y[:cut], a)
                errs.append(float(np.mean((y[cut:end] - self._predict(p, X[cut:end])) ** 2)))
            if errs and np.mean(errs) < best[0]:
                best = (float(np.mean(errs)), a)
        return best[1]

    # ------------------------------------------------------------ one fit
    def _fit_all(self, df):
        """df columns: 'y' then drivers (all logs). Returns params + diagnostics."""
        c = self.cfg
        X, y = df.drop(columns='y').values, df['y'].values
        a = self._select_alpha(X, y)
        p = self._fit_params(X, y, a)
        ect = y - self._predict(p, X)
        ect_mu, ect_sd = float(ect.mean()), float(ect.std() + 1e-12)
        out = {'params': p, 'ect': pd.Series(ect, index=df.index), 'ect_mu': ect_mu, 'ect_sd': ect_sd,
               'coint_p': 1.0, 'half_life': np.inf, 'phi': 1.0, 'ecm_g': 0.0, 'ecm_t': 0.0}
        try:
            out['coint_p'] = float(coint(y, X, trend='c')[1])
        except Exception:
            pass
        e = ect - ect_mu
        den = float(np.sum(e[:-1] ** 2))
        if den > 0:
            kappa = float(np.sum(np.diff(e) * e[:-1]) / den)
            phi = 1.0 + kappa
            out['phi'] = phi
            if 0.0 < phi < 1.0:
                out['half_life'] = float(-np.log(2.0) / np.log(phi))
        try:
            dX = pd.DataFrame(X, index=df.index, columns=df.columns[1:]).diff().add_prefix('d_')
            dy = pd.Series(y, index=df.index).diff()
            reg = pd.concat([dy.rename('dy'), pd.Series(ect, index=df.index).shift(1).rename('ect_lag'),
                             dy.shift(1).rename('dy_lag'), dX], axis=1).dropna()
            fit = OLS(reg['dy'], add_constant(reg.drop(columns='dy'))).fit()
            out['ecm_g'], out['ecm_t'] = float(fit.params['ect_lag']), float(fit.tvalues['ect_lag'])
        except Exception:
            pass
        return out

    def prepare(self, target_close, driver_closes):
        """Align on the target's trading days; drivers forward-filled up to 3 days (different
        holiday calendars), then rows with any gap dropped. All in logs."""
        cols = {'y': np.log(target_close.astype(float))}
        for k, s in driver_closes.items():
            s = s.astype(float)
            cols[k] = np.log(s[s > 0]).reindex(target_close.index).ffill(limit=3)
        return pd.DataFrame(cols).dropna()

    # --------------------------------------------------- walk-forward OOS
    def walk_forward(self, df):
        """Out-of-sample signal: at each refit date t the model sees rows < t only; its parameters
        (and ECT mean/sd) are then frozen for the next `refit_every` rows."""
        c = self.cfg
        n = len(df)
        sig = pd.Series(np.nan, index=df.index)
        diag = []
        X, y = df.drop(columns='y').values, df['y'].values
        for t in range(c['min_obs'], n, c['refit_every']):
            fit = self._fit_all(df.iloc[max(0, t - c['window']):t])
            te = slice(t, min(t + c['refit_every'], n))
            ect = y[te] - self._predict(fit['params'], X[te])
            sig.iloc[te] = np.clip(-((ect - fit['ect_mu']) / fit['ect_sd']) / 2.0, -1, 1)
            diag.append({'date': df.index[t], 'coint_p': fit['coint_p'], 'half_life': fit['half_life'], 'ecm_t': fit['ecm_t']})
        return sig, (pd.DataFrame(diag).set_index('date') if diag else pd.DataFrame())

    def event_active(self, asof=None):
        c = self.cfg
        asof = pd.Timestamp(asof or datetime.now().date())
        for d in c['event_dates']:
            d = pd.Timestamp(d)
            if d - pd.Timedelta(days=c['event_pre_days']) <= asof <= d + pd.Timedelta(days=c['event_post_days']):
                return True
        return False

    # ----------------------------------------------------------- evaluate
    def evaluate(self, target_close, driver_closes, asof=None):
        """Full pipeline -> the record the arbiter / trader consumes. Never raises."""
        c = self.cfg
        rec = {'validated': False, 'confidence': 0.0, 'value': 0.0, 'z': float('nan'), 'state': 0,
               'halted': False, 'reasons': [], 'band': None, 'ic': 0.0, 't_stat': 0.0}
        try:
            df = self.prepare(target_close, driver_closes)
            if len(df) < c['min_obs'] + 2 * c['refit_every']:
                rec['reasons'].append(f"only {len(df)} aligned rows (need {c['min_obs'] + 2 * c['refit_every']})")
                return rec
            live = self._fit_all(df.tail(c['window']))
            oos, diag = self.walk_forward(df)
            fwd = target_close.pct_change().shift(-1).reindex(oos.index)
            val = SignalValidator().validate(oos.dropna(), fwd)
            rec.update({'coint_p': live['coint_p'], 'half_life': live['half_life'], 'ecm_t': live['ecm_t'],
                        'ic': val['ic'], 't_stat': val['t_stat'], 'n_oos': val['n']})
            if live['coint_p'] > c['coint_p']:
                rec['reasons'].append(f"Engle-Granger p={live['coint_p']:.3f} > {c['coint_p']}")
            if not (c['hl_min'] <= live['half_life'] <= c['hl_max']):
                rec['reasons'].append(f"half-life {live['half_life']:.1f}d outside [{c['hl_min']}, {c['hl_max']}]")
            if not (live['ecm_g'] < 0 and live['ecm_t'] <= c['ecm_t_max']):
                rec['reasons'].append(f"ECM adjustment t={live['ecm_t']:.2f} (need <= {c['ecm_t_max']})")
            if not val['validated']:
                rec['reasons'].append(f"walk-forward OOS IC {val['ic']:+.3f}, t={val['t_stat']:+.1f} failed validation")
            rec['validated'] = not rec['reasons']
            rec['confidence'] = float(val['confidence']) if rec['validated'] else 0.0
            z_series = (live['ect'] - live['ect_mu']) / live['ect_sd']
            rec['z'] = float(z_series.iloc[-1])
            if np.isfinite(live['phi']) and 0 < live['phi'] < 1:
                cost_z = (c['one_way_cost_bps'] / 1e4) / live['ect_sd']
                band = OUSwitching().solve(live['phi'], cost_z)
                rec['band'] = {k: band[k] for k in ('entry', 'exit')}
                rec['state'] = int(OUSwitching.apply_band(z_series.values, band['entry'], band['exit'])[-1])
            else:
                rec['state'] = 0
            raw = float(np.clip(-rec['z'] / 2.0, -1, 1))
            rec['value'] = raw if rec['state'] != 0 and np.sign(raw) == rec['state'] else 0.0
            rec['halted'] = self.event_active(asof)
            if rec['halted']:
                rec['reasons'].append('inside an EU-ETS/MSR event window — halted')
            rec['elasticities'] = {k: float(b / s) for k, b, s in zip(df.columns[1:], live['params']['beta'], live['params']['xsd'])}
        except Exception as e:
            rec['reasons'].append(f'engine error: {e}')
        return rec

class SparkSpreadEngine:
    def __init__(self, cfg=None):
        self.cfg = dict(ALPHA_CONFIG['spark_spread'])
        if cfg:
            self.cfg.update(cfg)

    # -------------------------------------------------------------- pricing
    @staticmethod
    def fuel_basket(Fg, Fc, hg, hc, sg, sc, rho_gc, se, rho_eg, rho_ec):
        Ff = hg * Fg + hc * Fc
        wg, wc = hg * Fg / Ff, hc * Fc / Ff
        var_f = wg ** 2 * sg ** 2 + wc ** 2 * sc ** 2 + 2 * wg * wc * rho_gc * sg * sc
        sf = float(np.sqrt(max(var_f, 1e-12)))
        rho_ef = float(np.clip((wg * sg * rho_eg + wc * sc * rho_ec) / sf, -0.999, 0.999))
        return Ff, sf, rho_ef

    @staticmethod
    def kirk_call(Fe, Ff, K, se, sf, rho, T, r=0.0):
        """Call on (F_e - F_f - K). K=0 -> Margrabe."""
        if T <= 0:
            return float(max(Fe - Ff - K, 0.0))
        w = Ff / (Ff + K)
        s_eff = float(np.sqrt(max(se ** 2 - 2 * rho * se * sf * w + (sf * w) ** 2, 1e-12)))
        d1 = (np.log(Fe / (Ff + K)) + 0.5 * s_eff ** 2 * T) / (s_eff * np.sqrt(T))
        d2 = d1 - s_eff * np.sqrt(T)
        return float(np.exp(-r * T) * (Fe * norm.cdf(d1) - (Ff + K) * norm.cdf(d2)))

    def clean_spark_call(self, Fe, Fg, Fc, hg, hc, K, se, sg, sc, rho_eg, rho_ec, rho_gc, T, r=0.0):
        if hc * Fc <= 0:                                  # no carbon leg (US): plain gas leg
            Ff, sf, rho_ef = hg * Fg, sg, rho_eg
        else:
            Ff, sf, rho_ef = self.fuel_basket(Fg, Fc, hg, hc, sg, sc, rho_gc, se, rho_eg, rho_ec)
        return self.kirk_call(Fe, Ff, K, se, sf, rho_ef, T, r)

    @staticmethod
    def mc_clean_spark_call(Fe, Fg, Fc, hg, hc, K, se, sg, sc, rho_eg, rho_ec, rho_gc, T, r=0.0, n=400000, seed=11):
        """Independent Monte Carlo price on correlated GBM (forwards are martingales)."""
        C = np.array([[1, rho_eg, rho_ec], [rho_eg, 1, rho_gc], [rho_ec, rho_gc, 1]], dtype=float)
        L = np.linalg.cholesky(C)
        Z = np.random.default_rng(seed).normal(size=(n, 3)) @ L.T
        s = np.array([se, sg, sc])
        S = np.array([Fe, Fg, Fc]) * np.exp(-0.5 * s ** 2 * T + s * np.sqrt(T) * Z)
        pay = np.maximum(S[:, 0] - hg * S[:, 1] - hc * S[:, 2] - K, 0.0)
        disc = np.exp(-r * T)
        return float(disc * pay.mean()), float(disc * pay.std() / np.sqrt(n))

    def greeks(self, Fe, Fg, Fc, hg, hc, K, se, sg, sc, rho_eg, rho_ec, rho_gc, T, r=0.0, bump=0.01):
        """Central finite-difference deltas: $ per $ move in each forward. For a long spark-spread
        position hedge with -delta_g gas and -delta_c carbon per unit of power delta."""
        f = lambda e, g, c: self.clean_spark_call(e, g, c, hg, hc, K, se, sg, sc, rho_eg, rho_ec, rho_gc, T, r)
        d = {}
        for name, (e, g, c) in {'power': (1, 0, 0), 'gas': (0, 1, 0), 'carbon': (0, 0, 1)}.items():
            up = f(Fe * (1 + bump * e), Fg * (1 + bump * g), Fc * (1 + bump * c))
            dn = f(Fe * (1 - bump * e), Fg * (1 - bump * g), Fc * (1 - bump * c))
            base = {'power': Fe, 'gas': Fg, 'carbon': Fc}[name]
            d[name] = (up - dn) / (2 * bump * base) if base > 0 else 0.0
        return d

    @staticmethod
    def intrinsic(Pe, Pg, Pc, hg, hc, K):
        return Pe - hg * Pg - hc * Pc - K

    # --------------------------------------------------------------- signal
    @staticmethod
    def load_power_series(path):
        """date,power[,gas][,carbon] CSV -> DataFrame indexed by date, or None if absent/unusable."""
        try:
            df = pd.read_csv(path, parse_dates=['date']).set_index('date').sort_index()
            return df if 'power' in df.columns and len(df) >= 60 else None
        except Exception:
            return None

    def spark_series(self, power_df, gas_close=None):
        c = self.cfg
        gas = power_df['gas'] if 'gas' in power_df.columns else gas_close
        if gas is None:
            return None
        carbon = power_df['carbon'] if 'carbon' in power_df.columns else 0.0
        df = pd.concat([power_df['power'], gas.reindex(power_df.index).ffill(limit=3)], axis=1, keys=['p', 'g'])
        if not isinstance(carbon, float):
            df['c'] = carbon
        else:
            df['c'] = 0.0
        df = df.dropna()
        return self.intrinsic(df['p'], df['g'], df['c'], c['heat_rate'], c['carbon_intensity'], c['strike_K'])

    def build_signals(self, power_df, gas_close, target_closes):
        """{ticker: {'value','validated','confidence','ic','t_stat'}} -- {} if there is no data."""
        c = self.cfg
        out = {}
        if power_df is None:
            return out
        spread = self.spark_series(power_df, gas_close)
        if spread is None or len(spread) < c['window'] + 60:
            return out
        z = (spread - spread.rolling(c['window']).mean()) / (spread.rolling(c['window']).std() + 1e-8)
        sig = np.clip(z / 2.0, -1, 1)
        for t in c['targets']:
            close = target_closes.get(t)
            if close is None or len(close) < 120:
                continue
            fwd = close.pct_change().shift(-1)
            val = SignalValidator().validate(sig.dropna(), fwd.reindex(sig.dropna().index))
            last = float(sig.iloc[-1]) if np.isfinite(sig.iloc[-1]) else 0.0
            out[t] = {'value': last, 'validated': bool(val['validated']), 'confidence': float(val['confidence']),
                      'ic': val['ic'], 't_stat': val['t_stat'], 'z': float(z.iloc[-1])}
        return out

def build_alpha_context(history, client=None, extra_fetch=None, asof=None):
    """history: {ticker: daily Close Series} already downloaded for the main universe.
    extra_fetch(tickers, years) -> {ticker: Series} (defaults to build_price_history)."""
    fetch = extra_fetch or build_price_history
    cfg = ALPHA_CONFIG
    ctx = {'carry': {}, 'carbon': {}, 'spark': {}, 'letf_lines': [], 'status': []}

    def note(msg):
        ctx['status'].append(msg)
        print(f"  {msg}")

    print("Alpha stack: evaluating strategies 1-5 on fresh history...")
    # ---- 1. roll yield -------------------------------------------------------
    if cfg['roll_yield']['enabled']:
        eng = RollYieldEngine()
        for etf, spec in eng.FUTURES_MAP.items():
            if etf not in history:
                continue
            try:
                info = None
                ry = eng.roll_yield_from_curve(eng.fetch_curve(etf, asof))
                if ry is not None:
                    info = {'carry_ann': ry, 'source': 'curve'}
                alt = spec['alt']
                if alt and alt in history:
                    if info is None:
                        info = eng.proxy_carry(history[etf], history[alt])
                    if info is not None:
                        info['beta_alt'] = eng.beta_to_front(history[etf], history[alt])
                if info is None:
                    note(f"[ROLL] {etf}: no curve and no strip proxy — overlay inactive")
                else:
                    ctx['carry'][etf] = info
                    extra = f", t={info['t_stat']:+.1f}" if info.get('source') == 'proxy' else ''
                    note(f"[ROLL] {etf}: carry {info['carry_ann']:+.1%}/yr via {info['source']}{extra}"
                         + (f", {alt} beta {info['beta_alt']:.2f}" if info.get('beta_alt') is not None else ''))
            except Exception as e:
                note(f"[ROLL] {etf}: error {e}")
    # ---- 3. carbon / energy equilibrium ---------------------------------------
    cc = cfg['carbon_ect']
    if cc['enabled']:
        try:
            if cc['target'] not in history:
                note(f"[CARBON] {cc['target']} not in price history — abstaining")
            else:
                drivers = fetch(cc['drivers'], years=6)
                if len(drivers) < len(cc['drivers']):
                    note(f"[CARBON] missing drivers {sorted(set(cc['drivers']) - set(drivers))} — abstaining")
                else:
                    rec = CarbonEquilibriumEngine().evaluate(history[cc['target']], drivers, asof)
                    ctx['carbon'][cc['target']] = rec
                    if rec['validated']:
                        note(f"[CARBON] {cc['target']} VALIDATED | z={rec['z']:+.2f} state={rec['state']:+d} value={rec['value']:+.2f} "
                             f"| EG p={rec['coint_p']:.3f} HL={rec['half_life']:.0f}d ECM t={rec['ecm_t']:.1f} OOS IC {rec['ic']:+.3f} (t={rec['t_stat']:+.1f})"
                             + (" | HALTED (event window)" if rec['halted'] else ""))
                    else:
                        note(f"[CARBON] {cc['target']} not validated — {'; '.join(rec['reasons']) or 'unknown'}")
        except Exception as e:
            note(f"[CARBON] error {e}")
    # ---- 4. spark spread (data-gated) -----------------------------------------
    sc = cfg['spark_spread']
    if sc['enabled']:
        try:
            eng = SparkSpreadEngine()
            pdf = eng.load_power_series(sc['power_csv'])
            if pdf is None:
                note(f"[SPARK] no usable {sc['power_csv']} (needs date,power columns, >=60 rows) — abstaining")
            else:
                gas = None if 'gas' in pdf.columns else fetch(['NG=F'], years=3).get('NG=F')
                ctx['spark'] = eng.build_signals(pdf, gas, {t: history[t] for t in sc['targets'] if t in history})
                for t, s in ctx['spark'].items():
                    note(f"[SPARK] {t}: value {s['value']:+.2f} z={s['z']:+.2f} | OOS IC {s['ic']:+.3f} (t={s['t_stat']:+.1f}) "
                         f"{'VALIDATED' if s['validated'] else 'not validated'}")
        except Exception as e:
            note(f"[SPARK] error {e}")
    # ---- 2. LETF double-short: SHADOW ledger only -----------------------------
    lc = cfg['letf_decay']
    if lc['enabled']:
        try:
            legs = sorted({t for a, b, _ in lc['pairs'] for t in (a, b)})
            ctx['letf_lines'] = DoubleShortSleeve().ledger_lines(fetch(legs, years=lc['history_years']), client)
        except Exception as e:
            note(f"[LETF] error {e}")
    return ctx


class AlphaStackTrader(MultiAssetClimateTrader):
    def __init__(self, *args, alpha_ctx=None, history=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha_ctx = alpha_ctx or {}
        self.history = history or {}
        self.roll = RollYieldEngine()
        self.cross_hedger = CrossHedger()
        self._letf_printed = False

    # ------------------------------------------------------------- signals
    def collect_signals(self, ticker, info):
        sigs = super().collect_signals(ticker, info)
        c = self.alpha_ctx.get('carbon', {}).get(ticker)
        if c:
            sigs['carbon_ect'] = {'value': float(c['value']), 'validated': bool(c['validated'] and not c['halted']),
                                  'confidence': float(c['confidence'])}
        s = self.alpha_ctx.get('spark', {}).get(ticker)
        if s:
            sigs['spark'] = {'value': float(s['value']), 'validated': bool(s['validated']), 'confidence': float(s['confidence'])}
        return sigs

    # ------------------------------------------------- strategy 1 overlay
    def _close_alt_if_held(self, ticker, stock_pos, why):
        alt = RollYieldEngine.FUTURES_MAP.get(ticker, {}).get('alt')
        if alt and stock_pos.get(alt, 0.0) > 0:
            self._submit_stock_order(alt, OrderSide.SELL, stock_pos[alt], why)

    def _act_on_signal(self, ticker, info, score, decision, stock_pos, option_pos, allow_short):
        if ticker in RollYieldEngine.FUTURES_MAP and ALPHA_CONFIG['roll_yield']['enabled']:
            if score <= 0:
                self._close_alt_if_held(ticker, stock_pos, 'bearish: closing strip-ETF substitute')
            else:
                d = self.roll.decide(ticker, score, self.alpha_ctx.get('carry', {}).get(ticker))
                print(f"    [ROLL] {ticker}: {d['why']}")
                orig_qty = self.max_qty_per_trade
                self.max_qty_per_trade = max(1, int(round(orig_qty * d['size_mult'])))
                try:
                    if d['action'] == 'substitute':
                        held_front = stock_pos.get(ticker, 0.0)
                        if held_front > 0:
                            self._submit_stock_order(ticker, OrderSide.SELL, held_front, f"roll overlay: moving to {d['symbol']}")
                        return super()._act_on_signal(d['symbol'], EXPANDED_UNIVERSE.get(d['symbol'], info), score,
                                                      decision, stock_pos, option_pos, allow_short)
                    self._close_alt_if_held(ticker, stock_pos, 'roll overlay: carry acceptable, back to front ETF')
                    return super()._act_on_signal(ticker, info, score, decision, stock_pos, option_pos, allow_short)
                finally:
                    self.max_qty_per_trade = orig_qty
        return super()._act_on_signal(ticker, info, score, decision, stock_pos, option_pos, allow_short)

    # ---------------------------------------------- strategy 5 cross-hedge
    def _positions_snapshot(self):
        stock, options = super()._positions_snapshot()
        if stock is not None and getattr(self, '_hide_xhedge', False):
            # KOLD/SCO are energy inverse ETFs, not market beta: the SPY-beta layer must not read them as core longs.
            stock = {t: q for t, q in stock.items() if t not in set(ALPHA_CONFIG['partial_hedge']['hedge_map'].values())}
        return stock, options

    def _check_and_place_hedge(self, can_trade=True):
        self._hide_xhedge = True
        try:
            super()._check_and_place_hedge(can_trade)
        finally:
            self._hide_xhedge = False
        if not ALPHA_CONFIG['partial_hedge']['enabled']:
            return
        try:
            self._cross_hedge(can_trade)
        except Exception as e:
            print(f"  [XHEDGE] skipped: {e}")

    def _cross_hedge(self, can_trade):
        h = ALPHA_CONFIG['partial_hedge']
        stock_pos, _ = self._positions_snapshot()
        if stock_pos is None:
            print("  [XHEDGE] positions unavailable — no evaluation this scan.")
            return
        pv = float(self.client.get_account().portfolio_value)
        inst = sorted(set(h['hedge_map'].values()))
        prices = {t: self._last_price(t) for t in set(stock_pos) | set(inst)}
        prices = {t: p for t, p in prices.items() if p}
        skip = set(inst) | set(self.hedger.HEDGE_SHARES)
        notionals = {t: q * prices[t] for t, q in stock_pos.items() if t in prices and t not in skip}
        held = {s: stock_pos.get(s, 0.0) * prices.get(s, 0.0) for s in inst}
        cols = (set(notionals) | set(inst)) & set(self.history)
        rets = pd.DataFrame({t: self.history[t].pct_change() for t in cols})
        plan = self.cross_hedger.plan(notionals, rets, pv, held)
        print(f"  [XHEDGE] {plan['reason']} | lambda={plan['lambda']:.2f} | 1d CVaR95 ${plan['cvar_unhedged']:,.0f}"
              f" -> ${plan['cvar_hedged']:,.0f} (budget ${plan['budget']:,.0f})"
              + (f" | decay cost ~${plan['decay_cost_ann']:,.0f}/yr" if plan['targets'] else '')
              + (" | BUDGET BREACHED" if plan['breached'] else ''))
        if not can_trade:
            return
        band = h['rebalance_band']
        for sym in inst:
            p = prices.get(sym)
            if not p:
                continue
            tgt_sh, held_sh = plan['targets'].get(sym, 0.0) / p, stock_pos.get(sym, 0.0)
            if tgt_sh >= 1 and tgt_sh - held_sh >= max(1.0, band * tgt_sh):
                self._submit_stock_order(sym, OrderSide.BUY, int(tgt_sh - held_sh), f"cross-hedge | lambda={plan['lambda']:.2f}")
            elif held_sh > 0 and held_sh > (1 + band) * tgt_sh + 1:
                self._submit_stock_order(sym, OrderSide.SELL, int(held_sh - tgt_sh), "cross-hedge trim/unwind")

    # ----------------------------------------------------------------- scan
    def evaluate_and_trade_multi_asset(self, score_threshold=0.3):
        super().evaluate_and_trade_multi_asset(score_threshold)
        if not self._letf_printed:
            self._letf_printed = True
            if self.alpha_ctx.get('letf_lines'):
                print("  [LETF double-short — SHADOW ledger, no orders placed]")
                for line in self.alpha_ctx['letf_lines']:
                    print(line)

def run_alpha_selftests(verbose=True):
    """Fast, offline, deterministic. Returns (all_ok, {name: (ok, detail)})."""
    results = {}

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f'raised {type(e).__name__}: {e}'
        results[name] = (bool(ok), detail)
        if verbose:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")

    def t_roll():
        e = RollYieldEngine()
        t1 = pd.Timestamp('2026-11-20'); t2 = t1 + pd.Timedelta(days=30)
        ry = e.roll_yield_from_curve([(t1, 100.0), (t2, 102.0)])
        exact = float(np.log(100 / 102) / (30 / 365))
        back = e.roll_yield_from_curve([(t1, 102.0), (t2, 100.0)])
        d1 = e.decide('UNG', 0.6, {'carry_ann': -0.12, 'source': 'curve', 'beta_alt': 0.6})
        d2 = e.decide('UNG', 0.6, {'carry_ann': -0.075, 'source': 'curve', 'beta_alt': 0.6})
        d3 = e.decide('UNG', 0.6, {'carry_ann': -0.02, 'source': 'curve'})
        d4 = e.decide('CORN', 0.6, {'carry_ann': -0.30, 'source': 'curve'})
        d5 = e.decide('UNG', 0.6, {'carry_ann': -0.30, 'source': 'proxy', 't_stat': 0.4, 'beta_alt': 0.6})
        d6 = e.decide('UNG', -0.6, {'carry_ann': -0.30, 'source': 'curve', 'beta_alt': 0.6})
        ok = (abs(ry - exact) < 1e-12 and back > 0 and d1['action'] == 'substitute' and d1['symbol'] == 'UNL'
              and d2['action'] == 'haircut' and 0.25 < d2['size_mult'] < 1 and d3['action'] == 'proceed'
              and d4['action'] == 'haircut' and abs(d4['size_mult'] - 0.25) < 1e-9
              and d5['action'] == 'proceed' and d6['action'] == 'proceed')
        return ok, f"curve roll yield {ry:+.4f} (exact {exact:+.4f}); overlay branches substitute/haircut/proceed correct"

    def t_letf():
        g = np.random.default_rng(1)
        ex, ap = [], []
        for _ in range(600):
            r = np.exp(g.normal(0, 0.02, 20) - 0.0002) - 1
            ex.append(LETFDecay.pair_payoff_exact(r)); ap.append(LETFDecay.pair_payoff_second_order(r))
        corr = float(np.corrcoef(ex, ap)[0, 1])
        chop = LETFDecay.pair_payoff_exact(np.tile([0.03, -0.0291], 10))
        trend = LETFDecay.pair_payoff_exact(np.full(20, 0.0045))
        ok = corr > 0.99 and chop > 0 > trend and abs(LETFDecay.expected_payoff_gbm(0.0, 1.0)) < 1e-12 \
            and LETFDecay.expected_payoff_gbm(0.3, 0.25) < 0
        return ok, f"Eq.1 corr {corr:.4f}; chop payoff {chop:+.3f} > 0 > trend payoff {trend:+.3f}; E[payoff]=0 at mu=0 (no free lunch)"

    def t_letf_bt():
        def under(n, persistent, seed):
            g = np.random.default_rng(seed); r = np.zeros(n); i = 0; prev = 0.0
            while i < n:
                L, chop = int(g.integers(40, 80)), g.random() < 0.5
                for j in range(i, min(i + L, n)):
                    eps = g.normal(0, 0.02 if persistent else 0.025)
                    r[j] = (-0.7 * prev + eps) if (persistent and chop) else ((0.0045 + 0.3 * prev + eps * 0.5) if persistent else eps)
                    prev = r[j]
                i += L
            r = np.clip(r, -0.3, 0.3)
            return pd.Series(100 * np.exp(np.cumsum(np.log1p(r))), index=pd.bdate_range('2018-01-01', periods=n))
        bt, tot = DoubleShortBacktester(), {}
        for name, pers in (('rw', False), ('regime', True)):
            vals = []
            for seed in range(3):
                u = under(1500, pers, seed)
                out, tr = bt.run(LETFDecay.build_letf(u, 2.0), LETFDecay.build_letf(u, -2.0))
                vals.append(bt.metrics(out, tr)['Total Return (%)'])
            tot[name] = float(np.mean(vals))
        return tot['rw'] < 0 < tot['regime'], f"random walk mean return {tot['rw']:+.0f}% (<0: no free lunch) vs persistent-regime {tot['regime']:+.0f}% (>0)"

    def t_spark():
        e = SparkSpreadEngine()
        b = dict(Fe=110., Fg=35., Fc=70., hg=2.0, hc=0.37, K=5., se=0.55, sg=0.50, sc=0.40, rho_eg=0.8, rho_ec=0.5, rho_gc=0.6, T=0.5, r=0.03)
        k = e.clean_spark_call(**b); m, se_ = e.mc_clean_spark_call(**b, n=200000)
        s = np.sqrt(0.55 ** 2 - 2 * 0.8 * 0.55 * 0.50 + 0.50 ** 2)
        d1 = (np.log(110 / 80) + 0.5 * s * s * 0.5) / (s * np.sqrt(0.5))
        marg = float(np.exp(-0.03 * 0.5) * (110 * norm.cdf(d1) - 80 * norm.cdf(d1 - s * np.sqrt(0.5))))
        k0 = e.clean_spark_call(**{**b, 'Fc': 0.0, 'hc': 0.0, 'K': 0.0, 'Fg': 40.0})
        gk = e.greeks(**b)
        ok = abs(k - m) <= max(4 * se_, 0.015 * m) and abs(k0 - marg) < 1e-6 and gk['power'] > 0 > gk['gas'] and gk['carbon'] < 0
        return ok, f"Kirk {k:.2f} vs MC {m:.2f} ({(k - m) / m:+.2%}); Margrabe exact to 1e-6; deltas power {gk['power']:+.2f} gas {gk['gas']:+.2f} carbon {gk['carbon']:+.2f}"

    def t_ou():
        ou, res = OUSwitching(), {}
        for c in (0.02, 0.1, 0.4):
            res[c] = ou.solve(0.97, c)
        e = [res[c]['entry'] for c in res]
        ok = all(res[c]['converged'] and res[c]['entry'] < res[c]['exit'] for c in res) and e[0] > e[1] > e[2] and e[2] < -0.5
        st = OUSwitching.apply_band(np.array([0, -1.5, -0.4, 0.7, 1.7, 0.0]), -1.2, 0.5).tolist()
        return ok and st == [0, 1, 1, 0, -1, -1], f"entry bands {', '.join(f'{x:+.2f}' for x in e)} widen with cost; band replay {st}"

    def t_carbon():
        def synth(seed, coint, n=800):
            g = np.random.default_rng(seed); idx = pd.bdate_range('2021-01-01', periods=n)
            gas = np.cumsum(g.normal(0.0002, 0.03, n)) + np.log(40); oil = np.cumsum(g.normal(0.0001, 0.018, n)) + np.log(80)
            fx = np.cumsum(g.normal(0, 0.004, n)) + np.log(1.08)
            if coint:
                dev = np.zeros(n)
                for t in range(1, n):
                    dev[t] = 0.95 * dev[t - 1] + g.normal(0, 0.012)
                y = np.log(25) + 0.25 * (gas - np.log(40)) + 0.15 * (oil - np.log(80)) + 0.8 * (fx - np.log(1.08)) + dev
            else:
                y = np.cumsum(g.normal(0, 0.015, n)) + np.log(25)
            return (pd.Series(np.exp(y), index=idx), {'TTF=F': pd.Series(np.exp(gas), index=idx),
                    'BZ=F': pd.Series(np.exp(oil), index=idx), 'EURUSD=X': pd.Series(np.exp(fx), index=idx)})
        eng = CarbonEquilibriumEngine()
        px, drv = synth(3, True)
        df = eng.prepare(px, drv)
        s1, _ = eng.walk_forward(df)
        df2 = df.copy()
        df2.iloc[-120:] = df2.iloc[-120:] + np.random.default_rng(9).normal(0, 0.5, df2.iloc[-120:].shape)
        s2, _ = eng.walk_forward(df2)
        cut = len(df) - 120
        same = bool(np.allclose(s1.iloc[:cut].fillna(9).values, s2.iloc[:cut].fillna(9).values))
        fit = eng._fit_all(df.tail(504))
        el = fit['params']['beta'] / fit['params']['xsd']
        px0, drv0 = synth(21, False)
        null_rec = eng.evaluate(px0, drv0)
        ok = same and abs(el[2] - 0.8) < 0.25 and not null_rec['validated']
        return ok, (f"walk-forward has no look-ahead={same}; FX elasticity {el[2]:.2f} (true 0.80); "
                    f"unrelated random walk validated={null_rec['validated']} (must be False)")

    def t_hedge():
        g = np.random.default_rng(4); n = 300
        r = g.normal(0, 0.03, n)
        rets = pd.DataFrame({'UNG': r, 'KOLD': -2 * r + g.normal(0, 0.01, n), 'SCO': g.normal(0, 0.03, n)})
        ch = CrossHedger({'cvar_budget_pct': 0.010})
        tight = ch.plan({'UNG': 20000.0}, rets, 100000.0)
        loose = CrossHedger({'cvar_budget_pct': 0.50}).plan({'UNG': 20000.0}, rets, 100000.0)
        wrong = ch.plan({'UNG': 20000.0}, pd.DataFrame({'UNG': r, 'KOLD': 2 * r + g.normal(0, 0.01, n)}), 100000.0)
        h_full = tight['targets'].get('KOLD', 0) / max(tight['lambda'], 1e-9)
        ok = (tight['lambda'] > 0 and tight['cvar_hedged'] < tight['cvar_unhedged'] and abs(h_full - 10000.0) < 1500.0
              and loose['lambda'] == 0.0 and not wrong['targets'])
        return ok, (f"lambda {tight['lambda']:.2f} cuts CVaR ${tight['cvar_unhedged']:,.0f}->${tight['cvar_hedged']:,.0f}; "
                    f"min-var hedge ${h_full:,.0f} (theory ~$10,000); loose budget -> lambda 0; positively-correlated instrument rejected")

    def t_arbiter():
        a = SignalArbiter()
        d = a.resolve({'carbon_ect': {'value': 0.6, 'validated': True, 'confidence': 0.7},
                       'spark': {'value': 0.5, 'validated': False, 'confidence': 0.0}})
        ok = 'carbon_ect' in a.PRIORITY and 'spark' in a.PRIORITY and d['action'] == 'long' and d['rule'] == 'SINGLE_VALIDATED' \
            and any(n == 'spark' for n, _ in d['ignored'])
        return ok, f"new families registered; validated carbon_ect trades alone ({d['rule']}), unvalidated spark ignored"

    for name, fn in (('roll_yield', t_roll), ('letf_identity', t_letf), ('letf_backtest_honesty', t_letf_bt),
                     ('spark_pricing', t_spark), ('ou_switching', t_ou), ('carbon_engine', t_carbon),
                     ('cross_hedger', t_hedge), ('arbiter_families', t_arbiter)):
        check(name, fn)
    all_ok = all(ok for ok, _ in results.values())
    if verbose:
        print(f"  => {'ALL ALPHA SELF-TESTS PASSED' if all_ok else 'SELF-TEST FAILURE — do not deploy'}")
    return all_ok, results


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
        print(f"Universe: {list(EXPANDED_UNIVERSE.keys())}")
        try:
            self.start_equity = float(self.client.get_account().portfolio_value)
        except Exception:
            self.start_equity = 0.0
        self.notify_main.post(f"🚀 **Trading window started** | Universe: {list(EXPANDED_UNIVERSE.keys())} "
                              f"| Starting equity: ${self.start_equity:,.2f}")
        if self.control.enabled:
            snap = self.snapshot()
            if snap:
                self.control.open_panel(self._panel_text(snap))
        else:
            print("  ℹ [CONTROL] DISCORD_CONTROL_WEBHOOK_URL not set — no liquidation panel this run.")

        end_time = time.time() + hours * 3600
        next_scan = 0.0
        try:
            while time.time() < end_time:
                if time.time() >= next_scan:
                    scan_started = time.time()
                    try:
                        self.trader.evaluate_and_trade_multi_asset()
                    except Exception as e:
                        print(f"  [SCAN FAILED] {e} — continuing to next scan, not crashing the window.")
                    self.report(f"Scan {datetime.now().strftime('%H:%M:%S')}")
                    next_scan = scan_started + scan_interval_seconds

                request = self._control_tick()
                if request and self.liquidate(request):
                    break

                remaining = end_time - time.time()
                if remaining <= 0:
                    break
                time.sleep(max(0.0, min(self.poll_seconds, remaining, next_scan - time.time())))
        finally:
            if self.liquidated:
                print("Window ending early (liquidated on request).")
            else:
                print("Window ending. Flattening portfolio...")
                try:
                    self.client.close_all_positions(cancel_orders=True)
                    print("Portfolio flattened. Cloud worker shutting down cleanly.")
                except Exception as e:
                    print(f"  [FLATTEN FAILED] {e} -- check open positions manually in the Alpaca dashboard.")
            self.trader.poll_order_fills()
            final = self.report("Final (post-flatten)")
            if final and self.control.message_id:
                how = (f"liquidated at {self.liquidated['at']} UTC by {self.liquidated['user']} "
                       f"({self.LIQUIDATE_LABELS[self.liquidated['kind']]})" if self.liquidated
                       else "window ended, portfolio flattened")
                self.control.update_panel(self._panel_text(final, status=f"ENDED — {how}"))
            self.notify_main.post("🛑 **Trading window ended** — "
                                  + ("liquidated early on request." if self.liquidated else "portfolio flattened."))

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


def run_alpha_from_env(client, hours=5.5, scan_interval_seconds=3600, poll_seconds=60):
    import signal
    main_hook = DiscordWebhook(os.getenv('DISCORD_WEBHOOK_URL'))
    log_hook = DiscordWebhook(os.getenv('DISCORD_LOG_WEBHOOK_URL'))
    control = LiquidationControl(DiscordWebhook(os.getenv('DISCORD_CONTROL_WEBHOOK_URL')),
                                 os.getenv('DISCORD_BOT_TOKEN'), os.getenv('DISCORD_ALLOWED_USER_IDS'))
    log_stream = DiscordLogStream(log_hook)

    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt()
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:
        pass

    log_stream.start()
    try:
        print(f"Alpha-stack cloud window started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print("Alpha self-tests (the bot refuses to trade if any fail):")
        ok, results = run_alpha_selftests()
        if not ok:
            bad = [n for n, (passed, _) in results.items() if not passed]
            main_hook.post(f"🚫 **Self-test failure — NOT trading this window**: {bad}")
            raise SystemExit(2)
        print("Downloading price history (signals, validation, stat-arb, betas, hedges all use it)...")
        history = build_price_history(sorted(set(EXPANDED_UNIVERSE) | set(ALPHA_AUX_TICKERS)))
        signal_tickers = {t for t, i in EXPANDED_UNIVERSE.items() if i['asset_class'] != 'hedge_only'}
        book = PriceSignalBook({t: s for t, s in history.items() if t in EXPANDED_UNIVERSE})
        book.validate_all(signal_tickers)
        print("Price-signal validation (rank-IC vs next-day return; VALID = allowed to trade on its own):")
        for line in book.summary_lines():
            print(line)
        stat_arb_signals, stat_arb_meta = build_live_stat_arb_signals(history)
        hedger = BetaNeutralHedger()
        betas = hedger.estimate_betas({t: s for t, s in history.items() if t in EXPANDED_UNIVERSE})
        print(f"Hedge betas vs SPY (shrunk): { {t: round(b, 2) for t, b in betas.items()} }")
        ctx = build_alpha_context(history, client)
        n_valid = sum(r['validated'] for recs in book.validation.values() for r in recs.values())
        weather_valid = [t for t, d in DIRECTION_MAP.items() if d.get('direction_sign') and d.get('confidence', 0) >= MultiAssetClimateTrader.MIN_WEATHER_CONFIDENCE]
        carbon_ok = [t for t, r in ctx['carbon'].items() if r['validated']]
        spark_ok = [t for t, r in ctx['spark'].items() if r['validated']]
        main_hook.post(f"🧭 **Signal status** | validated price signals: {n_valid} | weather-validated: {weather_valid or 'none'} "
                       f"| cointegrated: {sorted(stat_arb_meta) or 'none'} | carbon_ect: {carbon_ok or 'none'} | spark: {spark_ok or 'none'} "
                       f"| carry known for: {sorted(ctx['carry']) or 'none'}")
        trader = AlphaStackTrader(
            client, MultiSignalEngine(OptionsAwarePricingEngine(), anomaly_predictor=None),
            hedger, DIRECTION_MAP, stat_arb_signals=stat_arb_signals, stat_arb_meta=stat_arb_meta,
            price_book=book, betas=betas, notifier=main_hook.post,
            api_key=os.getenv('ALPACA_API_KEY'), api_secret=os.getenv('ALPACA_SECRET_KEY'),
            alpha_ctx=ctx, history=history)
        CloudRunner(client, trader, main_hook, control, poll_seconds).run(hours, scan_interval_seconds)
    finally:
        log_stream.stop()


OPTIONS_API_AVAILABLE = probe_options_api_surface()

if __name__ == "__main__":
    if client is None:
        raise SystemExit('ALPACA_API_KEY / ALPACA_SECRET_KEY are not set')
    run_alpha_from_env(client, hours=float(os.getenv('WINDOW_HOURS') or '1.0833'))
