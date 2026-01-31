"""
================================================================================
GEODESIC RQA TRADING SYSTEM - PRODUCTION VERSION
================================================================================
Features:
- Real market data via yfinance
- Walk-forward validation
- Multi-asset support
- Interactive 3D manifold visualization
- Professional HTML dashboard
- Advanced performance analytics
================================================================================
"""

import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import warnings
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.manifold import Isomap
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

# Try to import yfinance, fall back to synthetic if not available
try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False
    print("⚠️  yfinance not available. Install with: pip install yfinance")

warnings.filterwarnings('ignore')
np.random.seed(42)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class TradingConfig:
    """Production configuration with all optimizations."""

    # Data parameters
    ticker: str = 'SPY'
    start_date: str = '2015-01-01'
    end_date: str = '2024-12-31'
    interval: str = '1d'

    # Manifold learning
    n_neighbors: int = 15
    n_components: int = 3

    # RQA parameters
    rqa_window: int = 50
    rqa_threshold_percentile: float = 10.0
    l_min: int = 2
    v_min: int = 2

    # Trading thresholds (adaptive percentiles)
    tt_entry_percentile: float = 90.0
    tt_exit_percentile: float = 50.0
    lam_filter_percentile: float = 70.0
    det_min_percentile: float = 60.0

    # Risk management
    position_size: float = 0.95
    stop_loss: float = 0.05
    trailing_stop: Optional[float] = None  # e.g., 0.03 for 3%
    max_holding_days: Optional[int] = 60
    commission: float = 0.001
    slippage: float = 0.0005

    # Walk-forward validation
    use_walk_forward: bool = False
    train_window_years: int = 3
    test_window_months: int = 6

    # Multi-asset
    tickers_multi: List[str] = None

    # Visualization
    create_html_dashboard: bool = True
    create_3d_manifold: bool = True

    # Output
    output_dir: str = 'production_results'
    save_intermediate: bool = True

    def __post_init__(self):
        if self.tickers_multi is None:
            self.tickers_multi = ['SPY']

# ============================================================================
# DATA ACQUISITION
# ============================================================================

def download_real_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download real market data via yfinance."""
    logger.info(f"Downloading {ticker} from {start} to {end}")

    if not HAS_YFINANCE:
        raise ImportError("yfinance required for real data. Install: pip install yfinance")

    try:
        data = yf.download(ticker, start=start, end=end, 
                          auto_adjust=True, progress=False)

        # Flatten MultiIndex if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Ensure we have required columns
        required = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in data.columns for col in required):
            raise ValueError(f"Missing required columns: {required}")

        logger.info(f"Downloaded {len(data)} bars for {ticker}")
        return data

    except Exception as e:
        logger.error(f"Failed to download {ticker}: {e}")
        raise

def generate_synthetic_data(start: str, end: str) -> pd.DataFrame:
    """Generate synthetic data for testing."""
    logger.warning("Using synthetic data for testing")

    dates = pd.date_range(start, end, freq='D')
    np.random.seed(42)

    returns = np.random.normal(0.0005, 0.01, len(dates))
    prices = 100 * np.exp(np.cumsum(returns))

    data = pd.DataFrame({
        'Open': prices * (1 + np.random.normal(0, 0.002, len(dates))),
        'High': prices * (1 + np.abs(np.random.normal(0, 0.005, len(dates)))),
        'Low': prices * (1 - np.abs(np.random.normal(0, 0.005, len(dates)))),
        'Close': prices,
        'Volume': np.random.randint(50e6, 100e6, len(dates))
    }, index=dates)

    return data

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def compute_features(data: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Compute state-space features."""
    logger.info("Computing features")
    df = data.copy()

    # Multi-scale returns
    for period in [1, 5, 10, 20]:
        df[f'ret_{period}'] = df['Close'].pct_change(period)

    # Multi-scale volatility
    for period in [5, 10, 20]:
        df[f'rv_{period}'] = df['ret_1'].rolling(period).std()

    # Parkinson volatility
    df['park_vol'] = np.sqrt((1/(4*np.log(2))) * 
                             (np.log(df['High']/df['Low']))**2)

    # Volume features
    df['vol_ma_ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
    df['vol_std'] = (df['Volume'].rolling(20).std() / 
                     df['Volume'].rolling(20).mean())

    # RSI
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    # Price position in range
    rolling_min = df['Low'].rolling(20).min()
    rolling_max = df['High'].rolling(20).max()
    df['price_pos'] = ((df['Close'] - rolling_min) / 
                       (rolling_max - rolling_min + 1e-10))

    df = df.dropna()

    feature_cols = ['ret_1', 'ret_5', 'ret_10', 'ret_20',
                   'rv_5', 'rv_10', 'rv_20', 'park_vol',
                   'vol_ma_ratio', 'vol_std', 'rsi', 'price_pos']

    logger.info(f"Features computed: {len(df)} valid rows")
    return df, feature_cols

# ============================================================================
# MANIFOLD LEARNING
# ============================================================================

def learn_manifold(X: np.ndarray, config: TradingConfig) -> Dict:
    """Learn manifold using Isomap."""
    logger.info(f"Learning manifold: {X.shape[1]}D → {config.n_components}D")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    isomap = Isomap(n_neighbors=config.n_neighbors, 
                   n_components=config.n_components, 
                   n_jobs=-1)
    X_embedded = isomap.fit_transform(X_scaled)
    geodesic_dist = isomap.dist_matrix_

    logger.info(f"Manifold learned. Reconstruction error: {isomap.reconstruction_error():.4f}")

    return {
        'X_scaled': X_scaled,
        'X_embedded': X_embedded,
        'geodesic_dist': geodesic_dist,
        'isomap': isomap,
        'scaler': scaler,
        'reconstruction_error': isomap.reconstruction_error()
    }

# ============================================================================
# RQA COMPUTATION
# ============================================================================

def extract_diagonal(matrix, k):
    """Extract diagonal (manual for compatibility)."""
    N = matrix.shape[0]
    if k >= 0:
        length = min(N - k, N)
        diag = np.empty(length, dtype=matrix.dtype)
        for i in range(length):
            diag[i] = matrix[i, i + k]
    else:
        k_abs = -k
        length = min(N - k_abs, N)
        diag = np.empty(length, dtype=matrix.dtype)
        for i in range(length):
            diag[i] = matrix[i + k_abs, i]
    return diag

def compute_rqa_metrics(recurrence_matrix: np.ndarray, 
                       l_min: int = 2, 
                       v_min: int = 2) -> Dict[str, float]:
    """Compute RQA metrics."""
    N = recurrence_matrix.shape[0]

    # Recurrence Rate
    RR = float(np.sum(recurrence_matrix)) / (N * N)

    # Diagonal lines
    diag_lengths = []
    for k in range(-N+1, N):
        diag = extract_diagonal(recurrence_matrix, k)
        current_len = 0
        for val in diag:
            if val == 1:
                current_len += 1
            else:
                if current_len >= l_min:
                    diag_lengths.append(current_len)
                current_len = 0
        if current_len >= l_min:
            diag_lengths.append(current_len)

    total_recurrent = max(int(np.sum(recurrence_matrix)), 1)
    DET = float(sum(diag_lengths)) / total_recurrent if diag_lengths else 0.0
    L = float(np.mean(diag_lengths)) if diag_lengths else 0.0

    # Vertical lines
    vert_lengths = []
    for j in range(N):
        col = recurrence_matrix[:, j]
        current_len = 0
        for val in col:
            if val == 1:
                current_len += 1
            else:
                if current_len >= v_min:
                    vert_lengths.append(current_len)
                current_len = 0
        if current_len >= v_min:
            vert_lengths.append(current_len)

    LAM = float(sum(vert_lengths)) / total_recurrent if vert_lengths else 0.0
    TT = float(np.mean(vert_lengths)) if vert_lengths else 0.0

    return {'RR': RR, 'DET': DET, 'L': L, 'LAM': LAM, 'TT': TT}

def compute_local_rqa(geodesic_dist: np.ndarray, 
                     config: TradingConfig) -> Tuple[Dict, float]:
    """Compute RQA in rolling windows."""
    logger.info(f"Computing RQA (window={config.rqa_window})")

    N = geodesic_dist.shape[0]
    threshold = np.percentile(geodesic_dist[geodesic_dist > 0], 
                            config.rqa_threshold_percentile)

    results = {k: np.zeros(N) for k in ['RR', 'DET', 'L', 'LAM', 'TT']}

    last_progress = 0
    for i in range(config.rqa_window, N):
        progress = int(100 * i / N)
        if progress >= last_progress + 10:
            logger.info(f"  Progress: {progress}%")
            last_progress = progress

        window_idx = np.arange(i - config.rqa_window, i)
        local_dist = geodesic_dist[np.ix_(window_idx, window_idx)]
        R = (local_dist < threshold).astype(np.int32)

        metrics = compute_rqa_metrics(R, config.l_min, config.v_min)
        for key in results:
            results[key][i] = metrics[key]

    logger.info("  RQA computation complete!")
    return results, threshold

# ============================================================================
# BACKTESTING ENGINE
# ============================================================================

class ProductionBacktester:
    """Enhanced backtester with all features."""

    def __init__(self, data: pd.DataFrame, config: TradingConfig):
        self.data = data.copy()
        self.config = config
        self.equity = [100000]
        self.cash = 100000
        self.position = 0
        self.trades = []
        self.entry_price = None
        self.entry_idx = None
        self.entry_date = None
        self.peak_price = None  # For trailing stop

    def run(self) -> Dict:
        """Run backtest with all optimizations."""
        logger.info("Running backtest")

        # Compute adaptive thresholds
        thresholds = self._compute_thresholds()
        logger.info(f"Thresholds: TT_entry={thresholds['tt_entry']:.3f}, "
                   f"TT_exit={thresholds['tt_exit']:.3f}, "
                   f"LAM={thresholds['lam']:.3f}, DET={thresholds['det']:.3f}")

        # Main backtest loop
        for idx in range(len(self.data)):
            row = self.data.iloc[idx]
            self._update_equity(row)
            self._check_entry(idx, row, thresholds)
            self._check_exit(idx, row, thresholds)

        # Compute statistics
        return self._compute_stats()

    def _compute_thresholds(self) -> Dict:
        """Compute adaptive thresholds."""
        valid_tt = self.data['rqa_TT'][self.data['rqa_TT'] > 0]
        valid_lam = self.data['rqa_LAM'][self.data['rqa_LAM'] > 0]
        valid_det = self.data['rqa_DET'][self.data['rqa_DET'] > 0]

        if len(valid_tt) == 0:
            logger.warning("⚠️  No valid RQA values, using defaults")
            return {'tt_entry': 3.5, 'tt_exit': 2.5, 'lam': 0.65, 'det': 0.50}

        return {
            'tt_entry': np.percentile(valid_tt, self.config.tt_entry_percentile),
            'tt_exit': np.percentile(valid_tt, self.config.tt_exit_percentile),
            'lam': np.percentile(valid_lam, self.config.lam_filter_percentile),
            'det': np.percentile(valid_det, self.config.det_min_percentile)
        }

    def _update_equity(self, row):
        """Update equity value."""
        if self.position > 0:
            equity_value = self.cash + self.position * row['Close']
            # Update peak for trailing stop
            if self.peak_price is None or row['Close'] > self.peak_price:
                self.peak_price = row['Close']
        else:
            equity_value = self.cash
        self.equity.append(equity_value)

    def _check_entry(self, idx, row, thresholds):
        """Check entry conditions."""
        if self.position > 0:
            return

        tt, lam, det = row['rqa_TT'], row['rqa_LAM'], row['rqa_DET']

        if (tt > thresholds['tt_entry'] and 
            lam > thresholds['lam'] and 
            det > thresholds['det']):

            # Calculate position size
            position_cash = self.cash * self.config.position_size
            price_with_slippage = row['Close'] * (1 + self.config.slippage)
            shares = int(position_cash / price_with_slippage)

            if shares > 0:
                cost = shares * price_with_slippage * (1 + self.config.commission)
                if cost <= self.cash:
                    self.position = shares
                    self.cash -= cost
                    self.entry_price = price_with_slippage
                    self.entry_idx = idx
                    self.entry_date = row.name
                    self.peak_price = price_with_slippage
                    logger.info(f"  ENTRY {row.name.date()}: "
                              f"{shares} shares @ ${price_with_slippage:.2f}")

    def _check_exit(self, idx, row, thresholds):
        """Check exit conditions."""
        if self.position == 0:
            return

        exit_signal = False
        exit_reason = ""
        price = row['Close']

        # 1. TT drop
        if row['rqa_TT'] < thresholds['tt_exit']:
            exit_signal = True
            exit_reason = "TT drop"

        # 2. Stop loss
        elif price < self.entry_price * (1 - self.config.stop_loss):
            exit_signal = True
            exit_reason = "Stop loss"

        # 3. Trailing stop
        elif (self.config.trailing_stop and 
              price < self.peak_price * (1 - self.config.trailing_stop)):
            exit_signal = True
            exit_reason = "Trailing stop"

        # 4. Time-based exit
        elif (self.config.max_holding_days and 
              idx - self.entry_idx >= self.config.max_holding_days):
            exit_signal = True
            exit_reason = "Max holding period"

        if exit_signal:
            self._execute_exit(idx, row, exit_reason)

    def _execute_exit(self, idx, row, reason):
        """Execute exit trade."""
        price_with_slippage = row['Close'] * (1 - self.config.slippage)
        proceeds = self.position * price_with_slippage * (1 - self.config.commission)
        pnl = proceeds - (self.position * self.entry_price)
        pnl_pct = (price_with_slippage / self.entry_price - 1) * 100

        self.trades.append({
            'entry_date': self.entry_date,
            'exit_date': row.name,
            'entry_price': self.entry_price,
            'exit_price': price_with_slippage,
            'shares': self.position,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'duration_days': idx - self.entry_idx,
            'exit_reason': reason,
            'peak_price': self.peak_price,
            'mae': (1 - self.entry_price / self.peak_price) * 100  # Max Adverse Excursion
        })

        self.cash += proceeds
        self.position = 0
        self.entry_price = None
        self.peak_price = None

        logger.info(f"  EXIT {row.name.date()}: ${price_with_slippage:.2f}, "
                   f"PnL: ${pnl:.2f} ({pnl_pct:+.2f}%) - {reason}")

    def _compute_stats(self) -> Dict:
        """Compute comprehensive statistics."""
        equity_curve = np.array(self.equity)
        returns = np.diff(equity_curve) / equity_curve[:-1]

        total_return = (equity_curve[-1] / equity_curve[0] - 1) * 100
        periods_per_year = 252
        years = len(equity_curve) / periods_per_year
        annual_return = ((equity_curve[-1] / equity_curve[0]) ** (1/years) - 1) * 100

        volatility = np.std(returns) * np.sqrt(periods_per_year) * 100
        sharpe = annual_return / volatility if volatility > 0 else 0

        peak = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - peak) / peak * 100
        max_dd = np.min(drawdown)
        avg_dd = np.mean(drawdown[drawdown < 0]) if np.any(drawdown < 0) else 0

        trades_df = pd.DataFrame(self.trades)

        if len(trades_df) > 0:
            win_rate = (trades_df['pnl'] > 0).mean() * 100
            avg_win = trades_df[trades_df['pnl'] > 0]['pnl_pct'].mean() if np.any(trades_df['pnl'] > 0) else 0
            avg_loss = trades_df[trades_df['pnl'] <= 0]['pnl_pct'].mean() if np.any(trades_df['pnl'] <= 0) else 0
            profit_factor = (abs(trades_df[trades_df['pnl'] > 0]['pnl'].sum()) / 
                           abs(trades_df[trades_df['pnl'] <= 0]['pnl'].sum()) 
                           if np.any(trades_df['pnl'] <= 0) else np.inf)
        else:
            win_rate = avg_win = avg_loss = profit_factor = 0

        return {
            'Total Return [%]': total_return,
            'Annual Return [%]': annual_return,
            'Volatility [%]': volatility,
            'Sharpe Ratio': sharpe,
            'Max Drawdown [%]': max_dd,
            'Avg Drawdown [%]': avg_dd,
            'Number of Trades': len(self.trades),
            'Win Rate [%]': win_rate,
            'Avg Trade [%]': trades_df['pnl_pct'].mean() if len(trades_df) > 0 else 0,
            'Avg Win [%]': avg_win,
            'Avg Loss [%]': avg_loss,
            'Profit Factor': profit_factor,
            'equity_curve': equity_curve,
            'drawdown': drawdown,
            'trades': trades_df,
            'returns': returns
        }

# TO BE CONTINUED - This is part 1/3
# Next: Visualization engine