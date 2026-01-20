import pandas as pd
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def calculate_rsi(data, window=14):
    """Calculate Relative Strength Index."""
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(data, slow=26, fast=12, signal=9):
    """Calculate MACD."""
    exp1 = data['Close'].ewm(span=fast, adjust=False).mean()
    exp2 = data['Close'].ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd, signal_line

def calculate_volatility(data, window=20):
    """Calculate rolling volatility (std dev of returns)."""
    returns = data['Close'].pct_change()
    vol = returns.rolling(window=window).std() * np.sqrt(252) # Annualized
    return vol

def calculate_relative_strength(sector_df, benchmark_df, window=60):
    """
    Calculate Relative Strength vs Benchmark.
    RS Ratio = Sector Close / Benchmark Close
    """
    # Align dates
    df = pd.merge(sector_df['Close'], benchmark_df['Close'], left_index=True, right_index=True, suffixes=('_sec', '_bench'))
    
    # RS Ratio
    df['rs_ratio'] = df['Close_sec'] / df['Close_bench']
    
    # RS Momentum (ROC of RS Ratio)
    df['rs_momentum'] = df['rs_ratio'].pct_change(periods=window)
    
    # Beta (rolling)
    sec_ret = sector_df['Close'].pct_change()
    bench_ret = benchmark_df['Close'].pct_change()
    
    # Rolling covariance / variance
    rolling_cov = sec_ret.rolling(window=window).cov(bench_ret)
    rolling_var = bench_ret.rolling(window=window).var()
    df['beta'] = rolling_cov / rolling_var
    
    return df[['rs_ratio', 'rs_momentum', 'beta']]

def prepare_features(sector_df, benchmark_df=None):
    """
    Master function to generating all technical features for a sector.
    """
    df = sector_df.copy()
    
    # Technicals
    df['RSI'] = calculate_rsi(df)
    df['MACD'], df['Signal'] = calculate_macd(df)
    df['Volatility'] = calculate_volatility(df)
    df['Returns_1M'] = df['Close'].pct_change(periods=20)
    df['Returns_3M'] = df['Close'].pct_change(periods=60)
    
    # Relative Strength if benchmark provided
    if benchmark_df is not None:
        rs_metrics = calculate_relative_strength(sector_df, benchmark_df)
        df = df.join(rs_metrics)
    
    df.dropna(inplace=True)
    return df

def create_labels(sector_df, benchmark_df, horizon=60):
    """
    Create target labels for ML:
    1 if Sector Outperforms Benchmark over next 'horizon' days, else 0.
    """
    # Future Returns
    sec_fut = sector_df['Close'].shift(-horizon) / sector_df['Close'] - 1
    bench_fut = benchmark_df['Close'].shift(-horizon) / benchmark_df['Close'] - 1
    
    # Outperformance
    df = pd.DataFrame(index=sector_df.index)
    df['Target_Return'] = sec_fut - bench_fut
    
    # Simple binary classification: Outperform (+1) or Underperform (0)
    # Could imply +1, 0, -1 logic but let's stick to binary for robustness first, or ternary
    # User asked for +1, 0, -1. Let's do ternary with a threshold.
    
    threshold = 0.02 # 2% buffer
    
    conditions = [
        (df['Target_Return'] > threshold),
        (df['Target_Return'] < -threshold)
    ]
    choices = [1, -1]
    df['Label'] = np.select(conditions, choices, default=0)
    
    return df['Label']

if __name__ == "__main__":
    # Test run
    import os
    DATA_DIR = "data/market_data"
    try:
        nifty = pd.read_parquet(os.path.join(DATA_DIR, "NIFTY 50.parquet"))
        bank = pd.read_parquet(os.path.join(DATA_DIR, "Banking.parquet"))
        
        logging.info("Calculating features for Banking...")
        feats = prepare_features(bank, nifty)
        labels = create_labels(bank, nifty)
        
        final = feats.join(labels)
        print(final.tail())
        logging.info("Feature generation successful.")
    except Exception as e:
        logging.error(f"Feature processing failed: {e}")
