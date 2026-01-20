import pandas as pd
import numpy as np
import xgboost as xgb
import sqlite3
import joblib
import os
import logging
from src.features import prepare_features, create_labels
from src.data_engine import load_market_data, SECTOR_MAPPING, DB_PATH

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

MODEL_DIR = "models"
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

class SectorModel:
    def __init__(self):
        self.model = xgb.XGBClassifier(
            max_depth=3,
            learning_rate=0.1,
            n_estimators=100,
            objective='binary:logistic'
        )
        self.feature_cols = [
            'RSI', 'MACD', 'Volatility', 'Returns_1M', 'Returns_3M',
            'rs_ratio', 'rs_momentum', 'beta',
            'news_sentiment'
        ]
    
    def get_news_sentiment_daily(self, sector):
        """Aggregate news sentiment by day for a sector."""
        conn = sqlite3.connect(DB_PATH)
        query = f"SELECT published_date, sentiment_score FROM news WHERE sector = '{sector}'"
        df = pd.read_sql(query, conn)
        conn.close()
        
        if df.empty:
            return pd.Series(dtype=float)
        
        # Parse dates - depending on RSS format, might need adjustment
        # Google RSS often returns 'Mon, 06 Jan 2025 ...'
        try:
            df['Date'] = pd.to_datetime(df['published_date'], utc=True).dt.tz_convert(None).dt.normalize()
        except:
            # Fallback for simple date strings
            df['Date'] = pd.to_datetime(df['published_date'], errors='coerce')
            
        daily_sentiment = df.groupby('Date')['sentiment_score'].mean()
        return daily_sentiment

    def prepare_dataset(self, sector, benchmark_df):
        """Prepare X and y for a single sector."""
        sector_df = load_market_data(sector)
        if sector_df is None:
             logging.warning(f"No data for {sector}")
             return None, None

        # Features
        features = prepare_features(sector_df, benchmark_df)
        
        # Labels
        labels = create_labels(sector_df, benchmark_df)
        
        # Merge Sentiment (fill missing with 0 - neutral)
        daily_sent = self.get_news_sentiment_daily(sector)
        features['news_sentiment'] = features.index.map(daily_sent).fillna(0)
        
        # Join Label
        data = features.join(labels)
        data.dropna(inplace=True)
        
        # Filter only needed columns for X
        X = data[self.feature_cols]
        y = data['Label']
        
        # Filter out Label -1 if we only do binary (Outperform vs Not)
        # My create_labels did: 1 (Outperform), -1 (Underperform), 0 (Neutral)
        # XGBoost handles multiclass, but let's treat 1 as Target, others as 0?
        # Or Multi-class. Let's do Binary: 1 vs Rest for now to simplify probability.
        y_binary = (y == 1).astype(int)
        
        return X, y_binary

    def train_and_save(self):
        """Train generic model across all sectors (pooled)."""
        all_X = []
        all_y = []
        
        benchmark_df = load_market_data("NIFTY 50")
        
        for sector in SECTOR_MAPPING.keys():
            if sector == "NIFTY 50": continue
            
            logging.info(f"Processing {sector}...")
            X, y = self.prepare_dataset(sector, benchmark_df)
            if X is not None and not X.empty:
                all_X.append(X)
                all_y.append(y)
        
        if not all_X:
            logging.error("No training data found.")
            return
            
        full_X = pd.concat(all_X)
        full_y = pd.concat(all_y)
        
        logging.info(f"Training on {len(full_X)} samples...")
        self.model.fit(full_X, full_y)
        
        # Save
        path = os.path.join(MODEL_DIR, "sector_xgb.json")
        self.model.save_model(path)
        logging.info(f"Model saved to {path}")

    def predict(self, sector_df, benchmark_df, sentiment_score):
        """Predict for latest available data point."""
        features = prepare_features(sector_df, benchmark_df)
        if features.empty:
            return 0.0
            
        latest = features.iloc[[-1]].copy()
        latest['news_sentiment'] = sentiment_score
        
        # Ensure cols order
        latest = latest[self.feature_cols]
        
        prob = self.model.predict_proba(latest)[0][1] # Prob of class 1
        return prob

    def calculate_rotation_score(self, prob, rs_metrics, sentiment):
        """
        Final 0-100 Score.
        Score = 0.35 * RS + 0.25 * Momentum + 0.20 * Earnings(Proxy->Prob) + 0.15 * Sentiment
        Adapting formula:
        - RS: Normalized RS Ratio (0-1 minmax-ish or sigmoid)
        - Momentum: RS Momentum
        - Earnings Proxy: We use the ML Probability as the 'Predictive' component
        """
        # Simple normalization for display
        # ML Prob is 0-1.
        # RS Ratio is around 1.0. Let's say range 0.8-1.2.
        # Sentiment is -1 to 1.
        
        # Normalized inputs (roughly)
        score_ml = prob * 100
        score_sent = (sentiment + 1) * 50 # Map -1..1 to 0..100
        
        # RS Score: highly dependent on regime.
        # Let's use rank-based in the dashboard, but here just a raw value?
        # Let's output raw components and one composite.
        
        # Simplified Composite
        final_score = (
            0.50 * score_ml + 
            0.30 * score_sent +
            0.20 * 50 # Neutral base for technicals if we assume ML captures them?
        )
        return final_score

if __name__ == "__main__":
    model = SectorModel()
    model.train_and_save()
