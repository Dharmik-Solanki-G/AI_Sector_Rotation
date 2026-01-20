import yfinance as yf
import pandas as pd
import sqlite3
import os
import requests
from bs4 import BeautifulSoup
import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Constants
DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "sector_rotation.db")
MARKET_DATA_DIR = os.path.join(DATA_DIR, "market_data")

SECTOR_MAPPING = {
    "NIFTY 50": "^NSEI",
    "Banking": "^NSEBANK",
    "IT": "^CNXIT",
    "FMCG": "^CNXFMCG",
    "Pharma": "^CNXPHARMA",
    "Metal": "^CNXMETAL",
    "Energy": "^CNXENERGY",
    "Realty": "^CNXREALTY",
    "Auto": "^CNXAUTO",
    "Infra": "^CNXINFRA"
    # Added Infra as proxy for Capital Goods if needed, or stick to user request
}

NEWS_RSS_URLS = {
    "Banking": "https://news.google.com/rss/search?q=Indian+banking+sector+outlook&hl=en-IN&gl=IN&ceid=IN:en",
    "IT": "https://news.google.com/rss/search?q=Indian+IT+sector+outlook&hl=en-IN&gl=IN&ceid=IN:en",
    "General": "https://news.google.com/rss/search?q=Indian+stock+market+economy&hl=en-IN&gl=IN&ceid=IN:en"
}

def init_db():
    """Initialize SQLite database for news and metadata."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    if not os.path.exists(MARKET_DATA_DIR):
        os.makedirs(MARKET_DATA_DIR)
        
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # News Table
    c.execute('''CREATE TABLE IF NOT EXISTS news (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sector TEXT,
                    title TEXT,
                    link TEXT,
                    published_date DATETIME,
                    summary TEXT,
                    sentiment_score REAL,
                    topics TEXT
                )''')
    
    conn.commit()
    conn.close()

def fetch_market_data(period="2y"):
    """
    Fetch market data for all sectors and save to Parquet.
    Uses yfinance.
    """
    logging.info("Fetching market data...")
    for sector, ticker in SECTOR_MAPPING.items():
        try:
            logging.info(f"Fetching {sector} ({ticker})...")
            df = yf.download(ticker, period=period, interval="1d", progress=False)
            
            if df.empty:
                logging.warning(f"No data found for {sector}")
                continue
                
            # Flatten MultiIndex columns if present (yfinance standard now)
            if isinstance(df.columns, pd.MultiIndex):
                # Keep only the level 0 names if they contain the OHLCV standard tags
                # A simple reset is usually enough or just taking the 'Close' if needed.
                # But we need OHLCV.
                # yfinance return typically: Price, Ticker as levels.
                # Let's flatten to 'Open', 'High', etc.
                df.columns = df.columns.droplevel(1) 
            
            # Save to parquet
            file_path = os.path.join(MARKET_DATA_DIR, f"{sector}.parquet")
            df.to_parquet(file_path)
            logging.info(f"Saved {sector} data to {file_path}")
            
        except Exception as e:
            logging.error(f"Error fetching {sector}: {e}")

def load_market_data(sector):
    """Load market data from cache."""
    file_path = os.path.join(MARKET_DATA_DIR, f"{sector}.parquet")
    if os.path.exists(file_path):
        return pd.read_parquet(file_path)
    return None

def fetch_news():
    """
    Fetch news from RSS feeds and store in SQLite.
    Simple parser for Google News RSS.
    """
    logging.info("Fetching news...")
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    for sector, url in NEWS_RSS_URLS.items():
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'xml')
                items = soup.find_all('item')
                
                for item in items[:10]: # Limit to top 10 per sector
                    title = item.title.text
                    link = item.link.text
                    pub_date_str = item.pubDate.text
                    
                    # Deduplication check
                    c.execute("SELECT id FROM news WHERE link = ?", (link,))
                    if c.fetchone():
                        continue
                        
                    # Parse date if needed, for now keep string or default
                    # Simple insert
                    c.execute("INSERT INTO news (sector, title, link, published_date) VALUES (?, ?, ?, ?)",
                              (sector, title, link, pub_date_str))
                    
            logging.info(f"Fetched news for {sector}")
        except Exception as e:
            logging.error(f"Error fetching news for {sector}: {e}")
            
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    fetch_market_data()
    fetch_news()
