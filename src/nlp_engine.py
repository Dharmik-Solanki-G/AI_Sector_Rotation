import sqlite3
from transformers import pipeline
import google.generativeai as genai
import logging
import os
import torch
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    logging.warning("GEMINI_API_KEY not found in .env file. Topic extraction will be disabled.")

DB_PATH = "data/sector_rotation.db"

class NLPEngine:
    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else -1
        logging.info(f"Loading FinBERT on device {self.device}...")
        try:
            self.sentiment_analyzer = pipeline("text-classification", model="ProsusAI/finbert", device=self.device)
        except Exception as e:
            logging.error(f"Failed to load FinBERT: {e}")
            self.sentiment_analyzer = None

        self.gemini_model = None
        if GEMINI_API_KEY:
            try:
                self.gemini_model = genai.GenerativeModel('gemini-2.5-flash')
            except Exception as e:
                logging.error(f"Failed to initialize Gemini model: {e}")

    def get_sentiment(self, text):
        """
        Get sentiment score from FinBERT.
        Returns: Score between -1 (Negative) and +1 (Positive).
        """
        if not self.sentiment_analyzer:
            return 0.0
            
        try:
            result = self.sentiment_analyzer(text)[0]
            label = result['label']
            score = result['score']
            
            if label == 'positive':
                return score
            elif label == 'negative':
                return -score
            else: # neutral
                return 0.0
        except Exception as e:
            logging.error(f"Sentiment error: {e}")
            return 0.0

    def get_topics(self, headlines):
        """
        Use Gemini-2.5-Flash to extract main topics from a list of headlines.
        """
        if not headlines or not self.gemini_model:
            return "Topic extraction unavailable (No API Key or Model)"
            
        prompt = f"""
        Analyze the following financial news headlines:
        {headlines}
        
        Extract 3 key macro themes or specific factors affecting this sector.
        Return ONLY a comma-separated list of themes.
        """
        
        try:
            response = self.gemini_model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logging.warning(f"Gemini topic extraction failed: {e}")
            return "Topic extraction failed"

    def process_pending_news(self):
        """
        Fetch news without sentiment scores and update them.
        """
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Select news with null sentiment
        c.execute("SELECT id, title FROM news WHERE sentiment_score IS NULL")
        rows = c.fetchall()
        
        if not rows:
            logging.info("No new news to process.")
            conn.close()
            return

        logging.info(f"Processing {len(rows)} news items...")
        
        updates = []
        for row_id, title in rows:
            score = self.get_sentiment(title)
            updates.append((score, row_id))
            
        c.executemany("UPDATE news SET sentiment_score = ? WHERE id = ?", updates)
        conn.commit()
        
        conn.close()
        logging.info("News processing complete.")

if __name__ == "__main__":
    engine = NLPEngine()
    engine.process_pending_news()
