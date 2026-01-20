from src.nlp_engine import NLPEngine
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)

def test_gemini():
    print("Initializing NLP Engine...")
    engine = NLPEngine()
    
    headlines = "India's banking sector sees record profits. IT stocks rally on Fed rate cut hopes. Inflation concerns loom over FMCG."
    
    print("\nTesting Topic Extraction with Gemini...")
    topics = engine.get_topics(headlines)
    print(f"Result: {topics}")
    
    if "Topic extraction unavailable" in topics or "failed" in topics.lower():
        print("❌ Test Failed")
    else:
        print("✅ Test Passed")

if __name__ == "__main__":
    test_gemini()
