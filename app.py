import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sqlite3
import os
import xgboost as xgb
from datetime import datetime

# Import local modules
# We need to make sure src is in path or imported correctly
import sys
# if 'd:\\projects\\Sector-Rotation' not in sys.path:
#     sys.path.append('d:\\projects\\Sector-Rotation')

from src.models import SectorModel
from src.data_engine import load_market_data, SECTOR_MAPPING, DB_PATH
from src.features import prepare_features
from src.nlp_engine import NLPEngine

st.set_page_config(
    page_title="AI Sector Rotation Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium look
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
    }
    .metric-card {
        background-color: #262730;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #41424b;
        color: white;
    }
    h1, h2, h3 {
        color: #f0f2f6;
    }
    .stTable {
        color: white;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model_path = os.path.join("models", "sector_xgb.json")
    if not os.path.exists(model_path):
        return None
    sector_model = SectorModel()
    sector_model.model.load_model(model_path)
    return sector_model

@st.cache_data
def load_dashboard_data():
    """Load all necessary data for the dashboard."""
    data = {}
    benchmark_df = load_market_data("NIFTY 50")
    
    if benchmark_df is None:
        return None, None

    for sector in SECTOR_MAPPING.keys():
        if sector == "NIFTY 50": continue
        df = load_market_data(sector)
        if df is not None:
            data[sector] = df
            
    return data, benchmark_df

def get_latest_sentiment(sector):
    conn = sqlite3.connect(DB_PATH)
    # Get average sentiment of last 5 news items or last 7 days
    # Simple query: avg of top 10 recent
    query = f"""
        SELECT sentiment_score FROM news 
        WHERE sector = '{sector}' AND sentiment_score IS NOT NULL
        ORDER BY published_date DESC LIMIT 10
    """
    df = pd.read_sql(query, conn)
    conn.close()
    if df.empty:
        return 0.0
    return df['sentiment_score'].mean()

def calculate_dashboard_metrics(model, sector_data, benchmark_df):
    results = []
    
    for sector, df in sector_data.items():
        # Get latest sentiment
        sentiment = get_latest_sentiment(sector)
        
        # Predict Prob
        if model:
            prob = model.predict(df, benchmark_df, sentiment)
        else:
            prob = 0.5
            
        # Get Features for display
        feats = prepare_features(df, benchmark_df)
        if feats.empty:
            continue
        latest = feats.iloc[-1]
        
        # Calculate Score
        if model:
            score = model.calculate_rotation_score(prob, latest, sentiment)
        else:
            score = 50.0
            
        results.append({
            "Sector": sector,
            "Rotation Score": round(score, 1),
            "QoQ Prob (%)": round(prob * 100, 1),
            "RS Ratio": round(latest['rs_ratio'], 3),
            "Momentum": round(latest['rs_momentum'], 4),
            "Sentiment": round(sentiment, 2),
            "Trend": "⬆️" if latest['rs_momentum'] > 0 else "⬇️"
        })
        
    return pd.DataFrame(results).sort_values("Rotation Score", ascending=False)

def main():
    # Sidebar
    st.sidebar.title("🛠️ Tools")
    st.sidebar.info(f"Last Updated: {datetime.now().strftime('%Y-%m-%d')}")
    st.sidebar.markdown("---")
    st.sidebar.write("**Market Regime**")
    st.sidebar.write("Volatility: Normal") # Placeholder
    st.sidebar.markdown("---")
    st.sidebar.warning("⚠️ Not Investment Advice. AI models are probabilistic.")

    # Main Header
    st.title("🇮🇳 AI Sector Rotation Dashboard")
    st.markdown("### Detect Capital Flow & Sector Leadership")

    # Load Data
    sector_model = load_model()
    sector_data, benchmark_df = load_dashboard_data()
    
    if not sector_data:
        st.error("Data not found. Please run data pipeline.")
        return

    # Tabs
    tab1, tab2, tab3 = st.tabs(["📊 Sector Rankings", "📈 Charts & Analysis", "📰 News Intelligence"])

    with tab1:
        st.subheader("Scores")
        metrics_df = calculate_dashboard_metrics(sector_model, sector_data, benchmark_df)
        
        # Styling the dataframe
        st.dataframe(
            metrics_df,
            column_config={
                "Rotation Score": st.column_config.ProgressColumn(
                    "Rotation Score",
                    help="AI Composite Score (0-100)",
                    format="%d",
                    min_value=0,
                    max_value=100,
                ),
                "QoQ Prob (%)": st.column_config.NumberColumn(
                    "QoQ Prob",
                    format="%.1f%%"
                )
            },
            hide_index=True,
            use_container_width=True
        )
        
        # Top Picks
        st.markdown("### 🏆 Top 3 Sectors")
        top3 = metrics_df.head(3)
        cols = st.columns(3)
        for i, (idx, row) in enumerate(top3.iterrows()):
            with cols[i]:
                st.markdown(f"#### {i+1}. {row['Sector']}")
                st.metric("Score", row['Rotation Score'], row['QoQ Prob (%)'])

    with tab2:
        st.subheader("Relative Strength Analysis")
        selected_sector = st.selectbox("Select Sector", list(sector_data.keys()))
        
        df = sector_data[selected_sector]
        # Align with Benchmark
        latest_data = pd.merge(df['Close'], benchmark_df['Close'], left_index=True, right_index=True, suffixes=('_sec', '_bench'))
        latest_data['RS'] = latest_data['Close_sec'] / latest_data['Close_bench']
        
        # Plotly Chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=latest_data.index, y=latest_data['RS'], mode='lines', name='Relative Strength'))
        fig.update_layout(title=f"{selected_sector} vs NIFTY 50 (Relative Strength)", template="plotly_dark", height=400)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("News Sentiment & AI Themes")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
             st.markdown("### Latest Headlines")
             conn = sqlite3.connect(DB_PATH)
             # Fetch latest news with sentiment
             news_df = pd.read_sql("SELECT sector, title, sentiment_score, published_date FROM news ORDER BY published_date DESC LIMIT 20", conn)
             conn.close()
             
             for idx, row in news_df.iterrows():
                 sentiment_color = "green" if row['sentiment_score'] > 0.4 else "red" if row['sentiment_score'] < -0.4 else "gray"
                 st.markdown(f"**[{row['sector']}]** {row['title']} <span style='color:{sentiment_color}'>({row['sentiment_score']:.2f})</span>", unsafe_allow_html=True)
                 st.caption(row['published_date'])
                 st.divider()

        with col2:
            st.markdown("### 🧠 Gemini AI Themes")
            selected_sector_news = st.selectbox("Analyze Sector", list(sector_data.keys()), key='news_sector')
            
            if st.button("Generate Themes"):
                with st.spinner(f"Asking Gemini about {selected_sector_news}..."):
                    # Get recent headlines for this sector
                    conn = sqlite3.connect(DB_PATH)
                    headlines_df = pd.read_sql(f"SELECT title FROM news WHERE sector = '{selected_sector_news}' ORDER BY published_date DESC LIMIT 10", conn)
                    conn.close()
                    
                    if not headlines_df.empty:
                        headlines_text = ". ".join(headlines_df['title'].tolist())
                        nlp_engine = NLPEngine()
                        themes = nlp_engine.get_topics(headlines_text)
                        
                        st.success("Analysis Complete")
                        st.info(themes)
                    else:
                        st.warning("Not enough news to analyze.")

if __name__ == "__main__":
    main()
