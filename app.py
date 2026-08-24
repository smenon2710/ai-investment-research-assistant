# -*- coding: utf-8 -*-
import os
import streamlit as st
import logging
import traceback
from dotenv import load_dotenv

# Import our advanced agents
from agents.market_data_agent import MarketDataAgent
from agents.fundamental_agent import FundamentalAnalysisAgent
from agents.news_sentiment_agent import NewsSentimentAgent
from agents.report_writer_agent import ReportWriterAgent
from crews.investment_crew import InvestmentResearchCrew

# Configure logging
logging.basicConfig(
    filename='streamlit_app.log', 
    level=logging.INFO, 
    format='%(asctime)s:%(levelname)s:%(message)s'
)

# Load environment variables safely
load_dotenv()

def validate_ticker(ticker):
    """
    Enhanced ticker validation with comprehensive checks
    """
    try:
        ticker = ticker.strip().upper()
        
        # Basic validation
        if not ticker or len(ticker) > 5:
            st.warning("Invalid ticker length")
            return False
        
        # Create market data agent to verify data
        market_data_agent = MarketDataAgent(ticker)
        market_data = market_data_agent.get_stock_summary()

        if not market_data or not market_data.get('price_history', {}).get('current_price'):
            st.warning(f"No data available for {ticker}")
            return False
        
        return True
    except Exception as e:
        st.error(f"Ticker validation error: {e}")
        logging.error(f"Ticker validation exception: {traceback.format_exc()}")
        return False

def perform_stock_analysis(ticker):
    """
    Comprehensive stock analysis using multiple agents
    """
    try:
        # Initialize agents
        market_data_agent = MarketDataAgent(ticker)
        fundamental_agent = FundamentalAnalysisAgent(ticker)
        news_sentiment_agent = NewsSentimentAgent()
        report_writer_agent = ReportWriterAgent()
        
        # Gather comprehensive data
        market_data = market_data_agent.get_stock_summary()
        fundamental_data = fundamental_agent.generate_financial_summary()
        news_sentiment = news_sentiment_agent.get_comprehensive_sentiment(ticker)
        
        # Combine data into comprehensive analysis
        comprehensive_analysis = {
            'ticker': ticker,
            'market_data': {
                'current_price': market_data.get('price_history', {}).get('current_price', 'N/A'),
                'volume': market_data.get('price_history', {}).get('volume', 'N/A'),
                'RSI': market_data.get('technical_indicators', {}).get('rsi', 'N/A'),
            },
            'fundamental_data': fundamental_data,
            'news_sentiment': {
                'total_articles': news_sentiment.get('total_sources', 0),
                'average_sentiment': news_sentiment.get('average_sentiment', 0),
                'sentiment_distribution': news_sentiment.get('sentiment_distribution', {}),
                'key_themes': news_sentiment.get('key_themes', [])
            },
            'recommendation': 'Pending' # This would typically come from a recommendation engine
        }
        
        # Generate reports
        pdf_report = report_writer_agent.generate_pdf_report(comprehensive_analysis)
        html_report = report_writer_agent.generate_interactive_html_report(comprehensive_analysis)
        
        return comprehensive_analysis, pdf_report, html_report
    
    except Exception as e:
        st.error(f"Comprehensive analysis error: {e}")
        logging.error(f"Comprehensive analysis error: {traceback.format_exc()}")
        return None, None, None

def main():
    st.set_page_config(page_title="AI Investment Research Assistant", page_icon="💹", layout="wide")
    
    st.title("🚀 AI Investment Research Assistant")
    
    # Sidebar Navigation
    menu = ["Single Stock Analysis", "Stock Comparison", "Watchlist", "Historical Trends"]
    choice = st.sidebar.selectbox("Select Function", menu)
    
    if choice == "Single Stock Analysis":
        st.subheader("Single Stock Analysis")
        ticker = st.text_input("Enter Stock Ticker (e.g., AAPL)").upper()
        
        if st.button("Analyze Stock") and ticker:
            if validate_ticker(ticker):
                with st.spinner(f"Performing comprehensive analysis for {ticker}..."):
                    analysis, pdf_report, html_report = perform_stock_analysis(ticker)
                    
                    if analysis:
                        # Market Overview
                        st.markdown(f"## {ticker} Stock Analysis")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Current Price", f"${analysis['market_data'].get('current_price', 'N/A')}")
                            st.metric("RSI", analysis['market_data'].get('RSI', 'N/A'))
                        
                        with col2:
                            st.metric("Volume", analysis['market_data'].get('volume', 'N/A'))
                            st.metric("Recommendation", analysis.get('recommendation', 'N/A'))
                        
                        # Sentiment Analysis
                        st.markdown("## Market Sentiment")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Total Articles", analysis['news_sentiment'].get('total_articles', 'N/A'))
                        with col2:
                            st.metric("Average Sentiment", 
                                      f"{analysis['news_sentiment'].get('average_sentiment', 'N/A'):.2f}")
                        
                        st.write("Key Themes:", ", ".join(analysis['news_sentiment'].get('key_themes', [])))
                        
                        # Report Downloads
                        col1, col2 = st.columns(2)
                        with col1:
                            if pdf_report:
                                with open(pdf_report, "rb") as file:
                                    st.download_button(
                                        label="Download PDF Report", 
                                        data=file, 
                                        file_name=f"{ticker}_report.pdf",
                                        mime="application/pdf"
                                    )
                        with col2:
                            if html_report:
                                with open(html_report, "rb") as file:
                                    st.download_button(
                                        label="Download Interactive Report", 
                                        data=file, 
                                        file_name=f"{ticker}_interactive_report.html",
                                        mime="text/html"
                                    )
                    else:
                        st.error("Unable to generate comprehensive analysis")
            else:
                st.error("Invalid ticker. Please enter a valid stock symbol.")
    
    elif choice == "Stock Comparison":
        st.subheader("Stock Comparison")
        col1, col2 = st.columns(2)
        
        with col1:
            ticker1 = st.text_input("First Stock Ticker", key="ticker1").upper()
        
        with col2:
            ticker2 = st.text_input("Second Stock Ticker", key="ticker2").upper()
        
        if st.button("Compare Stocks") and ticker1 and ticker2:
            if validate_ticker(ticker1) and validate_ticker(ticker2):
                with st.spinner("Performing stock comparison..."):
                    analysis1, _, _ = perform_stock_analysis(ticker1)
                    analysis2, _, _ = perform_stock_analysis(ticker2)
                    
                    if analysis1 and analysis2:
                        st.markdown("## Stock Comparison")
                        
                        # Market Metrics Comparison
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"### {ticker1}")
                            st.metric("Current Price", f"${analysis1['market_data'].get('current_price', 'N/A')}")
                            st.metric("RSI", analysis1['market_data'].get('RSI', 'N/A'))
                        
                        with col2:
                            st.markdown(f"### {ticker2}")
                            st.metric("Current Price", f"${analysis2['market_data'].get('current_price', 'N/A')}")
                            st.metric("RSI", analysis2['market_data'].get('RSI', 'N/A'))
                    else:
                        st.error("Unable to generate comparison")
            else:
                st.error("Invalid ticker(s). Please enter valid stock symbols.")
    
    elif choice == "Watchlist":
        st.warning("Watchlist feature under development")
    
    elif choice == "Historical Trends":
        st.warning("Historical trends feature under development")
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.info("Disclaimer: AI-Generated Investment Analysis. Always conduct independent research.")

if __name__ == "__main__":
    main()