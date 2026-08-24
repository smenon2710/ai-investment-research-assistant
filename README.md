# AI Investment Research Assistant

## Overview
An AI-powered investment research tool that provides comprehensive stock analysis, comparison, and tracking capabilities using CrewAI, Streamlit, and multiple data sources.

## Features
- Single stock in-depth analysis
- Stock comparison tool
- Watchlist management
- PDF report generation
- News sentiment analysis
- Technical and fundamental insights

## Prerequisites
- Python 3.10+
- pip
- NewsAPI Key (Free tier available)
- Reddit API credentials (optional, for Reddit sentiment)
- Optional: OpenAI API Key for enhanced CrewAI capabilities

## Installation

1. Clone the repository
```bash
git clone https://github.com/yourusername/ai-investment-research-assistant.git
cd ai-investment-research-assistant
```

2. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Download the spaCy language model (required for news theme extraction; `pip install` alone does not fetch it)
```bash
python -m spacy download en_core_web_sm
```
Without this step the app still runs — sentiment falls back to TextBlob-only scoring and theme extraction falls back to simple keyword frequency, both logged as warnings.

5. Set up environment variables
Create a `.env` file with the following:
```
NEWS_API_KEY=your_newsapi_key
OPENAI_API_KEY=your_openai_key  # Optional
REDDIT_CLIENT_ID=your_reddit_client_id        # Optional, for Reddit sentiment
REDDIT_CLIENT_SECRET=your_reddit_client_secret
REDDIT_USER_AGENT=ai_investment_research_assistant
```
See `.env.example` for the full list of supported keys (Twitter, database, monitoring — all optional).

## Running the Application
```bash
streamlit run app.py
```

## Project Structure
- `app.py` — the Streamlit entry point described above; wires together the agents in `agents/`
- `agents/` — `MarketDataAgent` (yfinance + pandas_ta technicals), `FundamentalAnalysisAgent` (financial ratios), `NewsSentimentAgent` (NewsAPI/Reddit/Twitter sentiment), `ReportWriterAgent` (PDF/HTML reports)
- `crews/investment_crew.py` — a CrewAI-style orchestrator; not currently called by `app.py` and out of sync with the current agent method names
- `src/` — a separate, unwired prototype entry point (uses `langchain_openai`, `streamlit_searchbox`); not used by `app.py`, kept for reference only

## Known Limitations
- "Watchlist" and "Historical Trends" menu options are unimplemented stubs
- Some fundamental ratios (e.g. Interest Coverage Ratio) may show `NaN` for tickers where yfinance doesn't report the underlying line item (e.g. zero/undisclosed interest expense)
- Twitter sentiment requires `tweepy`, which is not installed by default; it's disabled gracefully if missing

## Technology Stack
- CrewAI for multi-agent analysis
- Streamlit for web interface
- yfinance for stock data
- NewsAPI for news sentiment
- SQLite for local storage
- ReportLab for PDF generation

## Testing
- Test with tickers: AAPL, MSFT, GOOGL, TSLA
- Verify PDF report generation
- Check watchlist functionality

## Contributing
1. Fork the repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Create Pull Request

## License
MIT License

## Disclaimer
This tool is for educational purposes. Always conduct independent research before making investment decisions.