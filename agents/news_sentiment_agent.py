import os
import re
from collections import Counter
from typing import List, Dict, Any
import logging

# Multiple Sentiment and NLP Libraries
import nltk
import spacy
from textblob import TextBlob
from newsapi import NewsApiClient
from transformers import pipeline
import praw
try:
    import tweepy
except ImportError:
    tweepy = None

from dotenv import load_dotenv

# Download necessary NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

class NewsSentimentAgent:
    def __init__(self):
        """
        Advanced Multi-Source News Sentiment Analysis Agent
        Supports NewsAPI, Reddit, and optional Twitter
        """
        load_dotenv()
        
        # Configure logging
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO)
        
        # Load API Keys
        self.news_api_key = os.getenv('NEWS_API_KEY')
        self.reddit_client_id = os.getenv('REDDIT_CLIENT_ID')
        self.reddit_client_secret = os.getenv('REDDIT_CLIENT_SECRET')
        self.reddit_user_agent = os.getenv('REDDIT_USER_AGENT')
        
        # Twitter API Configuration (optional)
        self.twitter_consumer_key = os.getenv('TWITTER_CONSUMER_KEY')
        self.twitter_consumer_secret = os.getenv('TWITTER_CONSUMER_SECRET')
        self.twitter_access_token = os.getenv('TWITTER_ACCESS_TOKEN')
        self.twitter_access_token_secret = os.getenv('TWITTER_ACCESS_TOKEN_SECRET')
        
        # Initialize NLP models
        try:
            self.nlp = spacy.load('en_core_web_sm')
            self.sentiment_pipeline = pipeline("sentiment-analysis")
        except Exception as e:
            self.logger.warning(f"Advanced NLP models not available: {e}")
            self.nlp = None
            self.sentiment_pipeline = None
        
        # Initialize APIs
        self.init_news_api()
        self.init_reddit_api()
        self.init_twitter_api()
    
    def init_news_api(self):
        """Initialize NewsAPI client"""
        try:
            self.newsapi = NewsApiClient(api_key=self.news_api_key) if self.news_api_key else None
        except Exception as e:
            self.logger.error(f"NewsAPI initialization error: {e}")
            self.newsapi = None
    
    def init_reddit_api(self):
        """Initialize Reddit API client"""
        try:
            self.reddit = praw.Reddit(
                client_id=self.reddit_client_id,
                client_secret=self.reddit_client_secret,
                user_agent=self.reddit_user_agent
            ) if self.reddit_client_id and self.reddit_client_secret else None
        except Exception as e:
            self.logger.error(f"Reddit API initialization error: {e}")
            self.reddit = None
    
    def init_twitter_api(self):
        """Initialize Twitter API client"""
        if not tweepy:
            self.logger.warning("Tweepy not installed. Twitter sentiment disabled.")
            self.twitter_api = None
            return
        
        try:
            if (self.twitter_consumer_key and self.twitter_consumer_secret and 
                self.twitter_access_token and self.twitter_access_token_secret):
                auth = tweepy.OAuthHandler(
                    self.twitter_consumer_key, 
                    self.twitter_consumer_secret
                )
                auth.set_access_token(
                    self.twitter_access_token, 
                    self.twitter_access_token_secret
                )
                self.twitter_api = tweepy.API(auth)
            else:
                self.twitter_api = None
        except Exception as e:
            self.logger.error(f"Twitter API initialization error: {e}")
            self.twitter_api = None
    
    def fetch_news_api_articles(self, ticker: str, days: int = 30) -> List[Dict[str, Any]]:
        """Fetch articles from NewsAPI"""
        if not self.newsapi:
            return []
        
        try:
            news = self.newsapi.get_everything(
                q=ticker,
                language='en',
                sort_by='publishedAt',
                page_size=50
            )
            return news.get('articles', [])
        except Exception as e:
            self.logger.error(f"NewsAPI fetch error for {ticker}: {e}")
            return []
    
    def fetch_reddit_posts(self, ticker: str, days: int = 30) -> List[Dict[str, Any]]:
        """Fetch Reddit posts mentioning the ticker"""
        if not self.reddit:
            return []
        
        try:
            subreddits = ['stocks', 'investing', 'wallstreetbets']
            posts = []
            for subreddit_name in subreddits:
                subreddit = self.reddit.subreddit(subreddit_name)
                new_posts = subreddit.search(ticker, limit=20)
                posts.extend([
                    {
                        'title': post.title,
                        'text': post.selftext,
                        'source': f'reddit.com/r/{subreddit_name}'
                    } for post in new_posts
                ])
            return posts
        except Exception as e:
            self.logger.error(f"Reddit fetch error for {ticker}: {e}")
            return []
    
    def fetch_twitter_tweets(self, ticker: str, days: int = 30) -> List[Dict[str, Any]]:
        """Fetch Twitter tweets mentioning the ticker"""
        if not self.twitter_api:
            return []
        
        try:
            tweets = self.twitter_api.search_tweets(
                q=ticker, 
                count=50
            )
            return [
                {
                    'text': tweet.text,
                    'source': 'twitter.com'
                } for tweet in tweets
            ]
        except Exception as e:
            self.logger.error(f"Twitter fetch error for {ticker}: {e}")
            return []
    
    def advanced_sentiment_analysis(self, text: str) -> Dict[str, float]:
        """Score text sentiment using whichever NLP backends are available"""
        if not text:
            return {'textblob': 0.0}

        scores = {'textblob': TextBlob(text).sentiment.polarity}

        if self.sentiment_pipeline:
            try:
                result = self.sentiment_pipeline(text[:512])[0]
                sign = 1 if result['label'].upper().startswith('POS') else -1
                scores['transformer'] = sign * result['score']
            except Exception as e:
                self.logger.warning(f"Transformer sentiment failed: {e}")

        return scores

    def extract_advanced_themes(self, sources: List[Dict[str, Any]], top_n: int = 5) -> List[str]:
        """Extract the most common keyword themes across all source texts"""
        combined_text = ' '.join(
            f"{source.get('title', '') or ''} {source.get('text', '') or ''}"
            for source in sources
        ).strip()

        if not combined_text:
            return []

        if self.nlp:
            doc = self.nlp(combined_text)
            candidates = [
                chunk.text.lower().strip() for chunk in doc.noun_chunks
                if len(chunk.text.strip()) > 2
            ]
        else:
            stopwords = set(nltk.corpus.stopwords.words('english'))
            words = re.findall(r'\b[a-zA-Z]{4,}\b', combined_text.lower())
            candidates = [w for w in words if w not in stopwords]

        if not candidates:
            return []

        return [theme for theme, _ in Counter(candidates).most_common(top_n)]

    def get_comprehensive_sentiment(self, ticker: str) -> Dict[str, Any]:
        """
        Generate comprehensive multi-source sentiment analysis
        
        Args:
            ticker (str): Stock ticker symbol
        
        Returns:
            Dict[str, Any]: Comprehensive sentiment analysis
        """
        try:
            # Fetch from multiple sources
            news_articles = self.fetch_news_api_articles(ticker)
            reddit_posts = self.fetch_reddit_posts(ticker)
            twitter_tweets = self.fetch_twitter_tweets(ticker)
            
            all_sources = news_articles + reddit_posts + twitter_tweets
            
            if not all_sources:
                return {
                    'total_sources': 0,
                    'average_sentiment': 0,
                    'sentiment_distribution': {
                        'positive': 0,
                        'neutral': 0,
                        'negative': 0
                    },
                    'key_themes': [],
                    'detailed_sentiments': []
                }
            
            # Sentiment Analysis
            detailed_sentiments = [
                {
                    'text': source.get('title', '') or source.get('text', ''),
                    'source': source.get('source', 'Unknown'),
                    'sentiments': self.advanced_sentiment_analysis(
                        source.get('title', '') or source.get('text', '')
                    )
                } for source in all_sources
            ]
            
            # Aggregate sentiments
            sentiment_scores = [
                sum(sent['sentiments'].values()) / len(sent['sentiments'])
                for sent in detailed_sentiments
            ]
            
            # Sentiment Distribution
            sentiment_distribution = {
                'positive': sum(1 for score in sentiment_scores if score > 0.2),
                'neutral': sum(1 for score in sentiment_scores if abs(score) <= 0.2),
                'negative': sum(1 for score in sentiment_scores if score < -0.2)
            }
            
            return {
                'total_sources': len(all_sources),
                'average_sentiment': sum(sentiment_scores) / len(sentiment_scores),
                'sentiment_distribution': sentiment_distribution,
                'key_themes': self.extract_advanced_themes(all_sources),
                'detailed_sentiments': detailed_sentiments
            }
        
        except Exception as e:
            self.logger.error(f"Comprehensive sentiment analysis error: {e}")
            return {}