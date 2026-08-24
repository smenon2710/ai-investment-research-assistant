import yfinance as yf
import pandas as pd
import numpy as np
import pandas_ta as ta
from typing import Dict, Any, List
import requests
from datetime import datetime, timedelta
import logging

class MarketDataAgent:
    def __init__(self, ticker: str):
        """
        Advanced Market Data Agent for comprehensive stock analysis
        
        Args:
            ticker (str): Stock ticker symbol
        """
        self.ticker = ticker.upper()
        self.stock = yf.Ticker(self.ticker)
        self.logger = logging.getLogger(__name__)
        
    def get_fundamental_data(self) -> Dict[str, Any]:
        """
        Fetch comprehensive fundamental financial data
        
        Returns:
            Dict[str, Any]: Detailed fundamental stock information
        """
        try:
            info = self.stock.info
            return {
                # Company Information
                'company_name': info.get('longName', 'N/A'),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'full_time_employees': info.get('fullTimeEmployees', 'N/A'),
                'business_summary': info.get('longBusinessSummary', 'N/A'),
                
                # Valuation Metrics
                'market_cap': info.get('marketCap', 'N/A'),
                'enterprise_value': info.get('enterpriseValue', 'N/A'),
                'trailing_pe': info.get('trailingPE', 'N/A'),
                'forward_pe': info.get('forwardPE', 'N/A'),
                'price_to_book': info.get('priceToBook', 'N/A'),
                'price_to_sales': info.get('priceToSalesTrailing12Months', 'N/A'),
                
                # Profitability Metrics
                'profit_margin': info.get('profitMargins', 'N/A'),
                'operating_margin': info.get('operatingMargins', 'N/A'),
                'return_on_assets': info.get('returnOnAssets', 'N/A'),
                'return_on_equity': info.get('returnOnEquity', 'N/A'),
                
                # Dividend Information
                'dividend_rate': info.get('dividendRate', 'N/A'),
                'dividend_yield': info.get('dividendYield', 'N/A'),
                'ex_dividend_date': info.get('exDividendDate', 'N/A'),
                
                # Growth Metrics
                'earnings_growth': info.get('earningsGrowth', 'N/A'),
                'revenue_growth': info.get('revenueGrowth', 'N/A'),
                
                # Debt Metrics
                'total_debt': info.get('totalDebt', 'N/A'),
                'total_cash': info.get('totalCash', 'N/A'),
                'debt_to_equity': info.get('debtToEquity', 'N/A')
            }
        except Exception as e:
            self.logger.error(f"Error fetching fundamental data for {self.ticker}: {e}")
            return {}
    
    def get_historical_prices(self, period: str = '1y', interval: str = '1d') -> pd.DataFrame:
        """
        Fetch detailed historical price data with technical indicators
        
        Args:
            period (str): Time period for historical data
            interval (str): Interval between data points
        
        Returns:
            pd.DataFrame: Historical price data with technical indicators
        """
        try:
            df = self.stock.history(period=period, interval=interval)
            if df.empty:
                return df

            # Add comprehensive technical indicators
            df['RSI'] = ta.rsi(df['Close'], length=14)

            macd_df = ta.macd(df['Close'])
            if macd_df is not None:
                df['MACD'] = macd_df['MACD_12_26_9']
                df['MACD_signal'] = macd_df['MACDs_12_26_9']
            else:
                df['MACD'] = np.nan
                df['MACD_signal'] = np.nan

            # Bollinger Bands
            bbands = ta.bbands(df['Close'], length=20)
            if bbands is not None:
                df['BB_upper'] = bbands['BBU_20_2.0_2.0']
                df['BB_middle'] = bbands['BBM_20_2.0_2.0']
                df['BB_lower'] = bbands['BBL_20_2.0_2.0']
            
            # Moving Averages
            df['MA_20'] = df['Close'].rolling(window=20).mean()
            df['MA_50'] = df['Close'].rolling(window=50).mean()
            df['MA_200'] = df['Close'].rolling(window=200).mean()
            
            return df
        except Exception as e:
            self.logger.error(f"Error fetching historical prices for {self.ticker}: {e}")
            return pd.DataFrame()
    
    def calculate_volatility(self, period: int = 30) -> Dict[str, float]:
        """
        Calculate advanced volatility metrics
        
        Args:
            period (int): Number of days for volatility calculation
        
        Returns:
            Dict[str, float]: Volatility metrics
        """
        try:
            historical_data = self.get_historical_prices(period=f'{period}d')
            returns = historical_data['Close'].pct_change()
            
            return {
                'standard_deviation': returns.std(),
                'variance': returns.var(),
                'annualized_volatility': returns.std() * np.sqrt(252),  # Annualize
                'max_drawdown': (historical_data['Close'] / historical_data['Close'].cummax() - 1).min()
            }
        except Exception as e:
            self.logger.error(f"Error calculating volatility for {self.ticker}: {e}")
            return {}
    
    def get_options_data(self) -> Dict[str, Any]:
        """
        Fetch comprehensive options chain data
        
        Returns:
            Dict[str, Any]: Options chain summary
        """
        try:
            options = self.stock.options
            
            if not options:
                return {}
            
            # Get nearest expiration
            nearest_expiry = options[0]
            
            calls = self.stock.option_chain(nearest_expiry).calls
            put = self.stock.option_chain(nearest_expiry).puts
            
            return {
                'expiration_date': nearest_expiry,
                'call_options_summary': {
                    'total_volume': calls['volume'].sum(),
                    'open_interest': calls['openInterest'].sum(),
                    'implied_volatility': calls['impliedVolatility'].mean()
                },
                'put_options_summary': {
                    'total_volume': put['volume'].sum(),
                    'open_interest': put['openInterest'].sum(),
                    'implied_volatility': put['impliedVolatility'].mean()
                }
            }
        except Exception as e:
            self.logger.error(f"Error fetching options data for {self.ticker}: {e}")
            return {}
    
    def get_advanced_metrics(self) -> Dict[str, Any]:
        """
        Compute advanced stock metrics and insights
        
        Returns:
            Dict[str, Any]: Comprehensive stock metrics
        """
        try:
            fundamental_data = self.get_fundamental_data()
            historical_data = self.get_historical_prices()
            volatility = self.calculate_volatility()
            options_data = self.get_options_data()
            
            return {
                'fundamentals': fundamental_data,
                'price_history': {
                    'current_price': historical_data['Close'].iloc[-1],
                    'volume': historical_data['Volume'].iloc[-1],
                    'price_change_1d': historical_data['Close'].pct_change().iloc[-1],
                    'price_change_1w': historical_data['Close'].pct_change(periods=7).iloc[-1],
                    'price_change_1m': historical_data['Close'].pct_change(periods=30).iloc[-1]
                },
                'technical_indicators': {
                    'rsi': historical_data['RSI'].iloc[-1],
                    'macd': historical_data['MACD'].iloc[-1],
                    'macd_signal': historical_data['MACD_signal'].iloc[-1]
                },
                'volatility': volatility,
                'options_summary': options_data
            }
        except Exception as e:
            self.logger.error(f"Error computing advanced metrics for {self.ticker}: {e}")
            return {}
    
    def get_stock_summary(self) -> Dict[str, Any]:
        """
        Generate comprehensive stock summary
        
        Returns:
            Dict[str, Any]: Comprehensive stock analysis
        """
        return self.get_advanced_metrics()