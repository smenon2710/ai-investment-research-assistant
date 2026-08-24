import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, Any, List
import logging
from datetime import datetime

class FundamentalAnalysisAgent:
    def __init__(self, ticker: str):
        """
        Advanced Fundamental Analysis Agent
        
        Args:
            ticker (str): Stock ticker symbol
        """
        self.ticker = ticker.upper()
        self.stock = yf.Ticker(self.ticker)
        self.logger = logging.getLogger(__name__)
    
    def get_income_statement(self) -> pd.DataFrame:
        """
        Fetch and process income statement
        
        Returns:
            pd.DataFrame: Processed income statement
        """
        try:
            income_stmt = self.stock.financials
            if income_stmt.empty:
                return pd.DataFrame()
            
            # Rename columns for clarity
            income_stmt.columns = [col.strftime('%Y-%m-%d') for col in income_stmt.columns]
            
            # Calculate additional metrics
            income_stmt.loc['Net Profit Margin %'] = (income_stmt.loc['Net Income'] / income_stmt.loc['Total Revenue']) * 100
            income_stmt.loc['Operating Margin %'] = (income_stmt.loc['Operating Income'] / income_stmt.loc['Total Revenue']) * 100
            
            return income_stmt
        except Exception as e:
            self.logger.error(f"Error fetching income statement for {self.ticker}: {e}")
            return pd.DataFrame()
    
    def get_balance_sheet(self) -> pd.DataFrame:
        """
        Fetch and process balance sheet
        
        Returns:
            pd.DataFrame: Processed balance sheet
        """
        try:
            balance_sheet = self.stock.balance_sheet
            if balance_sheet.empty:
                return pd.DataFrame()
            
            # Rename columns for clarity
            balance_sheet.columns = [col.strftime('%Y-%m-%d') for col in balance_sheet.columns]
            
            # Calculate additional financial metrics
            balance_sheet.loc['Current Ratio'] = (balance_sheet.loc['Current Assets'] /
                                                  balance_sheet.loc['Current Liabilities'])
            balance_sheet.loc['Debt to Equity Ratio'] = (balance_sheet.loc['Total Liabilities Net Minority Interest'] /
                                                         balance_sheet.loc['Stockholders Equity'])
            
            return balance_sheet
        except Exception as e:
            self.logger.error(f"Error fetching balance sheet for {self.ticker}: {e}")
            return pd.DataFrame()
    
    def get_cash_flow_statement(self) -> pd.DataFrame:
        """
        Fetch and process cash flow statement
        
        Returns:
            pd.DataFrame: Processed cash flow statement
        """
        try:
            cash_flow = self.stock.cashflow
            if cash_flow.empty:
                return pd.DataFrame()
            
            # Rename columns for clarity
            cash_flow.columns = [col.strftime('%Y-%m-%d') for col in cash_flow.columns]
            
            # Calculate additional cash flow metrics
            if 'Free Cash Flow' not in cash_flow.index:
                cash_flow.loc['Free Cash Flow'] = (cash_flow.loc['Operating Cash Flow'] -
                                                   cash_flow.loc['Capital Expenditure'])
            cash_flow.loc['Cash Flow to Debt Ratio'] = (cash_flow.loc['Operating Cash Flow'] /
                                                        self.get_balance_sheet().loc['Total Liabilities Net Minority Interest'])
            
            return cash_flow
        except Exception as e:
            self.logger.error(f"Error fetching cash flow statement for {self.ticker}: {e}")
            return pd.DataFrame()
    
    def calculate_financial_ratios(self) -> Dict[str, Any]:
        """
        Compute comprehensive financial ratios
        
        Returns:
            Dict[str, Any]: Advanced financial ratio analysis
        """
        try:
            # Fetch financial statements
            income_stmt = self.get_income_statement()
            balance_sheet = self.get_balance_sheet()
            cash_flow = self.get_cash_flow_statement()
            
            # Ensure we have data
            if income_stmt.empty or balance_sheet.empty or cash_flow.empty:
                return {}
            
            # Most recent financial period
            latest_period = income_stmt.columns[0]
            
            # Profitability Ratios
            profitability = {
                'Return on Equity (ROE)': (income_stmt.loc['Net Income', latest_period] /
                                           balance_sheet.loc['Stockholders Equity', latest_period]) * 100,
                'Return on Assets (ROA)': (income_stmt.loc['Net Income', latest_period] / 
                                           balance_sheet.loc['Total Assets', latest_period]) * 100,
                'Net Profit Margin': income_stmt.loc['Net Profit Margin %', latest_period],
                'Operating Margin': income_stmt.loc['Operating Margin %', latest_period]
            }
            
            # Liquidity Ratios
            liquidity = {
                'Current Ratio': balance_sheet.loc['Current Ratio', latest_period],
                'Quick Ratio': ((balance_sheet.loc['Current Assets', latest_period] -
                                 balance_sheet.loc['Inventory', latest_period]) /
                                balance_sheet.loc['Current Liabilities', latest_period]),
                'Cash Ratio': (balance_sheet.loc['Cash And Cash Equivalents', latest_period] /
                               balance_sheet.loc['Current Liabilities', latest_period])
            }
            
            # Leverage Ratios
            leverage = {
                'Debt to Equity Ratio': balance_sheet.loc['Debt to Equity Ratio', latest_period],
                'Debt to Assets Ratio': (balance_sheet.loc['Total Liabilities Net Minority Interest', latest_period] / 
                                         balance_sheet.loc['Total Assets', latest_period]),
                'Interest Coverage Ratio': (income_stmt.loc['Operating Income', latest_period] / 
                                            abs(income_stmt.loc['Interest Expense', latest_period]))
            }
            
            # Efficiency Ratios
            efficiency = {
                'Asset Turnover Ratio': (income_stmt.loc['Total Revenue', latest_period] / 
                                         balance_sheet.loc['Total Assets', latest_period]),
                'Inventory Turnover': (income_stmt.loc['Cost Of Revenue', latest_period] / 
                                       balance_sheet.loc['Inventory', latest_period]),
                'Receivables Turnover': (income_stmt.loc['Total Revenue', latest_period] / 
                                         balance_sheet.loc['Accounts Receivable', latest_period])
            }
            
            # Cash Flow Metrics
            cash_flow_metrics = {
                'Operating Cash Flow Ratio': (cash_flow.loc['Operating Cash Flow', latest_period] /
                                              income_stmt.loc['Total Revenue', latest_period]),
                'Free Cash Flow': cash_flow.loc['Free Cash Flow', latest_period],
                'Cash Flow to Debt Ratio': cash_flow.loc['Cash Flow to Debt Ratio', latest_period]
            }
            
            return {
                'profitability': profitability,
                'liquidity': liquidity,
                'leverage': leverage,
                'efficiency': efficiency,
                'cash_flow': cash_flow_metrics
            }
        except Exception as e:
            self.logger.error(f"Error calculating financial ratios for {self.ticker}: {e}")
            return {}
    
    def analyze_financial_health(self) -> Dict[str, Any]:
        """
        Comprehensive financial health assessment
        
        Returns:
            Dict[str, Any]: Detailed financial health analysis
        """
        try:
            # Get comprehensive financial data
            ratios = self.calculate_financial_ratios()
            info = self.stock.info
            
            # Initialize health score components
            health_score = {
                'profitability_score': 0,
                'liquidity_score': 0,
                'leverage_score': 0,
                'efficiency_score': 0,
                'overall_score': 0
            }
            
            # Profitability Assessment
            if (ratios.get('profitability', {}).get('Return on Equity (ROE)') or 0) > 15:
                health_score['profitability_score'] += 25
            
            # Liquidity Assessment
            if ratios.get('liquidity', {}).get('Current Ratio', 0) > 1.5:
                health_score['liquidity_score'] += 25
            
            # Leverage Assessment
            debt_to_equity = ratios.get('leverage', {}).get('Debt to Equity Ratio', float('inf'))
            if debt_to_equity < 1:
                health_score['leverage_score'] += 25
            
            # Efficiency Assessment
            asset_turnover = ratios.get('efficiency', {}).get('Asset Turnover Ratio', 0)
            if asset_turnover > 0.5:
                health_score['efficiency_score'] += 25
            
            # Calculate overall health score
            health_score['overall_score'] = sum(health_score.values()) / 4
            
            return {
                'financial_ratios': ratios,
                'health_score': health_score,
                'valuation': {
                    'market_cap': info.get('marketCap', 'N/A'),
                    'enterprise_value': info.get('enterpriseValue', 'N/A'),
                    'trailing_pe': info.get('trailingPE', 'N/A'),
                    'forward_pe': info.get('forwardPE', 'N/A'),
                    'price_to_book': info.get('priceToBook', 'N/A')
                }
            }
        except Exception as e:
            self.logger.error(f"Error analyzing financial health for {self.ticker}: {e}")
            return {}
    
    def generate_financial_summary(self) -> Dict[str, Any]:
        """
        Generate a comprehensive financial summary
        
        Returns:
            Dict[str, Any]: Detailed financial summary
        """
        try:
            # Gather all financial insights
            health_analysis = self.analyze_financial_health()
            income_stmt = self.get_income_statement()
            
            # Latest financial period
            latest_period = income_stmt.columns[0] if not income_stmt.empty else 'N/A'
            
            return {
                'ticker': self.ticker,
                'latest_financial_period': latest_period,
                'financial_health': health_analysis,
                'key_metrics': {
                    'total_revenue': income_stmt.loc['Total Revenue', latest_period] if latest_period != 'N/A' else 'N/A',
                    'net_income': income_stmt.loc['Net Income', latest_period] if latest_period != 'N/A' else 'N/A',
                    'earnings_per_share': self.stock.info.get('trailingEps', 'N/A'),
                    'dividend_yield': self.stock.info.get('dividendYield', 'N/A')
                }
            }
        except Exception as e:
            self.logger.error(f"Error generating financial summary for {self.ticker}: {e}")
            return {}