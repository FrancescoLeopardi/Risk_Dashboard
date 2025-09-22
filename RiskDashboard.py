#%pip install matplotlib yfinance pandas numpy openpyxl seaborn statsmodels riskparityportfolio quadprog arch
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timedelta
import sys
import os
import seaborn as sns
import riskparityportfolio as rp
import quadprog
from scipy.stats import norm
import statsmodels.api as sm
from arch import arch_model
from statsmodels.regression.rolling import RollingOLS

class BacktestEngine:

    def __init__(self, returns, strategy, rebal_freq='ME'):
        """
        Explanation of parameters:
        - returns: DataFrame of daily returns with datetime index and asset tickers as columns
        - rebal_freq: Frequency of rebalancing (e.g., 'ME' for month-end)
        - strategy: Strategy to use for portfolio construction (e.g., 'risk_parity')
        """
        self.returns = returns
        self.rebal_freq=rebal_freq
        self.strategy = strategy
        self.monthly_dates = self._get_rebalancing_dates()

    def _get_rebalancing_dates(self):
        """Gets the rebalancing dates based on the frequency"""
        rebal_dates = pd.date_range(start=self.returns.index[0], end=datetime.today(), freq=self.rebal_freq)
        rebal_dates = rebal_dates.union([pd.Timestamp(datetime.today().date())]).drop_duplicates()
        return rebal_dates
    
    def _weights_on_date(self, date):
        """Calculates the weights on a specific date"""

        if self.strategy == 'risk_parity':

            if date == self.monthly_dates[0]:
                b = np.vstack([1/len(self.returns.columns)] * (len(self.returns.columns)))
                # Calculate covariance using all available data up to this date
                cov_matrix = self.returns[self.returns.index <= date].cov()
                my_portfolio = rp.RiskParityPortfolio(covariance=cov_matrix.values, budget=b.flatten())
                my_portfolio.design()
                return my_portfolio.weights
            else:
                b = np.vstack([1/len(self.returns.columns)] * (len(self.returns.columns)))
                # Calculate covariance using data from the last month
                cov_matrix = self.returns[(self.returns.index <= date) & (self.returns.index >= date - pd.offsets.MonthEnd())].cov()
                my_portfolio = rp.RiskParityPortfolio(covariance=cov_matrix.values, budget=b.flatten())
                my_portfolio.design()
                return my_portfolio.weights
        elif self.strategy == 'equal_weight':
            return np.array([1/self.returns.shape[1]] * self.returns.shape[1])
        
        elif self.strategy == 'vol_targeting':
            if date == self.monthly_dates[0]:
                # Set penalty for vol
                b = 1/(self.returns[self.returns.index <= date].std(axis=0))
                b = np.vstack(b)
                # Calculate covariance using all available data up to this date
                cov_matrix = self.returns[self.returns.index <= date].cov()
                my_portfolio = rp.RiskParityPortfolio(covariance=cov_matrix.values, budget=b.flatten())
                my_portfolio.design()
                return my_portfolio.weights
            else:
                # Set penalty for vol
                b = 1/(self.returns[self.returns.index <= date].std(axis=0))
                b = np.vstack(b)
                # Calculate covariance using data from the last month
                cov_matrix = self.returns[(self.returns.index <= date) & (self.returns.index >= date - pd.offsets.MonthEnd())].cov()
                my_portfolio = rp.RiskParityPortfolio(covariance=cov_matrix.values, budget=b.flatten())
                my_portfolio.design()
                return my_portfolio.weights
            
        
    def run_backtest(self, plot=False):
        
        # calculate monthly weights
        weights_dict = {}
        portfolio_returns = pd.Series(index = self.returns.index)

        for date in self.monthly_dates:
            # Base case of first month
            if date == self.monthly_dates[0]:

                weights_dict[date] = self._weights_on_date(date)

                # Calculate portfolio returns for the first month
                weighted_returns_daily_thismonth = self.returns[self.returns.index <= date].mul(weights_dict[self.monthly_dates[0]], axis=1).sum(axis=1)
                portfolio_returns[weighted_returns_daily_thismonth.index] = weighted_returns_daily_thismonth

            else:
                # Calculate covariance using data from the last month
                weights_dict[date] = self._weights_on_date(date)

                # Calculate the portfolio returns for this month
                weighted_returns_daily_thismonth = self.returns[(self.returns.index <= date) & (self.returns.index >= date - pd.offsets.MonthEnd())].mul(weights_dict[date], axis=1).sum(axis=1)
                portfolio_returns[weighted_returns_daily_thismonth.index] = weighted_returns_daily_thismonth

        if plot == True:
            # Calculate cumularitve returns
            cum_portfolio_returns = np.log(1 + portfolio_returns).cumsum()
            cum_portfolio_returns = np.exp(cum_portfolio_returns) - 1

            plt.figure(figsize=(12, 6))
            plt.plot(cum_portfolio_returns.index, cum_portfolio_returns, label=f'{self.strategy} Portfolio Cumulative Returns', color='blue')
            plt.title('Cumulative Returns Over Time')
            plt.xlabel('Date')
            plt.ylabel('Cumulative Returns')
            plt.legend()
            plt.grid(True)
            plt.show()

        return portfolio_returns


class RiskMetrics:
    def __init__(self, returns):
        self.returns = returns

    def get_var(self, confidence_level=0.95, method='historical'):

        """Assumes returns are normally distributed"""

        if method == 'historical':
            """Calculates the Value at Risk (VaR) at a given confidence level. 
            Samples from historical distribution, takes the percentile"""
            if not 0 < confidence_level < 1:
                raise ValueError("Confidence level must be between 0 and 1.")
            var = np.percentile(self.returns.dropna(), (1 - confidence_level) * 100)
            return var
        elif method == 'analytical':
            """
            Calculates the Value at Risk (VaR) using the analytical method
            Fits the data to a normal distribution, then samples from it
            - Uses EWMA to estimate means and standard deviations (industry standard)
            """
            if not 0 < confidence_level < 1:
                raise ValueError("Confidence level must be between 0 and 1.")
            mean = self.returns.ewm(alpha=1-confidence_level).mean().iloc[-1]
            std_dev = self.returns.ewm(alpha=1-confidence_level).std().iloc[-1]
            var = norm.ppf(1 - confidence_level, mean, std_dev)
            return var
        elif method == 'monte_carlo':
            """
            Calculates the Value at Risk (VaR) using the Monte Carlo simulation method
            Simulates 10000 returns from normal distribution, then takes the percentile
            - Uses EWMA to estimate means and standard deviations (industry standard)
            """
            if not 0 < confidence_level < 1:
                raise ValueError("Confidence level must be between 0 and 1.")
            mean = self.returns.ewm(alpha=1-confidence_level).mean().iloc[-1]
            std_dev = self.returns.ewm(alpha=1-confidence_level).std().iloc[-1]
            simulated_returns = np.random.normal(mean, std_dev, 10000)
            var = np.percentile(simulated_returns, (1 - confidence_level) * 100)
            return var
        

    def get_cvar(self, confidence_level=0.95):
        """Calculates the Conditional Value at Risk (CVaR) at a given confidence level"""
        if not 0 < confidence_level < 1:
            raise ValueError("Confidence level must be between 0 and 1.")
        var = self.get_var(confidence_level)
        cvar = self.returns[self.returns <= var].mean()
        return cvar
    
    def get_volatility(self, method, alpha=0.7, kind = 'conditional', horizon=1):

        """ 
        Std = on average, how volatile has it been? Longer term measure of volatility.
        Takes an alpha parameter. The higher the alpha, the more weight is given to recent periods.

        GARCH = “given recent shocks, how volatile is it right now and tomorrow? It is a
        time-varying forecast of volatility based on recent shocks.

        EWMA = gives higher weights to more recent vols periods.
        ”"""

        if method=='simple':
            """Calculates the daily volatility of the returns"""
            daily_volatility = self.returns.std()
            return daily_volatility 
        elif method=='GARCH':
            try:
                cleaned_returns = self.returns.dropna()
                model = arch_model(cleaned_returns, vol="Garch", p=1, q=1, rescale=False)
                results = model.fit(disp="off")
                if kind == 'conditional':
                    volatility = results.conditional_volatility
                    return volatility.iloc[-1]
                elif kind == 'forecast':
                    forecast = results.forecast(horizon=horizon)
                    volatility_forecast = np.sqrt(forecast.variance.values[-1, horizon-1])
                    return volatility_forecast 
                else:
                    raise ValueError("Kind must be 'conditional' or 'forecast'.")
            except Exception as e:
                print(f"Error in GARCH model fitting: {e}... Going back to EWMA")
                std_dev = self.returns.ewm(alpha=alpha).std().iloc[-1]
                return std_dev
        
        elif method=='EWMA':
            std_dev = self.returns.ewm(alpha=alpha).std().iloc[-1]
        return std_dev
    
    def get_sharpe_ratio(self, risk_free_rate=0.02, method='EWMA', kind='conditional', horizon=1):
        """Calculates the Sharpe Ratio of the returns"""
        excess_returns = self.returns - (risk_free_rate / 252)  # Daily risk-free rate
        mean_return = excess_returns.mean()
        annualized_volatility = self.get_volatility(method=method, kind=kind, horizon=horizon)
        sharpe_ratio = mean_return / annualized_volatility
        return sharpe_ratio
    def get_max_drawdown(self):
        """Calculates the Maximum Drawdown of the returns"""
        cumulative_returns = (1 + self.returns).cumprod()
        peak = cumulative_returns.cummax()
        drawdown = (cumulative_returns - peak) / peak
        max_drawdown = drawdown.min()
        return max_drawdown
    def get_fama_french_exposure(self, fama_french_factors, window = None, method = 'static', rf = 0.02 / 252, plot=False):
       
        fama_french_factors = pd.read_csv(current_path+"/F-F_Research_Data_5_Factors_2x3_daily.csv", skiprows=3, index_col=0)
        """Calculates the exposure to Fama-French factors using linear regression"""
        fama_french_factors = fama_french_factors[fama_french_factors.index != 'Copyright 2025 Eugene F. Fama and Kenneth R. French']
        fama_french_factors = fama_french_factors / 100
        fama_french_factors.loc[:, ['SMB', 'HML', 'RMW', 'CMA']] = fama_french_factors.loc[:, ['SMB', 'HML', 'RMW', 'CMA']].sub(fama_french_factors.loc[:, 'RF'], axis=0)
        fama_french_factors.index = pd.to_datetime(fama_french_factors.index, format='%Y%m%d')  
        regressable_data = pd.merge(pd.DataFrame(self.returns), fama_french_factors, left_index=True, right_index=True, how='inner')
        regressable_data.iloc[:, 0] = regressable_data.iloc[:, 0].sub(regressable_data.loc[:, 'RF'])

        if method == 'static':
            y = regressable_data.iloc[:, 0].copy()
            X = sm.add_constant(regressable_data.iloc[:, 1:].copy())
            model = sm.OLS(y, X).fit()
            return pd.DataFrame(model.params).T
        elif method == 'dynamic':
            # Prepare the data
            y = regressable_data.iloc[:, 0].copy()
            X = sm.add_constant(regressable_data.loc[:, ['Mkt-RF','SMB','HML','RMW','CMA']].copy())

            # Use RollingOLS with a 100-day window
            rolling_model = RollingOLS(y, X, window=window)
            rolling_results = rolling_model.fit()

            if plot == True:
                rolling_params = rolling_results.params
                plt.figure(figsize=(14, 8))
                for column in rolling_params.columns:
                    plt.plot(rolling_params.index, rolling_params[column], label=column)
                plt.title('Rolling Fama-French Factor Exposures')
                plt.xlabel('Date')
                plt.ylabel('Exposure')
                plt.legend()
                plt.xticks(rotation=45)
                plt.grid()
                plt.show()

            return rolling_results.params
            
        
        # elif method == 'dynamic':
        #     for date in regressable_data.index:
        


    #def get_risk_contributions(self, weights):

    def return_distribution(self):
        """Plots the distribution of returns"""
        plt.figure(figsize=(10, 6))
        sns.histplot(self.returns, bins=50, kde=True)
        plt.title('Return Distribution')
        plt.xlabel('Returns')
        plt.ylabel('Frequency')
        plt.show()

    def interest_rate_shock(self, scenarios):
        """Analyzes the impact of different market scenarios on the portfolio returns"""

    # def mean_return(self, method='unbiased'):
    #     if method == 'unbiased':
    #     elif method == 'arithmetic':
    #     elif method == 'geometric':   
    #     else:
    #         raise ValueError("Method must be 'unbiased', 'arithmetic', or 'geometric'.")

    def efficient_frontier(self, target_returns):
        """Calculates the efficient frontier for a range of target returns"""
        pass
    
    def kalman_filter(self):
        """Applies a Kalman filter to the returns to estimate the underlying state"""
        pass     
