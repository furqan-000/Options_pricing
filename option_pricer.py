"""
Building on topics learned from Akuna Captial Options Pricing course 
The goal was to apply Monte Carlo methods to make a accurate and fast
simulator that also has visualizations to help understand the models better.
"""

import numpy as np 
import matplotlib.pyplot as plt
from scipy.stats import norm
from mpl_toolkits.mplot3d import Axes3D   # Used to made 3D plots
import time

class OptionPricing:
    def __init__(self, S0 = 100.0, strike_price = 100.0, risk_free = 0.05, volatility = 0.2, T = 1.0):
        """
        First initialize parameters 
        S0 - inital stock price, so its where we are starting
        strike_price - where we can buy/sell at in the future
        risk_free - "Safe" interest rate
        volatility - describes how the stock price moves (e.g higher = riskier)
        T - time in years for maturity 
        """

        self.S0 = S0
        self.strike_price = strike_price
        self.risk_free = risk_free
        self.volatility = volatility
        self.T = T

    def black_scholes_price(self, option_type = 'call'):
        """
        Use this function to help calculate Black-Scholes meaning it will give us the exact
        theoretical price to check if our Monte Carlo simulation is working properly.
        """

        # d1 & d2 come from the Black-Scholes formula
        # Helps us measure how far "in money" the option really is

        d1 = (np.log(self.S0 / self.strike_price) + (self.risk_free + 0.5 * self.volatility**2) * self.T) / (self.volatility * np.sqrt(self.T))

        d2 = d1 - self.volatility * np.sqrt(self.T)

        # Black-Scholes Formula
        # Call option = current price * probability_term - discounted_strike * probability_term

        if option_type == 'call':
            price = self.S0 * norm.cdf(d1) - self.strike_price * np.exp(-self.risk_free * self.T) * norm.cdf(d2)
        
        else:
            price = self.strike_price * np.exp(-self.risk_free * self.T) * norm.cdf(-d2) - self.S0 * norm.cdf(-d1)

        return price

    def monte_carlo_vectorized(self, n_simulations = 100000, n_steps = 252, option_type = 'call'):
        """
        VECTORIZED simulation - so it simulates thousands of possible future stock prices to estimate option value

        The approach is that instead looping through each simulation one by one, we generate ALL random numbers 
        at once using Numpy's vectorization
        """
       
        # Breaks times into smaller steps

        time_step = self.T / n_steps

        # Generates ALL random movements for ALL simulations at once

        random_shocks = np.random.normal(0, 1, size = (n_simulations, n_steps))

        # Calculates daily percentage changes using Black-Scholes models assumption
        # Therefore each day we see that the stock price is multiplied by a random growth factor
      
        daily_returns = np.exp((self.risk_free - 0.5 * self.volatility**2) * time_step  + self.volatility * np.sqrt(time_step) * random_shocks)

        # Multiply all daily growth factors together to get full price paths
        
        price_paths = self.S0 * np.cumprod(daily_returns, axis=1)
       
        ST = price_paths[:, -1]
        
        if option_type == 'call':
            payoffs = np.maximum(ST - self.strike_price, 0)

        else: 
            payoffs = np.maximum(self.strike_price - ST, 0)
            

        price = np.exp(-self.risk_free * self.T) * np.mean(payoffs)
        
        self.price_paths = price_paths
        self.ST = ST
        
        return price, payoffs
    
    def calculate_greeks(self, mc_price, option_type = 'call'):
        """
        Calculate "Greeks" meaning it measures how sensitive the option price is to changes

        Delta - How much option price changes when stock price changes $1
        Gamma - How much Delta itself changes when stock price changes $1
        Vega - How much option price changes when volatility price changes 1%
        """

        if option_type == 'call':
            delta_paths = np.where(self.ST > self.strike_price, 1, 0)

        else:
            delta_paths = np.where(self.ST < self.strike_price, -1, 0)
        
        delta = np.exp(-self.risk_free * self.T) * np.mean(delta_paths)
        
        eps = 0.01 * self.S0
        pricer_up = OptionPricing(self.S0 + eps, self.strike_price, self.risk_free, self.volatility, self.T)
        pricer_down = OptionPricing(self.S0 - eps, self.strike_price, self.risk_free, self.volatility, self.T)
        
        price_up, _ = pricer_up.monte_carlo_vectorized(50000, 252, option_type)
        price_down, _ = pricer_down.monte_carlo_vectorized(50000, 252, option_type)
        
        gamma = (price_up - 2 * mc_price + price_down) / (eps**2)
        
        eps_sigma = 0.01
        pricer_vega = OptionPricing(self.S0, self.strike_price, self.risk_free, self.volatility + eps_sigma, self.T)
        price_vega, _ = pricer_vega.monte_carlo_vectorized(50000, 252, option_type)
        
        vega = (price_vega - mc_price) / eps_sigma
        
        return {'delta': delta, 'gamma': gamma, 'vega': vega}
    
    def convergence_analysis(self, max_simulations=100000, step=5000):
        """
        Tests how many simulations we need for accurate results.

        More simulations = more accurate, but also take into account that its slower.
        This will help find the spot in between speed and percision
        """
        simulations = range(step, max_simulations + step, step)
        mc_prices = []
        bs_price = self.black_scholes_price('call')
        
        print(f"Black-Scholes Price: {bs_price:.4f}")
        print("\nConvergence Analysis:")
        print("Simulations | MC Price | Error (%)")
        print("-" * 35)
        
        for n in simulations:
            price, _ = self.monte_carlo_vectorized(n, 252, 'call')
            mc_prices.append(price)
            error_pct = 100 * abs(price - bs_price) / bs_price
            print(f"{n:11,} | {price:8.4f} | {error_pct:7.3f}%")
            
        return simulations, mc_prices, bs_price


def plot_convergence(simulations, mc_prices, bs_price):
    """
    Visualize how Monte Carlo accuracy improves with more simulations 
    """
    plt.figure(figsize=(10, 6))
    plt.plot(simulations, mc_prices, 'b-', linewidth=2, label='Monte Carlo')
    plt.axhline(y=bs_price, color='red', linestyle='--', linewidth=2, label='Black-Scholes')
    plt.fill_between(simulations, bs_price * 0.99, bs_price * 1.01, alpha=0.2, color='gray', label='±1% Band')
    
    plt.xlabel('Number of Simulations', fontsize=12)
    plt.ylabel('Option Price', fontsize=12)
    plt.title('Monte Carlo Convergence Analysis', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('convergence_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_volatility_surface():
    """
    Creates a 3D surface plot showing how option prices change with strike price and volatility.
    """

    volatilities = np.linspace(0.1, 0.5, 20)
    strikes = np.linspace(80, 120, 20)
    prices = np.zeros((len(volatilities), len(strikes)))
    
    for i, volatility in enumerate(volatilities):
        for j, strike_price in enumerate(strikes):
            pricer = OptionPricing(S0=100, strike_price=strike_price, risk_free=0.05, volatility=volatility, T=1.0)
            price, _ = pricer.monte_carlo_vectorized(50000, 252, 'call')
            prices[i, j] = price
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    X, Y = np.meshgrid(strikes, volatilities)
    
    surf = ax.plot_surface(X, Y, prices, cmap='viridis', alpha=0.8)
    
    ax.set_xlabel('Strike Price (strike_price)', fontsize=11, labelpad=10)
    ax.set_ylabel('Volatility (σ)', fontsize=11, labelpad=10)
    ax.set_zlabel('Option Price', fontsize=11, labelpad=10)
    ax.set_title('3D Volatility Surface: Call Option Price\nas function of Strike and Volatility', fontsize=14, fontweight='bold', pad=20)
    
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, label='Price')
    
    plt.tight_layout()
    plt.savefig('volatility_surface_3d.png', dpi=150, bbox_inches='tight')
    plt.show()

def performance_comparison():
    """
    Compares performance: Vectorized vs Loop implementation
    """
    pricer = OptionPricing()

    def loop_monte_carlo(n = 10000):
        import random
        import math

        payoffs = []
        for _ in range(n):
            random_shocks = random.gauss(0, 1)
            exponent = (pricer.risk_free - 0.5 * pricer.volatility**2) * pricer.T 
            exponent += pricer.volatility * math.sqrt(pricer.T) * random_shocks
            ST = pricer.S0 * math.exp(exponent)
            payoff = max(ST - pricer.strike_price, 0)
            payoffs.append(payoff)
        avg = sum(payoffs) / len(payoffs)
        return math.exp(-pricer.risk_free * pricer.T) * avg
    
    print("\n" + "="*60)
    print("FAIR PERFORMANCE COMPARISON")
    print("10,000 simulations each")
    print("="*60)

    start_time = time.time()
    price_loop = loop_monte_carlo()
    loop_time = time.time() - start_time
    
    start_time = time.time()
    price_vec, _ = pricer.monte_carlo_vectorized(100000, 1, 'call')
    vec_time = time.time() - start_time
    
    speedup = loop_time / vec_time
    
    print(f"\nPython Loop:   {loop_time:.3f}s  Price: ${price_loop:.4f}")
    print(f"Vectorized:    {vec_time:.3f}s  Price: ${price_vec:.4f}")
    print(f"\nVectorized is {speedup:.1f}X faster")
    print(f"Vectorized is {(speedup-1)*100:.0f}% faster")
    print("="*60)

def main():
    """
    Shows all features
    """
    print("="*60)
    print("Practice Options Pricing Simulator")
    print("Features: Vectorization, Greeks, 3D Visualization")
    print("="*60)
    
    pricer = OptionPricing(S0=100, strike_price=100, risk_free=0.05, volatility=0.2, T=1.0)
    
    print("\n1. PRICING COMPARISON")
    bs_price = pricer.black_scholes_price('call')
    print(f"Black-Scholes Call Price: {bs_price:.4f}")
    
    mc_price, _ = pricer.monte_carlo_vectorized(100000, 252, 'call')
    print(f"Monte Carlo Call Price:   {mc_price:.4f}")
    print(f"Difference: {abs(mc_price - bs_price):.4f} ({100*abs(mc_price-bs_price)/bs_price:.2f}%)")
    
    print("\n2. OPTION GREEKS")
    greeks = pricer.calculate_greeks(mc_price, 'call')
    for greek, value in greeks.items():
        print(f"{greek.capitalize()}: {value:.4f}")
    
    performance_comparison()
    
    print("\n3. CONVERGENCE ANALYSIS")
    simulations, mc_prices, bs_price = pricer.convergence_analysis(50000, 5000)
    
    print("\n4. GENERATING VISUALIZATIONS...")
    plot_convergence(simulations, mc_prices, bs_price)
    plot_volatility_surface()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("Check saved plots: 'convergence_analysis.png' and 'volatility_surface_3d.png'")
    print("="*60)

if __name__ == "__main__":
    main()