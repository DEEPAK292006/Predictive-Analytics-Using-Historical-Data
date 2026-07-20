import os
import numpy as np
import pandas as pd

def generate_historical_data(start_date='2023-01-01', end_date='2025-12-31', output_path='data/historical_sales.csv'):
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create date range
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n_days = len(dates)
    
    # 1. Base demand
    base = 150.0
    
    # 2. Linear upward trend
    # Sales increase by about 50 units per year
    trend = (np.arange(n_days) / 365.0) * 50.0
    
    # 3. Weekly Seasonality (Day of week effect)
    # 0 = Monday, ..., 6 = Sunday
    # Friday, Saturday, Sunday have higher demand
    weekly_factors = {
        0: -15.0, # Mon
        1: -10.0, # Tue
        2: -5.0,  # Wed
        3: 0.0,   # Thu
        4: 25.0,  # Fri
        5: 45.0,  # Sat
        6: 30.0   # Sun
    }
    weekly_seasonality = np.array([weekly_factors[d.dayofweek] for d in dates])
    
    # 4. Annual Seasonality (yearly cycle)
    # Peak in December (holidays) and a smaller peak in July (summer)
    day_of_year = np.array([d.dayofyear for d in dates])
    annual_seasonality = (
        25.0 * np.sin(2 * np.pi * day_of_year / 365.0) +  # General annual wave
        40.0 * np.exp(-((day_of_year - 350) / 15.0) ** 2) + # Christmas/December peak
        20.0 * np.exp(-((day_of_year - 190) / 10.0) ** 2)   # July mid-summer peak
    )
    
    # 5. Promotional Events (Sudden spikes)
    # Randomly select 2% of the days as promo days
    np.random.seed(42)  # Set seed for reproducibility
    promo_days = np.random.random(n_days) < 0.02
    promo_effect = promo_days * np.random.uniform(60.0, 120.0, size=n_days)
    
    # 6. Random Noise (supply/demand fluctuations)
    noise = np.random.normal(0, 12.0, size=n_days)
    
    # Combined Sales
    sales = base + trend + weekly_seasonality + annual_seasonality + promo_effect + noise
    
    # Ensure sales are never below 0
    sales = np.clip(sales, a_min=0, a_max=None)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates.strftime('%Y-%m-%d'),
        'Sales': np.round(sales, 2),
        'Base': np.round(base, 2),
        'Trend': np.round(trend, 2),
        'Weekly': np.round(weekly_seasonality, 2),
        'Annual': np.round(annual_seasonality, 2),
        'Promo': np.round(promo_effect, 2),
        'Noise': np.round(noise, 2)
    })
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully generated and saved to: {output_path}")
    print(f"Total records: {len(df)}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print("\nSummary Statistics of Sales:")
    print(df['Sales'].describe())

if __name__ == "__main__":
    generate_historical_data()
