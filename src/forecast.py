import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_and_preprocess(filepath='data/historical_sales.csv'):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Run generate_data.py first.")
    
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    return df

def engineer_features(df):
    """
    Engineer lag, rolling, and calendar features for time series forecasting.
    """
    df_feat = df.copy()
    
    # 1. Calendar features
    df_feat['DayOfWeek'] = df_feat['Date'].dt.dayofweek
    df_feat['Month'] = df_feat['Date'].dt.month
    df_feat['DayOfYear'] = df_feat['Date'].dt.dayofyear
    df_feat['IsWeekend'] = df_feat['DayOfWeek'].isin([5, 6]).astype(int)
    
    # 2. Lag features (previous sales values)
    df_feat['Lag_1'] = df_feat['Sales'].shift(1)
    df_feat['Lag_2'] = df_feat['Sales'].shift(2)
    df_feat['Lag_7'] = df_feat['Sales'].shift(7) # Weekly lag
    
    # 3. Rolling window features
    df_feat['Rolling_Mean_7'] = df_feat['Sales'].shift(1).rolling(window=7).mean()
    df_feat['Rolling_Std_7'] = df_feat['Sales'].shift(1).rolling(window=7).std()
    
    # Drop rows with NaN values resulting from shift/rolling operations
    df_feat = df_feat.dropna().reset_index(drop=True)
    return df_feat

def train_and_evaluate(df_feat):
    # Features (X) and target (y)
    feature_cols = [
        'DayOfWeek', 'Month', 'DayOfYear', 'IsWeekend', 
        'Lag_1', 'Lag_2', 'Lag_7', 'Rolling_Mean_7', 'Rolling_Std_7'
    ]
    X = df_feat[feature_cols]
    y = df_feat['Sales']
    
    # Time-series chronological split (e.g., 80% train, 20% test)
    split_idx = int(len(df_feat) * 0.8)
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dates_test = df_feat['Date'].iloc[split_idx:]
    
    # Models to compare
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Polynomial Regression (Deg 2)': make_pipeline(PolynomialFeatures(degree=2), Ridge(alpha=1.0))
    }
    
    results = {}
    predictions = {'Date': dates_test.dt.strftime('%Y-%m-%d').tolist(), 'Actual': y_test.tolist()}
    
    print("\n--- Model Training & Evaluation (Test Set) ---")
    for name, model in models.items():
        # Fit
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        predictions[name] = y_pred.tolist()
        
        # Calculate Metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'MAE': round(float(mae), 4),
            'RMSE': round(float(rmse), 4),
            'R2': round(float(r2), 4)
        }
        
        print(f"\nModel: {name}")
        print(f"  Mean Absolute Error (MAE): {mae:.2f}")
        print(f"  Root Mean Squared Error (RMSE): {rmse:.2f}")
        print(f"  R-Squared (R²): {r2:.4f}")
        
    return results, predictions, models, feature_cols, split_idx

def recursive_forecast(df_raw, trained_model, feature_cols, forecast_days=30):
    """
    Perform a multi-step future forecast recursively because future lags are unknown.
    """
    # Start with the last known data point
    last_idx = len(df_raw) - 1
    last_date = pd.to_datetime(df_raw.iloc[last_idx]['Date'])
    
    # Create copy of dataset to append predictions to
    forecast_df = df_raw.copy()
    forecast_df['Date'] = pd.to_datetime(forecast_df['Date'])
    
    print(f"\nGenerating {forecast_days}-day future forecast recursively...")
    
    for i in range(1, forecast_days + 1):
        future_date = last_date + pd.Timedelta(days=i)
        
        # Determine features for future date
        day_of_week = future_date.dayofweek
        month = future_date.month
        day_of_year = future_date.dayofyear
        is_weekend = int(day_of_week in [5, 6])
        
        # Lags are retrieved from the end of the current forecast_df
        lag_1 = forecast_df.iloc[-1]['Sales']
        lag_2 = forecast_df.iloc[-2]['Sales']
        lag_7 = forecast_df.iloc[-7]['Sales']
        
        # Rolling stats computed on last 7 days
        rolling_mean = forecast_df.iloc[-7:]['Sales'].mean()
        rolling_std = forecast_df.iloc[-7:]['Sales'].std()
        
        # Construct feature vector
        feat_dict = {
            'DayOfWeek': day_of_week,
            'Month': month,
            'DayOfYear': day_of_year,
            'IsWeekend': is_weekend,
            'Lag_1': lag_1,
            'Lag_2': lag_2,
            'Lag_7': lag_7,
            'Rolling_Mean_7': rolling_mean,
            'Rolling_Std_7': rolling_std
        }
        
        # Create DataFrame row
        X_future = pd.DataFrame([feat_dict])[feature_cols]
        
        # Predict
        sales_pred = max(0.0, float(trained_model.predict(X_future)[0]))
        
        # Append to forecast_df
        new_row = {
            'Date': future_date,
            'Sales': round(sales_pred, 2),
            'Base': 0.0,
            'Trend': 0.0,
            'Weekly': 0.0,
            'Annual': 0.0,
            'Promo': 0.0,
            'Noise': 0.0
        }
        forecast_df = pd.concat([forecast_df, pd.DataFrame([new_row])], ignore_index=True)
        
    return forecast_df.tail(forecast_days)

def save_and_plot(df_feat, predictions, future_forecast, results):
    # Set plotting style
    plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=False)
    
    # Plot 1: Test predictions comparison
    pred_df = pd.DataFrame(predictions)
    pred_df['Date'] = pd.to_datetime(pred_df['Date'])
    
    ax1.plot(pred_df['Date'], pred_df['Actual'], label='Actual Sales', color='#2b2b2b', alpha=0.6, linewidth=1.5)
    ax1.plot(pred_df['Date'], pred_df['Linear Regression'], label='Linear Regression Forecast', color='#3b82f6', linestyle='--')
    ax1.plot(pred_df['Date'], pred_df['Polynomial Regression (Deg 2)'], label='Polynomial Forecast', color='#ec4899')
    
    ax1.set_title('Model Forecast vs Actual (Test Set)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Sales Volume')
    ax1.legend()
    
    # Plot 2: Future Forecast
    historical_tail = df_feat.tail(60)
    
    ax2.plot(historical_tail['Date'], historical_tail['Sales'], label='Historical Sales', color='#1f2937')
    ax2.plot(future_forecast['Date'], future_forecast['Sales'], label='30-Day Future Forecast (Ridge)', color='#10b981', linewidth=2.5, marker='o', markersize=4)
    
    ax2.set_title('30-Day Out-of-Sample Sales Forecast', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Sales Volume')
    ax2.legend()
    
    plt.tight_layout()
    os.makedirs('data', exist_ok=True)
    plt.savefig('data/forecast_results.png', dpi=150)
    print("\nForecast visualization saved to: data/forecast_results.png")
    
    # Save metrics JSON
    with open('data/model_comparison.json', 'w') as f:
        json.dump(results, f, indent=4)
    print("Model comparison metrics saved to: data/model_comparison.json")

def main():
    # 1. Load Data
    df = load_and_preprocess()
    
    # 2. Feature Engineering
    df_feat = engineer_features(df)
    
    # 3. Train & Evaluate
    results, predictions, models, feature_cols, split_idx = train_and_evaluate(df_feat)
    
    # 4. Perform future recursive forecast with the Ridge Regression model
    ridge_model = models['Ridge Regression']
    future_forecast = recursive_forecast(df, ridge_model, feature_cols, forecast_days=30)
    
    # Print future predictions
    print("\nFuture Forecast Sample:")
    print(future_forecast[['Date', 'Sales']].head(5))
    
    # 5. Plot and save outputs
    save_and_plot(df_feat, predictions, future_forecast, results)

if __name__ == "__main__":
    main()
