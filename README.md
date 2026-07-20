# Predictive Analytics Using Historical Data

An interactive web-based dashboard and Python data science pipeline to model, evaluate, and forecast future sales trends using historical store data.

## Project Structure

*   **`index.html`**: The main user interface for the interactive web dashboard.
*   **`styles.css`**: Sleek custom styles implementing a glassmorphism dark-mode theme.
*   **`app.js`**: Core frontend application script containing client-side forecasting models (Linear Regression, Polynomial Regression, Simple Moving Average, and Holt-Winters Triple Exponential Smoothing) written from scratch.
*   **`src/generate_data.py`**: A Python data-generator simulating daily sales with growth trends, weekly seasonality, annual cycles, and random noise.
*   **`src/forecast.py`**: A data analysis script illustrating time series feature engineering (lags, rolling averages) and model training using Python's `scikit-learn` library.
*   **`requirements.txt`**: List of required Python packages.
*   **`data/`**: Output directory for generated CSV data, JSON metrics, and forecast plots.

---

## Getting Started

### 1. Run the Python Pipeline

First, install the required packages:
```bash
pip install -r requirements.txt
```

Generate the historical dataset:
```bash
python src/generate_data.py
```

Run the forecasting models and generate metrics/visualizations:
```bash
python src/forecast.py
```
This will save model comparison results to `data/model_comparison.json` and a forecast chart to `data/forecast_results.png`.

### 2. Launch the Web Dashboard

Open `index.html` in your web browser, or serve it locally from the project root using a web server:
```bash
python -m http.server 8000
```
Then navigate to `http://localhost:8000` to interact with:
*   **Dynamic Data Controls**: Adjust Trend, Noise, Seasonality parameters, and click "Regenerate Dataset" to see how parameters alter data shapes.
*   **Model Config Sliders**: Select different models (Linear/Polynomial regression, SMA, Holt-Winters) and slide parameters (degree, smoothing alpha/beta/gamma, forecast horizon, split ratio) to see live re-evaluations of accuracy metrics ($R^2$, MAE, RMSE).
*   **Academy Guides**: Explore the mathematical equations and concepts behind modern time-series forecasting.
