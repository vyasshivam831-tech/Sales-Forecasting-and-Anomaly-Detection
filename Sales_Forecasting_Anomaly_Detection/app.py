# Sales Forecasting & Anomaly Detection - Interactive Dashboard
# This script creates a Streamlit web application for interactive analysis

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from datetime import datetime, timedelta
import os
import sys

# Import functions from the main script
from sales_forecasting import (
    load_data, perform_eda, detect_anomalies, split_data, 
    create_lag_features, build_moving_average_model, 
    build_linear_regression_model, evaluate_models, forecast_future_sales
)

# Set page configuration
st.set_page_config(page_title="Sales Forecasting & Anomaly Detection", layout="wide")

# Add custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #0D47A1;
    }
    .info-text {
        font-size: 1rem;
    }
    .highlight {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<p class="main-header">Sales Forecasting & Anomaly Detection</p>', unsafe_allow_html=True)

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a page:", 
    ["Data Overview", "Exploratory Analysis", "Anomaly Detection", "Forecasting", "About"]
)

# Load data
@st.cache_data
def get_data():
    try:
        file_path = 'sales_data.csv'
        return load_data(file_path)
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Get the data
df = get_data()

# Data Overview page
if page == "Data Overview":
    st.markdown('<p class="sub-header">Data Overview</p>', unsafe_allow_html=True)
    
    # Display basic information
    st.markdown('<p class="info-text">Basic information about the sales data:</p>', unsafe_allow_html=True)
    
    # Display the data
    st.subheader("Sales Data")
    st.dataframe(df.reset_index().head(100))
    
    # Display statistics
    st.subheader("Summary Statistics")
    st.dataframe(df.describe())
    
    # Display a simple time series plot
    st.subheader("Sales Time Series")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df['sales'])
    ax.set_title('Sales Over Time')
    ax.set_ylabel('Sales')
    ax.grid(True)
    st.pyplot(fig)
    
    # Display monthly and yearly aggregations
    st.subheader("Monthly and Yearly Trends")
    
    col1, col2 = st.columns(2)
    
    # Monthly aggregation
    monthly_sales = df.resample('M').mean()
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(monthly_sales.index, monthly_sales['sales'])
    ax1.set_title('Monthly Average Sales')
    ax1.set_ylabel('Sales')
    ax1.grid(True)
    col1.pyplot(fig1)
    
    # Yearly aggregation
    yearly_sales = df.resample('Y').mean()
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.plot(yearly_sales.index, yearly_sales['sales'])
    ax2.set_title('Yearly Average Sales')
    ax2.set_ylabel('Sales')
    ax2.grid(True)
    col2.pyplot(fig2)

# Exploratory Analysis page
elif page == "Exploratory Analysis":
    st.markdown('<p class="sub-header">Exploratory Data Analysis</p>', unsafe_allow_html=True)
    
    # Perform EDA
    with st.spinner("Performing exploratory data analysis..."):
        rolling_mean, rolling_std, decomposition = perform_eda(df)
    
    # Display rolling statistics
    st.subheader("Rolling Statistics")
    window_size = st.slider("Select rolling window size (days):", 7, 90, 30)
    
    rolling_mean_custom = df['sales'].rolling(window=window_size).mean()
    rolling_std_custom = df['sales'].rolling(window=window_size).std()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df['sales'], color='blue', alpha=0.5, label='Sales')
    ax.plot(df.index, rolling_mean_custom, color='red', label=f'{window_size}-day Rolling Mean')
    ax.plot(df.index, rolling_mean_custom + 2*rolling_std_custom, color='green', linestyle='--', label='Upper Bound (2σ)')
    ax.plot(df.index, rolling_mean_custom - 2*rolling_std_custom, color='green', linestyle='--', label='Lower Bound (2σ)')
    ax.set_title(f'Sales with {window_size}-day Rolling Mean and Standard Deviation')
    ax.set_ylabel('Sales')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    
    # Display decomposition
    st.subheader("Time Series Decomposition")
    decomp_period = st.slider("Select decomposition period (days):", 7, 365, 365)
    
    with st.spinner("Decomposing time series..."):
        decomposition_custom = seasonal_decompose(df['sales'], model='additive', period=decomp_period)
    
    # Plot trend
    st.write("Trend Component")
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(decomposition_custom.trend)
    ax1.set_title('Trend')
    ax1.grid(True)
    st.pyplot(fig1)
    
    # Plot seasonality
    st.write("Seasonal Component")
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.plot(decomposition_custom.seasonal)
    ax2.set_title('Seasonality')
    ax2.grid(True)
    st.pyplot(fig2)
    
    # Plot residuals
    st.write("Residual Component")
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    ax3.plot(decomposition_custom.resid)
    ax3.set_title('Residuals')
    ax3.grid(True)
    st.pyplot(fig3)

# Anomaly Detection page
elif page == "Anomaly Detection":
    st.markdown('<p class="sub-header">Anomaly Detection</p>', unsafe_allow_html=True)
    
    # Parameters for anomaly detection
    st.sidebar.subheader("Anomaly Detection Parameters")
    window_size = st.sidebar.slider("Rolling window size (days):", 7, 90, 30)
    threshold = st.sidebar.slider("Threshold (standard deviations):", 1.0, 5.0, 3.0, 0.1)
    
    # Calculate rolling statistics
    rolling_mean = df['sales'].rolling(window=window_size).mean()
    rolling_std = df['sales'].rolling(window=window_size).std()
    
    # Detect anomalies
    with st.spinner("Detecting anomalies..."):
        anomalies = detect_anomalies(df, rolling_mean, rolling_std, threshold=threshold)
    
    # Display anomalies plot
    st.subheader("Detected Anomalies")
    
    # Calculate bounds
    upper_bound = rolling_mean + threshold * rolling_std
    lower_bound = rolling_mean - threshold * rolling_std
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df['sales'], color='blue', alpha=0.5, label='Sales')
    ax.plot(df.index, rolling_mean, color='red', label='Rolling Mean')
    ax.plot(df.index, upper_bound, color='green', linestyle='--', label=f'Upper Bound ({threshold}σ)')
    ax.plot(df.index, lower_bound, color='green', linestyle='--', label=f'Lower Bound ({threshold}σ)')
    ax.scatter(anomalies.index, anomalies['sales'], color='red', label='Anomalies', s=50)
    ax.set_title(f'Sales Anomalies (>{threshold} std from rolling mean)')
    ax.set_ylabel('Sales')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    
    # Display anomalies table
    st.subheader("Anomalies Table")
    if not anomalies.empty:
        st.write(f"Found {len(anomalies)} anomalies.")
        st.dataframe(anomalies.reset_index())
    else:
        st.write("No anomalies detected with the current parameters.")

# Forecasting page
elif page == "Forecasting":
    st.markdown('<p class="sub-header">Sales Forecasting</p>', unsafe_allow_html=True)
    
    # Parameters for forecasting
    st.sidebar.subheader("Forecasting Parameters")
    test_days = st.sidebar.slider("Test set size (days):", 30, 180, 90)
    forecast_days = st.sidebar.slider("Forecast horizon (days):", 30, 180, 90)
    
    # Split data
    train, test = split_data(df, test_days=test_days)
    
    # Create features
    train_features = create_lag_features(train)
    test_features = create_lag_features(test)
    
    # Build models
    with st.spinner("Building and training models..."):
        ma_predictions = build_moving_average_model(train)
        lr_model = build_linear_regression_model(train_features)
    
    # In the Forecasting page section
    # Define window_size if not already defined
    window_size = 30  # Default value for moving average window
    
    # Evaluate models
    with st.spinner('Evaluating models...'):
        evaluation = evaluate_models(train, test, test_features, ma_predictions, lr_model, window_size=window_size)
    
    # Display evaluation results
    st.subheader("Model Evaluation")
    
    col1, col2 = st.columns(2)
    
    # Moving Average results
    col1.markdown('<p class="highlight">Moving Average Model</p>', unsafe_allow_html=True)
    col1.write(f"MAE: {evaluation['Moving Average']['MAE']:.2f}")
    col1.write(f"RMSE: {evaluation['Moving Average']['RMSE']:.2f}")
    
    # Linear Regression results
    col2.markdown('<p class="highlight">Linear Regression Model</p>', unsafe_allow_html=True)
    col2.write(f"MAE: {evaluation['Linear Regression']['MAE']:.2f}")
    col2.write(f"RMSE: {evaluation['Linear Regression']['RMSE']:.2f}")
    
    # Display actual vs predicted plot
    # Display actual vs predicted plot
    st.subheader("Actual vs Predicted Sales")
    
    # Moving Average predictions for test set - improved implementation
    ma_test_pred = []
    historical_data = train['sales'].copy()
    
    for i in range(len(test_features)):
        current_date = test_features.index[i]
        # Add the actual sales value from the previous day
        if i > 0:
            historical_data = pd.concat([historical_data, pd.Series([test.loc[test_features.index[i-1], 'sales']], index=[test_features.index[i-1]])])
        # Calculate the moving average prediction
        ma_test_pred.append(historical_data.iloc[-window_size:].mean())
    
    # Linear Regression predictions for test set
    X_test = test_features.drop('sales', axis=1)
    lr_test_pred = lr_model.predict(X_test)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(test_features.index, test_features['sales'], color='blue', label='Actual Sales')
    ax.plot(test_features.index, ma_test_pred, color='red', linestyle='--', label='Moving Average Prediction')
    ax.plot(test_features.index, lr_test_pred, color='green', linestyle='--', label='Linear Regression Prediction')
    ax.set_title('Actual vs Predicted Sales')
    ax.set_ylabel('Sales')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    
    # Generate forecast
    st.subheader(f"Sales Forecast for Next {forecast_days} Days")
    
    with st.spinner("Generating forecast..."):
        forecast, lower_ci, upper_ci = forecast_future_sales(df, lr_model, forecast_days=forecast_days)
    
    # Display forecast plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index[-180:], df['sales'][-180:], color='blue', label='Historical Sales')
    ax.plot(forecast.index, forecast, color='red', label='Forecasted Sales')
    ax.fill_between(forecast.index, lower_ci, upper_ci, color='red', alpha=0.2, label='95% Confidence Interval')
    ax.set_title(f'Sales Forecast for Next {forecast_days} Days')
    ax.set_ylabel('Sales')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    
    # Display forecast summary
    st.subheader("Forecast Summary")
    st.write(f"Average forecasted sales: {forecast.mean():.2f}")
    st.write(f"Minimum forecasted sales: {forecast.min():.2f}")
    st.write(f"Maximum forecasted sales: {forecast.max():.2f}")
    
    # Display forecast data
    st.subheader("Forecast Data")
    forecast_df = pd.DataFrame({
        'Date': forecast.index,
        'Forecasted Sales': forecast.values,
        'Lower CI (95%)': lower_ci.values,
        'Upper CI (95%)': upper_ci.values
    })
    st.dataframe(forecast_df)

# About page
elif page == "About":
    st.markdown('<p class="sub-header">About This Application</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Sales Forecasting & Anomaly Detection
    
    This application provides tools for analyzing sales data, detecting anomalies, and forecasting future sales.
    
    #### Features:
    
    - **Data Overview**: View and explore the sales data.
    - **Exploratory Analysis**: Analyze trends, seasonality, and patterns in the data.
    - **Anomaly Detection**: Identify unusual sales patterns that deviate from the norm.
    - **Forecasting**: Predict future sales using different models.
    
    #### Models Used:
    
    - **Moving Average**: A simple model that uses the average of past observations.
    - **Linear Regression**: A more complex model that uses lag features to predict future values.
    
    #### How to Use:
    
    1. Navigate through the different pages using the sidebar.
    2. Adjust parameters as needed to customize the analysis.
    3. Explore the visualizations and results.
    
    #### Data:
    
    The application uses sales data from the `sales_data.csv` file, which contains daily sales records.
    
    #### Technologies Used:
    
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Statsmodels
    - Scikit-learn
    - Streamlit
    """)

# Run the app with: streamlit run app.py