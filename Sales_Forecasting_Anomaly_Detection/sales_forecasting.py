import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from datetime import datetime, timedelta
import sys  # Add this import

# Set style for plots
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 12

# Function to load and preprocess data
def load_data(file_path):
    try:
        # Load the CSV file
        df = pd.read_csv(file_path)
        
        # Check if required columns exist
        if 'date' not in df.columns or 'sales' not in df.columns:
            raise ValueError("CSV file must contain 'date' and 'sales' columns")
        
        # Convert date column to datetime and set as index
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        
        # Check for missing dates and fill if necessary
        date_range = pd.date_range(start=df.index.min(), end=df.index.max())
        df = df.reindex(date_range)
        
        # Fill missing values with linear interpolation
        df.interpolate(method='linear', inplace=True)
        
        return df
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        sys.exit(1)

# Function for exploratory data analysis
def perform_eda(df):
    # Create a figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(14, 18))
    
    # Plot 1: Time series of sales
    axes[0].plot(df.index, df['sales'], color='blue')
    axes[0].set_title('Sales Time Series')
    axes[0].set_ylabel('Sales')
    axes[0].grid(True)
    
    # Plot 2: Rolling statistics
    window_size = 30  # 30-day window
    rolling_mean = df['sales'].rolling(window=window_size).mean()
    rolling_std = df['sales'].rolling(window=window_size).std()
    
    axes[1].plot(df.index, df['sales'], color='blue', alpha=0.5, label='Sales')
    axes[1].plot(df.index, rolling_mean, color='red', label=f'{window_size}-day Rolling Mean')
    axes[1].plot(df.index, rolling_mean + 2*rolling_std, color='green', linestyle='--', label='Upper Bound (2σ)')
    axes[1].plot(df.index, rolling_mean - 2*rolling_std, color='green', linestyle='--', label='Lower Bound (2σ)')
    axes[1].set_title(f'Sales with {window_size}-day Rolling Mean and Standard Deviation')
    axes[1].set_ylabel('Sales')
    axes[1].legend()
    axes[1].grid(True)
    
    # Plot 3: Decomposition
    decomposition = seasonal_decompose(df['sales'], model='additive', period=365)
    
    decomposition.trend.plot(ax=axes[2], color='blue', label='Trend')
    decomposition.seasonal.plot(ax=axes[2], color='green', label='Seasonality')
    decomposition.resid.plot(ax=axes[2], color='red', label='Residuals')
    axes[2].set_title('Time Series Decomposition')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig('eda_plots.png')
    plt.close()
    
    return rolling_mean, rolling_std, decomposition

# Function to detect anomalies
def detect_anomalies(df, rolling_mean, rolling_std, threshold=3):
    # Calculate upper and lower bounds
    upper_bound = rolling_mean + threshold * rolling_std
    lower_bound = rolling_mean - threshold * rolling_std
    
    # Identify anomalies
    anomalies = df[(df['sales'] > upper_bound) | (df['sales'] < lower_bound)].copy()
    
    # Plot the anomalies
    plt.figure(figsize=(14, 8))
    plt.plot(df.index, df['sales'], color='blue', alpha=0.5, label='Sales')
    plt.plot(df.index, rolling_mean, color='red', label='Rolling Mean')
    plt.plot(df.index, upper_bound, color='green', linestyle='--', label=f'Upper Bound ({threshold}σ)')
    plt.plot(df.index, lower_bound, color='green', linestyle='--', label=f'Lower Bound ({threshold}σ)')
    plt.scatter(anomalies.index, anomalies['sales'], color='red', label='Anomalies', s=50)
    plt.title(f'Sales Anomalies (>{threshold} std from rolling mean)')
    plt.ylabel('Sales')
    plt.legend()
    plt.grid(True)
    plt.savefig('anomalies_plot.png')
    plt.close()
    
    return anomalies

# Function to split data into train and test sets
def split_data(df, test_days=90):
    # Split the data
    train = df.iloc[:-test_days]
    test = df.iloc[-test_days:]
    
    return train, test

# Function to create lag features
def create_lag_features(df, lag_days=[1, 7, 14, 30, 90]):
    # Create a copy of the dataframe
    df_features = df.copy()
    
    # Add lag features
    for lag in lag_days:
        df_features[f'lag_{lag}'] = df['sales'].shift(lag)
    
    # Fill NaN values with the mean of the column instead of dropping rows
    for col in df_features.columns:
        if df_features[col].isna().any():
            df_features[col].fillna(df_features[col].mean(), inplace=True)
    
    return df_features

# Function to build and train a simple moving average model
def build_moving_average_model(train, window_size=30):
    # Calculate the moving average
    ma_predictions = train['sales'].rolling(window=window_size).mean()
    
    return ma_predictions

# Function to build and train a linear regression model with lag features
def build_linear_regression_model(train_features):
    # Prepare the data
    X = train_features.drop('sales', axis=1)
    y = train_features['sales']
    
    # Create and train the model
    model = LinearRegression()
    model.fit(X, y)
    
    return model

# Function to evaluate models
def evaluate_models(train, test, test_features, ma_predictions, lr_model, window_size=30):
    # Moving Average predictions for test set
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
    
    # Calculate metrics
    ma_mae = mean_absolute_error(test_features['sales'], ma_test_pred)
    ma_rmse = np.sqrt(mean_squared_error(test_features['sales'], ma_test_pred))
    
    lr_mae = mean_absolute_error(test_features['sales'], lr_test_pred)
    lr_rmse = np.sqrt(mean_squared_error(test_features['sales'], lr_test_pred))
    
    # Plot actual vs predicted
    plt.figure(figsize=(14, 8))
    plt.plot(test_features.index, test_features['sales'], color='blue', label='Actual Sales')
    plt.plot(test_features.index, ma_test_pred, color='red', linestyle='--', label='Moving Average Prediction')
    plt.plot(test_features.index, lr_test_pred, color='green', linestyle='--', label='Linear Regression Prediction')
    plt.title('Actual vs Predicted Sales')
    plt.ylabel('Sales')
    plt.legend()
    plt.grid(True)
    plt.savefig('model_evaluation.png')
    plt.close()
    
    return {
        'Moving Average': {'MAE': ma_mae, 'RMSE': ma_rmse},
        'Linear Regression': {'MAE': lr_mae, 'RMSE': lr_rmse}
    }

# Function to forecast future sales
def forecast_future_sales(df, lr_model, forecast_days=90):
    # Create a dataframe for future dates
    last_date = df.index.max()
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_days)
    future_df = pd.DataFrame(index=future_dates, columns=['sales'])
    
    # Combine historical and future dataframes
    combined_df = pd.concat([df, future_df])
    
    # Create lag features for the combined dataframe
    lag_days = [1, 7, 14, 30, 90]
    for lag in lag_days:
        combined_df[f'lag_{lag}'] = combined_df['sales'].shift(lag)
    
    # Forecast one day at a time
    for i in range(len(df), len(combined_df)):
        # Get the features for the current day
        X = combined_df.iloc[i:i+1, 1:].values  # Skip the 'sales' column
        
        # Make a prediction
        prediction = lr_model.predict(X)[0]
        
        # Update the sales value
        combined_df.iloc[i, 0] = prediction
    
    # Extract the forecast
    forecast = combined_df.iloc[-forecast_days:]['sales']
    
    # Calculate confidence intervals (simple approach)
    std_dev = df['sales'].std()
    lower_ci = forecast - 1.96 * std_dev
    upper_ci = forecast + 1.96 * std_dev
    
    # Plot the forecast
    plt.figure(figsize=(14, 8))
    plt.plot(df.index, df['sales'], color='blue', label='Historical Sales')
    plt.plot(forecast.index, forecast, color='red', label='Forecasted Sales')
    plt.fill_between(forecast.index, lower_ci, upper_ci, color='red', alpha=0.2, label='95% Confidence Interval')
    plt.title('Sales Forecast for Next 90 Days')
    plt.ylabel('Sales')
    plt.legend()
    plt.grid(True)
    plt.savefig('sales_forecast.png')
    plt.close()
    
    return forecast, lower_ci, upper_ci

# Main function
def main():
    # Load and preprocess data
    file_path = 'sales_data.csv'
    df = load_data(file_path)
    print("Data loaded and preprocessed successfully.")
    
    # Perform exploratory data analysis
    print("Performing exploratory data analysis...")
    rolling_mean, rolling_std, decomposition = perform_eda(df)
    print("EDA completed and plots saved.")
    
    # Detect anomalies
    print("Detecting anomalies...")
    anomalies = detect_anomalies(df, rolling_mean, rolling_std, threshold=3)
    print(f"Found {len(anomalies)} anomalies.")
    
    # Print anomalies table
    if not anomalies.empty:
        print("\nAnomalies detected:")
        print("====================")
        for date, row in anomalies.iterrows():
            print(f"Date: {date.strftime('%Y-%m-%d')}, Sales: {row['sales']:.2f}")
    
    # Split data into train and test sets
    train, test = split_data(df, test_days=90)
    print(f"\nData split into training set ({len(train)} days) and test set ({len(test)} days).")
    
    # Create lag features
    train_features = create_lag_features(train)
    test_features = create_lag_features(test)
    print("Lag features created.")
    
    # Build models
    print("\nBuilding models...")
    ma_predictions = build_moving_average_model(train)
    lr_model = build_linear_regression_model(train_features)
    print("Models built successfully.")
    
    # Evaluate models
    print("\nEvaluating models...")
    evaluation = evaluate_models(train, test, test_features, ma_predictions, lr_model)
    print("Model evaluation:")
    print("=================")
    for model_name, metrics in evaluation.items():
        print(f"{model_name}:")
        print(f"  MAE: {metrics['MAE']:.2f}")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
    
    # Forecast future sales
    print("\nForecasting future sales...")
    forecast, lower_ci, upper_ci = forecast_future_sales(df, lr_model)
    print("Forecast completed and plot saved.")
    
    # Print forecast summary
    print("\nForecast summary:")
    print("=================")
    print(f"Average forecasted sales: {forecast.mean():.2f}")
    print(f"Minimum forecasted sales: {forecast.min():.2f}")
    print(f"Maximum forecasted sales: {forecast.max():.2f}")
    
    return df, anomalies, forecast

# Run the main function if the script is executed directly
if __name__ == "__main__":
    main()