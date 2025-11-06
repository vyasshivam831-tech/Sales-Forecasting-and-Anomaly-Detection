# Sales Forecasting & Anomaly Detection

This project provides a comprehensive solution for sales data analysis, anomaly detection, and forecasting. It includes both a Python script for data processing and analysis, as well as an interactive Streamlit web application for visualization and exploration.

## Features

- **Data Loading and Preprocessing**: Load sales data from CSV, parse dates, set datetime index, and fill missing values.
- **Exploratory Data Analysis**: Visualize time series, rolling statistics, and decompose into trend, seasonality, and residuals.
- **Anomaly Detection**: Identify sales values that exceed a specified threshold from the rolling mean.
- **Forecasting**: Build and evaluate models to predict future sales.
  - Simple Moving Average model
  - Linear Regression model with lag features
- **Interactive Dashboard**: Explore data, detect anomalies, and generate forecasts through a user-friendly web interface.

## Project Structure

- `sales_data.csv`: Sample sales data with date and sales columns.
- `sales_forecasting.py`: Main Python script for data analysis and modeling.
- `app.py`: Streamlit web application for interactive analysis.
- `requirements.txt`: List of required Python packages.
- `README.md`: Project documentation.

## Setup Instructions

1. **Clone or download the repository**

2. **Install the required packages**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the main script for analysis**

   ```bash
   python sales_forecasting.py
   ```

4. **Launch the interactive dashboard**

   ```bash
   streamlit run app.py
   ```

## Usage

### Command Line Analysis

Running the `sales_forecasting.py` script will:

- Load and preprocess the sales data
- Perform exploratory data analysis and save plots
- Detect and report anomalies
- Build and evaluate forecasting models
- Generate a forecast for the next 90 days

### Interactive Dashboard

The Streamlit dashboard provides several pages:

- **Data Overview**: View and explore the sales data
- **Exploratory Analysis**: Analyze trends, seasonality, and patterns
- **Anomaly Detection**: Identify unusual sales patterns with adjustable parameters
- **Forecasting**: Predict future sales with customizable settings
- **About**: Information about the application

## Data Format

The expected format for the sales data CSV file is:

```
date,sales
2021-01-01,1200
2021-01-02,1300
...
```

Where:
- `date`: Date in YYYY-MM-DD format
- `sales`: Numeric sales value

## Models

### Moving Average

A simple model that uses the average of past observations to predict future values. It's effective for stable data with minimal trend or seasonality.

### Linear Regression with Lag Features

A more complex model that uses previous sales values (lags) as features to predict future sales. This model can capture patterns and relationships in the data.

## Customization

You can customize various parameters in the application:

- Rolling window size for statistics
- Threshold for anomaly detection
- Test set size for model evaluation
- Forecast horizon for future predictions

## Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- statsmodels
- scikit-learn
- streamlit

## License

This project is open-source and available for use and modification.