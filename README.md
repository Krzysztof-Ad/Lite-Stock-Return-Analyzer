# Lite Stock Return Analyzer

This project is a lightweight stock return forecasting tool that uses machine learning to predict the 5-day return of a stock, using SPY (S&P 500 ETF) as the default ticker. It fetches data, engineers features, trains multiple regression models, and provides an analysis of their performance.

## Table of Contents
- [Project Overview](#project-overview)
- [Installation](#installation)
- [Usage](#usage)
- [File Descriptions](#file-descriptions)
  - [data.py](#datapy)
  - [model.py](#modelpy)
  - [analysis.py](#analysispy)
  - [prediction.py](#predictionpy)
- [Workflow](#workflow)

## Project Overview

The primary goal of this project is to build and evaluate machine learning models for predicting stock returns. The project is divided into four main components:
1.  **Data Collection**: Fetches historical stock data and preprocesses it.
2.  **Model Training**: Trains and evaluates OLS, Huber, and SVR regression models.
3.  **Performance Analysis**: Analyzes the models' predictions and their robustness to outliers.
4.  **Prediction**: Uses the best-trained model to make a 5-day return prediction.

## Installation

To run this project, you need to have Python and `pip` installed. Follow these steps to set up the environment:

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install the required packages:**
    The dependencies are listed in the `requirements.txt` file. You can install them using pip:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

The project is designed to be run sequentially. Follow these steps to run the entire pipeline:

1.  **Collect Data**:
    Run `data.py` to fetch historical data for SPY, calculate features and the target variable, and save the dataset as `data.npz`.
    ```bash
    python data.py
    ```

2.  **Train Models**:
    Run `model.py` to load the data, train the OLS, Huber, and SVR models, and save the best model (`svr_model.pkl`) and the test results (`model_results.npz`).
    ```bash
    python model.py
    ```

3.  **Analyze Results**:
    Run `analysis.py` to generate plots and a robustness analysis of the trained models.
    ```bash
    python analysis.py
    ```

4.  **Make a Prediction**:
    Run `prediction.py` to get a 5-day return forecast for the most recent market day.
    ```bash
    python prediction.py
    ```

## File Descriptions

This section provides a detailed description of each Python script and its functions.

### `data.py`

This script is responsible for fetching, preparing, and saving the dataset.

-   **`fetch_and_prepare_data(ticker="SPY", start_date="2017-01-01")`**: Fetches historical stock data from Yahoo Finance for the given ticker and start date. It also cleans the column names and removes any rows with missing data.

-   **`calculate_target(data, horizon=5)`**: Calculates the target variable, which is the percentage return over a 5-day horizon.

-   **`calculate_features(data)`**: Computes a set of technical indicators to be used as features for the models, including:
    -   `return_1d`: The 1-day percentage return.
    -   `volume_log`: The natural logarithm of the trading volume.
    -   `daily_range`: The daily price range normalized by the previous day's close.
    -   `RSI_14`: The 14-day Relative Strength Index.
    -   `MA_Crossover`: The difference between the 10-day and 50-day simple moving averages.

-   **`collect_data()`**: The main function that orchestrates the data collection process and saves the final features (`X`), target (`y`), and feature names into `data.npz`.

### `model.py`

This script handles the training and evaluation of the machine learning models.

-   **`run_model()`**: The main function of the script, which performs the following steps:
    1.  Loads the dataset from `data.npz`.
    2.  Splits the data into a training set (80%) and a test set (20%).
    3.  Trains three models:
        -   **OLS (Ordinary Least Squares)**: A standard linear regression model.
        -   **Huber Regressor**: A linear model that is robust to outliers.
        -   **SVR (Support Vector Regressor)**: A non-linear model using a Radial Basis Function (RBF) kernel. `GridSearchCV` is used to find the best hyperparameters for the SVR model.
    4.  Evaluates the models on the test set using Mean Squared Error (MSE) and Mean Absolute Error (MAE).
    5.  Saves the best-performing model (SVR) to `svr_model.pkl`.
    6.  Saves the test data and predictions for all models to `model_results.npz`.

### `analysis.py`

This script is used to analyze the performance of the trained models.

-   **`run_analysis()`**: The main function that:
    1.  Loads the test results from `model_results.npz`.
    2.  Generates a plot comparing the actual returns with the predictions from all three models.
    3.  Performs a robustness analysis by focusing on the 10 days where the OLS model had the highest errors, and then compares the performance of the Huber and SVR models on those same days.
    4.  Prints a markdown table summarizing the errors on these "hardest days."
    5.  Creates a bar chart to visualize the average error of each model on these outlier days.

### `prediction.py`

This script uses the trained model to make a prediction on the latest available data.

-   **`fetch_and_prepare_data(ticker="SPY")`**: Fetches the last 90 days of data for the given ticker.
-   **`calculate_features(data)`**: Calculates the same features as in `data.py`.
-   **`run_prediction()`**: The main function that:
    1.  Loads the saved SVR model from `svr_model.pkl`.
    2.  Fetches the latest data and calculates the features for the most recent day.
    3.  Predicts the 5-day return using the trained model.
    4.  Prints the prediction along with a simple trading decision (e.g., "Gain of 0.5% or more is likely.").

## Workflow

The diagram below illustrates the complete workflow of the project:

```
[data.py] --(data.npz)--> [model.py] --(svr_model.pkl, model_results.npz)--> [analysis.py]
                                     |
                                     +----(svr_model.pkl)--> [prediction.py]
```

