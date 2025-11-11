import numpy as np
import yfinance as yf
import pandas as pd
import joblib
from datetime import timedelta

def fetch_and_prepare_data(ticker = "SPY"):
    """Fetching data from yahoo finance"""
    try:
        start_date = (pd.to_datetime('today') - timedelta(days=90)).strftime('%Y-%m-%d')
        data = yf.download(ticker, start=start_date, end=pd.to_datetime("today"), auto_adjust=False)

        #changing columns names to small letters
        new_cols = []
        for col in data.columns:
            if isinstance(col, tuple):
                new_cols.append(col[0].lower())
            else:
                new_cols.append(col.lower())

        data.columns = new_cols

        if 'adj close' in data.columns:
            data = data.drop(columns=['adj close'])

        required_cols = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in data.columns for col in required_cols):
            raise KeyError("No price columns in data.")

        # deleting rows with no data
        data = data.dropna()
        return data
    except Exception as e:
        print(f"Error fetching data from yahoo finance: {e}")
        return pd.DataFrame()

def calculate_features(data):
    """Calculating easy returns"""
    #today's 1-day return
    data['return_1d'] = data['close'].pct_change() * 100

    #volumin normalization
    data['volume_log'] = np.log(data['volume'])

    #Calculating Volatility
    data['daily_range'] = (data['high'] - data['low']) / data['close'].shift(1)

    #Relative Strength Index (RSI) Calculation
    delta = data['close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    #using Exponential Moving Average (EMA)
    window = 14
    avg_gain = gain.ewm(com=window - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=window - 1, adjust=False).mean()

    #Relative Strength (RS)
    rs = avg_gain / avg_loss

    #RSI 100 - (100 / (1 + RS))
    data['RSI_14'] = 100 - (100 / (1 + rs))

    #Calculating MA crossover
    data['MA_Short'] = data['close'].rolling(window=10).mean()
    data['MA_Long'] = data['close'].rolling(window=50).mean()
    data['MA_Crossover'] = data['MA_Short'] - data['MA_Long']

    data = data.dropna()
    return data

def run_prediction():
    ticker = 'SPY'
    feature_cols = ['return_1d', 'volume_log', 'daily_range', 'RSI_14', 'MA_Crossover']

    print("1. Loading best SVR model...")
    try:
        best_model = joblib.load('svr_model.pkl')
    except FileNotFoundError:
        print("No model found! Run model.py first.")
        return

    print(f"2. Fetching data for {ticker} ticker (50 days needed)...")
    data = fetch_and_prepare_data(ticker)
    if data.empty:
        print("ERROR! Not enough data to calculate.")
        return
    data_with_features = calculate_features(data.copy())
    current_features_df = data_with_features.tail(1)[feature_cols]
    if current_features_df.empty:
        print("ERROR! Not enough data to calculate.")
        return
    X_predict = current_features_df.values
    last_date = current_features_df.index[0].strftime("%Y-%m-%d")

    print(f"3. Calculated features for day {last_date}.")
    prediction = best_model.predict(X_predict)

    print("\n==============================================")
    print("               SIGNAL PREDICTION              ")
    print("==============================================")
    print(f"Current date(features):  {last_date}")
    print(
        f"Expected close date:  {(current_features_df.index[0] + timedelta(days=7)).strftime('%Y-%m-%d')}")
    print(f"Predicted 5-day return: {prediction[0]:.2f}%")
    if prediction[0] > 0.5:
        print("DECISION: Gain of 0.5% or more is likely.")
    elif prediction[0] < -0.5:
        print("DECISION: Loss of -0.5% or less is likely.")
    else:
        print("DECISION: Stagnation.")
    print("==============================================")

if __name__ == "__main__":
    run_prediction()