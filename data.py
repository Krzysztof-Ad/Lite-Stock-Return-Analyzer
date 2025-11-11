import yfinance as yf
import pandas as pd
import numpy as np

def fetch_and_prepare_data(ticker = "SPY", start_date = "2017-01-01"):
    """Fetching data from yahoo finance"""
    try:
        data = yf.download(ticker, start=start_date, end=pd.to_datetime("today"))

        #changing columns names to small letters
        new_cols = []
        for col in data.columns:
            if isinstance(col, tuple):
                new_cols.append(col[0].lower())
            else:
                new_cols.append(col.lower())

        data.columns = new_cols

        # deleting rows with no data
        data = data.dropna()
        return data
    except Exception as e:
        print(f"Error fetching data from yahoo finance: {e}")
        return pd.DataFrame()

def calculate_target(data, horizon = 5):
    """Calculating target value in time horizon.
    Using 'shift(-horizon)', to put future price in current row."""
    #Calculating future close price
    future_close = data['close'].shift(-horizon)

    #Calculating (percentage return) Target y
    data['target_5d'] = ((future_close / data['close']) - 1) * 100

    data = data.dropna()
    return data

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

def collect_data():
    df = fetch_and_prepare_data()
    print("Shape of basic data: ", df.shape)
    print(df.head())

    df = calculate_target(df, horizon=5)
    print("\nTarget y (target_5d): ")
    print(df[['close', 'target_5d']].tail(10))

    df = calculate_features(df)
    print("\nDataFrame with features and target")
    print(df.head())

    feature_cols = ['return_1d', 'volume_log', 'daily_range', 'RSI_14', 'MA_Crossover']
    final_data = df[feature_cols + ['target_5d']]
    X = final_data[feature_cols].values
    y = final_data[['target_5d']].values

    print("\nFinal Dataset:")
    print(f"Number of sets (N): {X.shape[0]}")
    print(f"Number of features (p): {X.shape[1]}")
    print("First 5 rows X:\n", X[:5])
    print("First 5 values y:\n", y[:5])

    file_name = "data.npz"
    np.savez(file_name, X = X, y = y, feature_cols = feature_cols)
    print(f"\nDataset saved to {file_name}")

if __name__ == "__main__":
    collect_data()