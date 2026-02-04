import pandas as pd
import numpy as np

df = pd.read_csv("eth_15m_data_2017_to_2025.csv")

# Time handling
df['open_time'] = pd.to_datetime(df['Open time'])
df = df.sort_values('open_time')

# Price features
df['return_pct'] = (df['Close'] - df['Open']) / df['Open'] * 100
df['log_return'] = np.log(df['Close'] / df['Open'])
df['range'] = df['High'] - df['Low']
df['normalized_range'] = df['range'] / df['Open']

# Volume features
df['volume_spike_ratio'] = df['Volume'] / df['Volume'].rolling(10).mean()
df['trade_intensity'] = df['Volume'] / df['Number of trades']

# Buy pressure
df['buy_pressure_ratio'] = df['Taker buy base asset volume'] / df['Volume']

# Time features
df['hour'] = df['open_time'].dt.hour
df['day_of_week'] = df['open_time'].dt.day_name()

# Drop NA rows from rolling
df = df.dropna()

df.to_csv("eth_15m_clean_features.csv", index=False)
