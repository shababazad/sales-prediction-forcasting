import pandas as pd

def create_features(df, lags=(1,7), rolling_windows=(7,14)):
   
    df['date'] = pd.to_datetime(df['date'])
    
   
    df = df.sort_values('date').reset_index(drop=True)
    
    
    for lag in lags:
        df[f'lag_{lag}'] = df['sales'].shift(lag)
    
    
    for w in rolling_windows:
        df[f'rolling_mean_{w}'] = df['sales'].shift(1).rolling(window=w, min_periods=1).mean()
    
   
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    
    
    df = df.dropna().reset_index(drop=True)
    
    return df
