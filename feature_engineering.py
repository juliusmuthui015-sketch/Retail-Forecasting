import pandas as pd

def create_features(df):
    
    df['week'] = df['date'].dt.isocalendar().week
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    
    # Lag features
    df = df.sort_values(['Product','date'])
    df['lag_1'] = df.groupby('Product')['Sales'].shift(1)
    df['lag_2'] = df.groupby('Product')['Sales'].shift(2)
    
    # Rolling mean
    df['rolling_mean_4'] = df.groupby('Product')['Sales'].shift(1).rolling(4).mean()
    
    df.fillna(0, inplace=True)
    
    return df