import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    df.columns = df.columns.str.strip()
    
    # Convert date
    df['date'] = pd.to_datetime(df['date'])
    
    # Convert discount %
    df['Discount (%)'] = df['Discount (%)'].str.replace('%','').astype(float)
    
    # Fill missing values
    df.fillna(0, inplace=True)
    
    return df