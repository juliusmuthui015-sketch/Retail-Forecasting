from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor # pyright: ignore[reportMissingImports]

def train_models(df):

    features = [
        'Discount (%)','In-Store Promo','Catalogue Promo',
        'Store End Promo','Google_Mobility','Covid_Flag',
        'lag_1','lag_2','rolling_mean_4','month','week'
    ]

    X = df[features]
    y = df['Sales']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100)
    rf.fit(X_train, y_train)

    # XGBoost
    xgb = XGBRegressor()
    xgb.fit(X_train, y_train)

    return rf, xgb, X_test, y_test