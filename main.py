from src.data_preprocessing import load_data, clean_data # pyright: ignore[reportMissingImports]
from src.feature_engineering import create_features # pyright: ignore[reportMissingImports]
from src.train_model import train_models # pyright: ignore[reportMissingImports]
from src.evaluate import evaluate # pyright: ignore[reportMissingImports]

# Load data
df = load_data("data/forecasting_data.csv")

# Clean
df = clean_data(df)

# Features
df = create_features(df)

# Train
rf, xgb, X_test, y_test = train_models(df)

# Evaluate
rf_wmape, rf_acc = evaluate(rf, X_test, y_test)
xgb_wmape, xgb_acc = evaluate(xgb, X_test, y_test)

print("Random Forest:", rf_wmape, rf_acc)
print("XGBoost:", xgb_wmape, xgb_acc)