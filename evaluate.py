import numpy as np

def weighted_mape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)

def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    wmape = weighted_mape(y_test, preds)
    accuracy = 1 - wmape
    
    return wmape, accuracy