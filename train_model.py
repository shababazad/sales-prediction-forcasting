"""Train a simple regression model using lag features."""
import argparse
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import joblib
from features import create_features

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

if __name__ == '__main__':
   
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, default='sales.csv')
    p.add_argument('--model_out', type=str, default='model.joblib')
    args = p.parse_args()

 
    df = pd.read_csv(args.data)
    df_feat = create_features(df)

    features = [c for c in df_feat.columns if c not in ('date', 'sales')]
    X = df_feat[features]
    y = df_feat['sales']

   
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, shuffle=False, test_size=0.2
    )

  
    if len(X_train) < 50:
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)

   
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

  
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5   
    mape_v = mape(y_test.values, preds)

    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}, MAPE: {mape_v:.2f}%")

   
    joblib.dump({'model': model, 'features': features}, args.model_out)
    print(f"Saved model to {args.model_out}")
