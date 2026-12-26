"""
YES Bank monthly stock price project.
Run: python yesbank_analysis.py
Install: pip install pandas numpy scikit-learn
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = "data_YesBank_StockPrices.csv"

# 1. Load and inspect
df = pd.read_csv(DATA_FILE)
print("Shape:", df.shape)
print(df.info())
print(df.head())
print("Missing values:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())

# 2. Clean
df["Date"] = pd.to_datetime(df["Date"], format="%b-%y", errors="coerce")
df = df.dropna(subset=["Date"]).sort_values("Date")
df = df.drop_duplicates().drop_duplicates(subset=["Date"]).reset_index(drop=True)
assert (df["Low"] <= df[["Open", "Close"]].min(axis=1)).all()
assert (df["High"] >= df[["Open", "Close"]].max(axis=1)).all()
df.to_csv("YESBank_cleaned.csv", index=False)

# 3. EDA
print(df[["Open", "High", "Low", "Close"]].describe())
print("Date range:", df["Date"].min(), "to", df["Date"].max())
print("Lowest close:\n", df.loc[df["Close"].idxmin()])
print("Highest close:\n", df.loc[df["Close"].idxmax()])
df["monthly_return"] = df["Close"].pct_change()
print("Monthly return standard deviation:", df["monthly_return"].std())

# 4. Feature engineering: current month -> next month's close
df["range_pct"] = (df["High"] - df["Low"]) / df["Close"]
df["oc_change"] = (df["Close"] - df["Open"]) / df["Open"]
df["prev_return"] = df["Close"].pct_change()
df["target_next_close"] = df["Close"].shift(-1)
model_df = df.dropna().copy()

features = ["Open", "High", "Low", "Close",
            "range_pct", "oc_change", "prev_return"]
X = model_df[features]
y = model_df["target_next_close"]

# 5. Chronological train/test split (do not shuffle time series)
split = int(len(model_df) * 0.80)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 6. Train models
models = {
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(
        n_estimators=400, max_depth=4,
        min_samples_leaf=3, random_state=42
    )
}
results = []

# Persistence benchmark: next close = current close
baseline_pred = X_test["Close"].to_numpy()
def evaluate(name, actual, predicted):
    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "MAPE_percent": np.mean(
            np.abs((actual.to_numpy() - predicted) / actual.to_numpy())
        ) * 100
    }

results.append(evaluate("Persistence baseline", y_test, baseline_pred))
for name, model in models.items():
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    results.append(evaluate(name, y_test, prediction))

results_df = pd.DataFrame(results)
print("\nEvaluation:\n", results_df.to_string(index=False))
results_df.to_csv("YESBank_model_metrics.csv", index=False)
