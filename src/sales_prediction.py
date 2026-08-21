import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# SALES PREDICTION USING LINEAR REGRESSION
# ==================================================

print("=" * 60)
print("SALES PREDICTION - LINEAR REGRESSION")
print("=" * 60)


# ==================================================
# LOAD ML-READY DATA
# ==================================================

input_file = "data/processed/amazon_sales_ml_ready.csv"

df = pd.read_csv(input_file)

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df = df.sort_values("Date").reset_index(drop=True)

print("\nDataset shape:", df.shape)


# ==================================================
# FEATURES AND TARGET
# ==================================================

features = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "DayOfYear",
    "Lag_1",
    "Lag_7",
    "Rolling_7"
]

target = "Daily_Sales"

X = df[features]
y = df[target]


# ==================================================
# TIME-BASED TRAIN / TEST SPLIT
# ==================================================

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

test_dates = (
    df["Date"]
    .iloc[split_index:]
    .reset_index(drop=True)
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))


# ==================================================
# TRAIN LINEAR REGRESSION MODEL
# ==================================================

model = LinearRegression()

model.fit(
    X_train,
    y_train
)

print("\nLinear Regression model trained successfully.")


# ==================================================
# MAKE PREDICTIONS
# ==================================================

y_pred = model.predict(
    X_test
)


# ==================================================
# MODEL EVALUATION
# ==================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

actual_array = np.array(y_test)
predicted_array = np.array(y_pred)

non_zero = actual_array != 0

if non_zero.sum() > 0:

    mape = np.mean(
        np.abs(
            (
                actual_array[non_zero]
                - predicted_array[non_zero]
            )
            /
            actual_array[non_zero]
        )
    ) * 100

else:

    mape = np.nan

r2 = r2_score(
    y_test,
    y_pred
)


# ==================================================
# DISPLAY MODEL PERFORMANCE
# ==================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"MAE:  {mae:,.2f} INR")
print(f"RMSE: {rmse:,.2f} INR")
print(f"MAPE: {mape:.2f}%")
print(f"R2 Score: {r2:.4f}")


# ==================================================
# ACTUAL VS PREDICTED RESULTS
# ==================================================

results = pd.DataFrame(
    {
        "Date": test_dates,
        "Actual_Sales":
            y_test.reset_index(drop=True),
        "Predicted_Sales":
            y_pred
    }
)

print("\nActual vs Predicted Sales:")

print(
    results.head(10)
)


# ==================================================
# CREATE OUTPUT DIRECTORY
# ==================================================

output_dir = "data/processed"

os.makedirs(
    output_dir,
    exist_ok=True
)


# ==================================================
# SAVE PREDICTIONS
# ==================================================

predictions_file = os.path.join(
    output_dir,
    "sales_predictions.csv"
)

results.to_csv(
    predictions_file,
    index=False
)

print("\nPredictions saved to:")
print(predictions_file)


# ==================================================
# SAVE MODEL METRICS
# ==================================================

metrics = pd.DataFrame(
    {
        "Model": [
            "Linear Regression"
        ],

        "MAE": [
            mae
        ],

        "RMSE": [
            rmse
        ],

        "MAPE": [
            mape
        ],

        "R2_Score": [
            r2
        ]
    }
)

metrics_file = os.path.join(
    output_dir,
    "model_metrics.csv"
)

metrics.to_csv(
    metrics_file,
    index=False
)

print("\nModel metrics saved to:")
print(metrics_file)


# ==================================================
# ACTUAL VS PREDICTED GRAPH
# ==================================================

plt.figure(
    figsize=(12, 6)
)

plt.plot(
    results["Date"],
    results["Actual_Sales"],
    marker="o",
    label="Actual Sales"
)

plt.plot(
    results["Date"],
    results["Predicted_Sales"],
    marker="o",
    label="Predicted Sales"
)

plt.xlabel("Date")

plt.ylabel("Sales (INR)")

plt.title(
    "Actual vs Predicted Daily Sales - Linear Regression"
)

plt.legend()

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.show()


print("\n" + "=" * 60)
print("LINEAR REGRESSION SALES PREDICTION COMPLETED")
print("=" * 60)