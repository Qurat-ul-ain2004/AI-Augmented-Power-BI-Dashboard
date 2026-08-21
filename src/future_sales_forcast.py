import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression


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

print("=" * 50)
print("7-DAY FUTURE SALES FORECAST")
print("=" * 50)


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


# ==================================================
# TRAIN LINEAR REGRESSION USING ALL AVAILABLE DATA
# ==================================================

X = df[features]

y = df[target]


model = LinearRegression()

model.fit(
    X,
    y
)


print(
    "\nLinear Regression model trained "
    "using all available historical data."
)


# ==================================================
# PREPARE HISTORICAL SALES
# ==================================================

sales_history = list(
    df["Daily_Sales"]
)


last_date = df["Date"].max()


print(
    "\nLast available date:",
    last_date.date()
)


# ==================================================
# GENERATE FUTURE DATES
# ==================================================

future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=7,
    freq="D"
)


# ==================================================
# GENERATE 7-DAY FORECAST
# ==================================================

future_predictions = []


for future_date in future_dates:

    # Previous day's sales
    lag_1 = sales_history[-1]

    # Sales from 7 days ago
    lag_7 = sales_history[-7]

    # Average sales of previous 7 days
    rolling_7 = np.mean(
        sales_history[-7:]
    )


    future_features = pd.DataFrame(
        [
            {
                "Year": future_date.year,

                "Month": future_date.month,

                "Day": future_date.day,

                "DayOfWeek":
                    future_date.dayofweek,

                "DayOfYear":
                    future_date.dayofyear,

                "Lag_1":
                    lag_1,

                "Lag_7":
                    lag_7,

                "Rolling_7":
                    rolling_7
            }
        ]
    )


    prediction = model.predict(
        future_features
    )[0]


    # Prevent impossible negative sales
    prediction = max(
        prediction,
        0
    )


    future_predictions.append(
        prediction
    )


    # Add prediction to history
    # so next future day can use it
    sales_history.append(
        prediction
    )


# ==================================================
# CREATE FORECAST TABLE
# ==================================================

forecast = pd.DataFrame(
    {
        "Date":
            future_dates,

        "Predicted_Sales":
            future_predictions
    }
)


# ==================================================
# DISPLAY FORECAST
# ==================================================

print("\n" + "=" * 50)

print(
    "NEXT 7 DAYS SALES FORECAST"
)

print("=" * 50)


print(
    forecast.to_string(
        index=False,

        formatters={
            "Predicted_Sales":
                "{:,.2f} INR".format
        }
    )
)


# ==================================================
# TOTAL FORECAST
# ==================================================

total_forecast = (
    forecast["Predicted_Sales"].sum()
)

average_forecast = (
    forecast["Predicted_Sales"].mean()
)


print("\n" + "=" * 50)

print("FORECAST SUMMARY")

print("=" * 50)


print(
    f"\n7-Day Expected Sales: "
    f"{total_forecast:,.2f} INR"
)

print(
    f"Average Daily Forecast: "
    f"{average_forecast:,.2f} INR"
)


# ==================================================
# SAVE FORECAST
# ==================================================

output_file = (
    "data/processed/"
    "future_sales_forecast.csv"
)


forecast.to_csv(
    output_file,
    index=False
)


print(
    "\nForecast saved successfully to:"
)

print(output_file)


print("\n" + "=" * 50)

print(
    "LINEAR REGRESSION FORECAST COMPLETED"
)

print("=" * 50)