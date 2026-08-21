import os
import pandas as pd

from sklearn.ensemble import IsolationForest


# ============================================================
# SALES ANOMALY DETECTION USING ISOLATION FOREST
# ============================================================

print("=" * 60)
print("SALES ANOMALY DETECTION - ISOLATION FOREST")
print("=" * 60)


# ============================================================
# LOAD CLEANED DATA
# ============================================================

input_file = "data/cleaned_amazon_sales.csv"

df = pd.read_csv(
    input_file,
    low_memory=False
)

print("\nDataset loaded:", df.shape)


# ============================================================
# CONVERT DATE
# ============================================================

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df = df.dropna(
    subset=["Date"]
)

print("\nDate conversion completed.")


# ============================================================
# CREATE DAILY SALES DATA
# ============================================================

daily_sales = (
    df.groupby("Date")["Amount"]
    .sum()
    .reset_index()
)

daily_sales.columns = [
    "Date",
    "Daily_Sales"
]

daily_sales = daily_sales.sort_values(
    "Date"
).reset_index(drop=True)


print(
    "\nDaily sales records:",
    len(daily_sales)
)


# ============================================================
# ADD SUPPORTING FEATURES
# ============================================================

daily_sales["Rolling_Mean_7"] = (
    daily_sales["Daily_Sales"]
    .rolling(window=7)
    .mean()
)

daily_sales["Rolling_Std_7"] = (
    daily_sales["Daily_Sales"]
    .rolling(window=7)
    .std()
)

daily_sales["Sales_Change"] = (
    daily_sales["Daily_Sales"]
    .pct_change()
)


# ============================================================
# FILL MISSING FEATURE VALUES
# ============================================================

daily_sales["Rolling_Mean_7"] = (
    daily_sales["Rolling_Mean_7"]
    .fillna(
        daily_sales["Daily_Sales"]
    )
)

daily_sales["Rolling_Std_7"] = (
    daily_sales["Rolling_Std_7"]
    .fillna(0)
)

daily_sales["Sales_Change"] = (
    daily_sales["Sales_Change"]
    .replace(
        [float("inf"), float("-inf")],
        0
    )
    .fillna(0)
)


# ============================================================
# SELECT FEATURES FOR ISOLATION FOREST
# ============================================================

features = daily_sales[
    [
        "Daily_Sales",
        "Rolling_Mean_7",
        "Rolling_Std_7",
        "Sales_Change"
    ]
]


# ============================================================
# CREATE ISOLATION FOREST MODEL
# ============================================================

model = IsolationForest(
    n_estimators=200,
    contamination=0.03,
    random_state=42
)


# ============================================================
# TRAIN MODEL AND DETECT ANOMALIES
# ============================================================

daily_sales["Anomaly_Score"] = (
    model.fit_predict(features)
)


# Isolation Forest returns:
#  1  = Normal
# -1  = Anomaly

daily_sales["Anomaly"] = (
    daily_sales["Anomaly_Score"] == -1
)


# ============================================================
# CALCULATE MODEL DECISION SCORE
# ============================================================

daily_sales["Anomaly_Strength"] = (
    model.decision_function(features)
)


# Lower values mean more unusual observations


# ============================================================
# CREATE ANOMALY TYPE
# ============================================================

daily_sales["Anomaly_Type"] = "Normal"

# For every anomaly, compare sales with the 7-day rolling mean

daily_sales.loc[
    (daily_sales["Anomaly"] == True)
    & (daily_sales["Daily_Sales"] >= daily_sales["Rolling_Mean_7"]),
    "Anomaly_Type"
] = "High Sales Anomaly"


daily_sales.loc[
    (daily_sales["Anomaly"] == True)
    & (daily_sales["Daily_Sales"] < daily_sales["Rolling_Mean_7"]),
    "Anomaly_Type"
] = "Low Sales Anomaly"

# ============================================================
# GET ONLY DETECTED ANOMALIES
# ============================================================

anomalies = daily_sales[
    daily_sales["Anomaly"] == True
].copy()


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("ANOMALY RESULTS")
print("=" * 60)


print(
    "\nTotal days analyzed:",
    len(daily_sales)
)


print(
    "Total anomalies detected:",
    len(anomalies)
)


if len(anomalies) > 0:

    print("\nDetected anomalies:")

    print(
        anomalies[
            [
                "Date",
                "Daily_Sales",
                "Rolling_Mean_7",
                "Sales_Change",
                "Anomaly_Strength",
                "Anomaly_Type"
            ]
        ].to_string(
            index=False
        )
    )

else:

    print(
        "\nNo significant sales anomalies detected."
    )


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

output_dir = "data/processed"

os.makedirs(
    output_dir,
    exist_ok=True
)


# ============================================================
# SAVE ALL DAILY SALES + ANOMALY RESULTS
# ============================================================

output_file = os.path.join(
    output_dir,
    "sales_anomalies.csv"
)


daily_sales.to_csv(
    output_file,
    index=False
)


print(
    "\nFull anomaly dataset saved to:"
)

print(output_file)


# ============================================================
# SAVE ONLY DETECTED ANOMALIES
# ============================================================

detected_file = os.path.join(
    output_dir,
    "detected_anomalies.csv"
)


anomalies.to_csv(
    detected_file,
    index=False
)


print(
    "\nDetected anomalies saved to:"
)

print(detected_file)


# ============================================================
# COMPLETED
# ============================================================

print("\n" + "=" * 60)
print("ANOMALY DETECTION COMPLETED")
print("=" * 60)