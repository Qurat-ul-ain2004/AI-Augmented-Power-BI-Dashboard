import pandas as pd 
import os 
#load cleaned dataset
input_file= "C:\\Users\\user\\OneDrive\\Desktop\\proposal\\data\\cleaned_amazon_sales.csv"
df= pd.read_csv(input_file,low_memory=False)
print("FEATURE ENGINEERING")
print("\nOriginal shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

print("\nDate conversion completed.")
print("Missing dates:", df["Date"].isna().sum())
daily_sales = (
    df.groupby("Date", as_index=False)["Amount"]
    .sum()
    .rename(columns={"Amount": "Daily_Sales"})
)

print("\nDaily sales dataset shape:", daily_sales.shape)

print("\nSample daily sales:")
print(daily_sales.head())
daily_sales["Year"] = daily_sales["Date"].dt.year
daily_sales["Month"] = daily_sales["Date"].dt.month
daily_sales["Day"] = daily_sales["Date"].dt.day
daily_sales["DayOfWeek"] = daily_sales["Date"].dt.dayofweek
daily_sales["DayOfYear"] = daily_sales["Date"].dt.dayofyear
daily_sales["Lag_1"] = daily_sales["Daily_Sales"].shift(1)
daily_sales["Lag_7"] = daily_sales["Daily_Sales"].shift(7)
daily_sales["Rolling_7"] = (
    daily_sales["Daily_Sales"]
    .shift(1)
    .rolling(window=7)
    .mean()
)


# ==================================================
# REMOVE ROWS CREATED BY LAG FEATURES
# ==================================================

daily_sales = daily_sales.dropna().reset_index(drop=True)


# ==================================================
# SAVE FEATURE-ENGINEERED DATA
# ==================================================

output_dir = "data/processed"

os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    "amazon_sales_ml_ready.csv"
)

daily_sales.to_csv(output_file, index=False)


# ==================================================
# FINAL OUTPUT
# ==================================================

print("\n" + "=" * 50)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 50)

print("\nFinal shape:", daily_sales.shape)

print("\nFeatures:")
print(daily_sales.columns.tolist())

print("\nSample ML-ready data:")
print(daily_sales.head())

print("\nSaved successfully to:")
print(output_file)