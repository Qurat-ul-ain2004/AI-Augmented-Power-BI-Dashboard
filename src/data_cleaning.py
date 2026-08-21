import pandas as pd
from streamlit import columns
df = pd.read_csv("C:\\Users\\user\\OneDrive\\Desktop\\proposal\\data\\Amazon Sale Report.csv", low_memory=False)
print("original shape of the dataset:", df.shape)
#remove unwanted columns 
df.drop(columns=["Unnamed: 22"],inplace=True)
#covert date to time 
df["Date"] = pd.to_datetime(
    df["Date"],
    format="%m-%d-%y",
    errors="coerce"
)

df["ship-postal-code"] = df["ship-postal-code"].astype(str) 

df["promotion-ids"] = df["promotion-ids"].fillna("No Promotion")

df["fulfilled-by"] = df["fulfilled-by"].fillna("Not Available")

df["Courier Status"] = df["Courier Status"].fillna("Unknown")

df["Amount_Missing"] = df["Amount"].isna()

df.drop_duplicates(inplace=True)

print("Cleaned shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

df.to_csv(
    "data/cleaned_amazon_sales.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")