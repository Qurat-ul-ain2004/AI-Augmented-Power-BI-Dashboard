import pandas as pd
import numpy as np 
df =pd.read_csv("C:\\Users\\user\\OneDrive\\Desktop\\proposal\\data\\Amazon Sale Report.csv",low_memory=False)
print(df.head())
print("\nColumns in the dataset:")
print(df.columns.tolist())
print("\nData types of each column:")
print(df.dtypes)
print("\nMissing values in each column:")
print(df.isnull().sum())
#duplicate analysis 
print("\n" + "="*50)
print("\nDuplicate rows in the dataset:")
print("="*50)
duplicate_rows = df.duplicated().sum()
print(f"\nCompletely duplicate rows: {duplicate_rows}")
duplicate_order = df["Order ID"].duplicated().sum()
print(f"\nDuplicate Order ID values: {duplicate_order}")
unique_order = df["Order ID"].nunique()
print(f"\nUnique Order ID values: {unique_order}")
order_count = df["Order ID"].value_counts()
print("\n Order ID appearing more than once:")
print(order_count[order_count > 1].sum())
print("\n Top 10 order ids by number of rows")
print(order_count.head(10))
#inspect repeated order ids
order_id = "403-4984515-8861958"
order_data = df[df["Order ID"] == order_id]
print("\n" + "=" * 50)
print("REPEATED ORDER DETAILS")
print("=" * 50)
print(order_data.to_string(index=False))
# ==========================================
# AMOUNT MISSING VALUE ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("AMOUNT MISSING VALUE ANALYSIS")
print("=" * 50)

# Rows where Amount is missing
missing_amount = df[df["Amount"].isna()]

print("\nNumber of rows with missing Amount:")
print(len(missing_amount))

# Check order status of rows with missing Amount
print("\nStatus of rows with missing Amount:")
print(missing_amount["Status"].value_counts())

# Check fulfilment of rows with missing Amount
print("\nFulfilment of rows with missing Amount:")
print(missing_amount["Fulfilment"].value_counts())

# Check currency of rows with missing Amount
print("\nCurrency of rows with missing Amount:")
print(missing_amount["currency"].value_counts(dropna=False))
# ==========================================
# NON-CANCELLED ORDERS WITH MISSING AMOUNT
# ==========================================

print("\n" + "=" * 50)
print("NON-CANCELLED ORDERS WITH MISSING AMOUNT")
print("=" * 50)

non_cancelled_missing = df[
    (df["Amount"].isna()) &
    (df["Status"] != "Cancelled")
]

print("\nNumber of non-cancelled rows with missing Amount:")
print(len(non_cancelled_missing))

print("\nStatus:")
print(non_cancelled_missing["Status"].value_counts())

print("\nSample rows:")
print(
    non_cancelled_missing[
        [
            "Order ID",
            "Date",
            "Status",
            "Fulfilment",
            "Category",
            "Qty",
            "currency",
            "Amount"
        ]
    ].head(20).to_string(index=False))
# ==========================================
# QUANTITY ANALYSIS FOR MISSING AMOUNT
# ==========================================

print("\n" + "=" * 50)
print("QUANTITY ANALYSIS FOR MISSING AMOUNT")
print("=" * 50)

missing_amount = df[df["Amount"].isna()]

print("\nQuantity distribution:")
print(missing_amount["Qty"].value_counts().sort_index())

print("\nRows with Qty = 0:")
print((missing_amount["Qty"] == 0).sum())

print("\nRows with Qty > 0:")
print((missing_amount["Qty"] > 0).sum())

print("\nRows with Qty < 0:")
print((missing_amount["Qty"] < 0).sum())
# ==========================================
# POSITIVE QUANTITY + MISSING AMOUNT
# ==========================================

print("\n" + "=" * 50)
print("POSITIVE QUANTITY + MISSING AMOUNT")
print("=" * 50)

positive_qty_missing_amount = df[
    (df["Amount"].isna()) &
    (df["Qty"] > 0)
]

print("\nNumber of rows:")
print(len(positive_qty_missing_amount))

print("\nStatus:")
print(positive_qty_missing_amount["Status"].value_counts())

print("\nFulfilment:")
print(positive_qty_missing_amount["Fulfilment"].value_counts())

print("\nCategory:")
print(positive_qty_missing_amount["Category"].value_counts())

print("\nSample records:")
print(
    positive_qty_missing_amount[
        [
            "Order ID",
            "Date",
            "Status",
            "Fulfilment",
            "Category",
            "Qty",
            "currency",
            "Amount"
        ]
    ].to_string(index=False)
)
