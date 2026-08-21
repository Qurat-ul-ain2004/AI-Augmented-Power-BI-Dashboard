import pandas as pd

# Load cleaned dataset
df = pd.read_csv(
    "data/cleaned_amazon_sales.csv",
    low_memory=False
)

# Convert Date again after reading CSV
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")


# ==========================================
# BASIC BUSINESS KPIs
# ==========================================

total_sales = df["Amount"].sum()

total_orders = df["Order ID"].nunique()

total_quantity = df["Qty"].sum()

cancelled_orders = df.loc[
    df["Status"] == "Cancelled",
    "Order ID"
].nunique()

cancellation_rate = (
    cancelled_orders / total_orders
) * 100


# Average Order Value
order_sales = df.groupby("Order ID")["Amount"].sum()

average_order_value = order_sales.mean()


# ==========================================
# DISPLAY KPIs
# ==========================================

print("=" * 50)
print("AMAZON SALES BUSINESS KPIs")
print("=" * 50)

print(f"\nTotal Sales: {total_sales:,.2f} INR")

print(f"Total Orders: {total_orders:,}")

print(f"Total Quantity Sold: {total_quantity:,}")

print(f"Cancelled Orders: {cancelled_orders:,}")

print(f"Cancellation Rate: {cancellation_rate:.2f}%")

print(f"Average Order Value: {average_order_value:,.2f} INR")
# ==========================================
# SALES BY CATEGORY
# ==========================================

category_sales = (
    df.groupby("Category")["Amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\n" + "=" * 50)
print("SALES BY CATEGORY")
print("=" * 50)

print(category_sales)
# ==========================================
# MONTHLY SALES
# ==========================================

monthly_sales = (
    df.groupby(df["Date"].dt.to_period("M"))["Amount"]
    .sum()
)

print("\n" + "=" * 50)
print("MONTHLY SALES")
print("=" * 50)

print(monthly_sales)
# ==========================================
# SALES BY STATE
# ==========================================

state_sales = (
    df.groupby("ship-state")["Amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\n" + "=" * 50)
print("TOP 10 STATES BY SALES")
print("=" * 50)

print(state_sales.head(10))