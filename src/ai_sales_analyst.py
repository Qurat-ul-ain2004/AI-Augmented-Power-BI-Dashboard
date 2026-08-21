import os
import pandas as pd
from groq import Groq


# ============================================================
# AI SALES ANALYST - AUTOMATIC VERSION
# ============================================================

print("=" * 60)
print("AI SALES ANALYST")
print("=" * 60)


# ============================================================
# FILE PATHS
# ============================================================

cleaned_file = "data/cleaned_amazon_sales.csv"
predictions_file = "data/processed/sales_predictions.csv"
forecast_file = "data/processed/future_sales_forecast.csv"
anomaly_file = "data/processed/sales_anomalies.csv"

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(cleaned_file, low_memory=False)
predictions = pd.read_csv(predictions_file)
forecast = pd.read_csv(forecast_file)
anomalies = pd.read_csv(anomaly_file)
detected_anomalies = anomalies[
    anomalies["Anomaly"] == True
].copy()

number_of_anomalies = len(detected_anomalies)

print("\nData loaded successfully.")


# ============================================================
# BUSINESS KPIs
# ============================================================

total_sales = df["Amount"].sum()
total_orders = df["Order ID"].nunique()
total_quantity = df["Qty"].sum()

cancelled_orders = df[
    df["Status"].str.contains("cancel", case=False, na=False)
]["Order ID"].nunique()

cancellation_rate = (cancelled_orders / total_orders) * 100

average_order_value = total_sales / total_orders


# ============================================================
# CATEGORY ANALYSIS
# ============================================================

category_sales = (
    df.groupby("Category")["Amount"]
    .sum()
    .sort_values(ascending=False)
)

top_category = category_sales.index[0]
top_category_sales = category_sales.iloc[0]


# ============================================================
# STATE ANALYSIS
# ============================================================

state_sales = (
    df.groupby("ship-state")["Amount"]
    .sum()
    .sort_values(ascending=False)
)

top_state = state_sales.index[0]
top_state_sales = state_sales.iloc[0]


# ============================================================
# MODEL PERFORMANCE
# ============================================================

mae = None
rmse = None
mape = None

# Try to read model metrics if they exist
metrics_file = "data/processed/model_metrics.csv"

if os.path.exists(metrics_file):
    metrics = pd.read_csv(metrics_file)

    if "MAE" in metrics.columns:
        mae = metrics["MAE"].iloc[0]

    if "RMSE" in metrics.columns:
        rmse = metrics["RMSE"].iloc[0]

    if "MAPE" in metrics.columns:
        mape = metrics["MAPE"].iloc[0]


# ============================================================
# FORECAST ANALYSIS
# ============================================================

forecast["Predicted_Sales"] = (
    forecast["Predicted_Sales"]
    .astype(str)
    .str.replace(" INR", "", regex=False)
    .str.replace(",", "", regex=False)
)

forecast["Predicted_Sales"] = pd.to_numeric(
    forecast["Predicted_Sales"],
    errors="coerce"
)

forecast_total = forecast["Predicted_Sales"].sum()
forecast_average = forecast["Predicted_Sales"].mean()

forecast_start = forecast["Date"].iloc[0]
forecast_end = forecast["Date"].iloc[-1]


# ============================================================
# CREATE BUSINESS SUMMARY
# ============================================================

business_data = f"""
AMAZON INDIA SALES ANALYSIS

BUSINESS KPIs
Total Sales: {total_sales:,.2f} INR
Total Orders: {total_orders:,}
Total Quantity Sold: {total_quantity:,}
Cancelled Orders: {cancelled_orders:,}
Cancellation Rate: {cancellation_rate:.2f}%
Average Order Value: {average_order_value:,.2f} INR

TOP CATEGORY
Category: {top_category}
Sales: {top_category_sales:,.2f} INR

TOP STATE
State: {top_state}
Sales: {top_state_sales:,.2f} INR

TOP 5 CATEGORIES BY SALES
{category_sales.head(5).to_string()}

TOP 5 STATES BY SALES
{state_sales.head(5).to_string()}

FORECAST PERIOD
Start Date: {forecast_start}
End Date: {forecast_end}

7-DAY EXPECTED SALES:
{forecast_total:,.2f} INR

AVERAGE DAILY FORECAST:
{forecast_average:,.2f} INR
"""


# ============================================================
# MODEL INFORMATION
# ============================================================

if mae is not None:
    model_data = f"""
MODEL PERFORMANCE

MAE: {mae:,.2f} INR
RMSE: {rmse:,.2f} INR
MAPE: {mape:.2f}%
"""
else:
    model_data = """
MODEL PERFORMANCE

Model metrics file was not found.
Use the available forecast data for analysis.
"""


# ============================================================
# GROQ API
# ============================================================

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError(
        "GROQ_API_KEY not found. Please configure your API key."
    )

client = Groq(api_key=api_key)


# ============================================================
# BUSINESS CONTEXT FOR AI
# ============================================================
if number_of_anomalies > 0:
    anomaly_summary = detected_anomalies[
        [
            "Date",
            "Daily_Sales",
            "Anomaly_Type"
        ]
    ].to_string(index=False)
else:
    anomaly_summary = "No significant sales anomalies were detected."
business_context = f"""
You are an AI Sales Analyst for an Amazon India sales project.

Here is the actual business data:

Total Sales: {total_sales:,.2f} INR
Total Orders: {total_orders:,}
Total Quantity Sold: {total_quantity:,}
Cancelled Orders: {cancelled_orders:,}
Cancellation Rate: {cancellation_rate:.2f}%
Average Order Value: {average_order_value:,.2f} INR

Top Category:
{top_category} - {top_category_sales:,.2f} INR

Top State:
{top_state} - {top_state_sales:,.2f} INR

Top 5 Categories:
{category_sales.head(5).to_string()}

Top 5 States:
{state_sales.head(5).to_string()}

7-Day Forecast:
Forecast Period: {forecast_start} to {forecast_end}
Expected Sales: {forecast_total:,.2f} INR
Average Daily Forecast: {forecast_average:,.2f} INR
ANOMALY DETECTION

Number of detected anomalies:
{number_of_anomalies}

Detected anomalies:
{anomaly_summary}
"""


# ============================================================
# INTERACTIVE AI SALES ASSISTANT
# ============================================================

print("\n")
print("=" * 60)
print("AI SALES ASSISTANT")
print("=" * 60)

print("\nYour sales data has been loaded.")
print("You can ask questions about your sales data.")
print("Type 'exit' to close the assistant.\n")


while True:

    question = input("Ask your question: ")

    if question.lower().strip() == "exit":
        print("\nAI Sales Assistant closed.")
        break

    if not question.strip():
        print("Please enter a question.")
        continue

    prompt = f"""
{business_context}

USER QUESTION:
{question}

Answer the user's question using ONLY the provided sales data.

Rules:
Rules:
- Use ONLY the provided sales data.
- Do not invent statistics.
- Do not calculate percentages unless necessary.
- If you calculate a percentage, verify the calculation carefully.
- Do not claim that cancellations represent lost revenue unless the data supports it.
- Clearly distinguish facts from recommendations.
"""

    try:

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional business intelligence "
                        "and sales analyst."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.3,
            max_tokens=1000
        )

        answer = response.choices[0].message.content

        print("\nAI:")
        print(answer)
        print()

    except Exception as e:

        print("\nError communicating with Groq:")
        print(e)
        print()