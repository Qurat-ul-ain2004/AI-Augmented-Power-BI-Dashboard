import os
import json
import pandas as pd
from groq import Groq


# ============================================================
# AI INSIGHTS GENERATOR
# ============================================================

print("=" * 60)
print("AI INSIGHTS GENERATOR")
print("=" * 60)


# ============================================================
# FILES
# ============================================================

cleaned_file = "data/cleaned_amazon_sales.csv"
forecast_file = "data/processed/future_sales_forecast.csv"
anomaly_file = "data/processed/sales_anomalies.csv"
metrics_file = "data/processed/model_metrics.csv"


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    cleaned_file,
    low_memory=False
)

forecast = pd.read_csv(
    forecast_file
)

anomalies = pd.read_csv(
    anomaly_file
)

metrics = pd.read_csv(
    metrics_file
)

print("\nData loaded successfully.")


# ============================================================
# BUSINESS KPIs
# ============================================================

total_sales = df["Amount"].sum()

total_orders = df["Order ID"].nunique()

total_quantity = df["Qty"].sum()


cancelled_orders = df[
    df["Status"].str.contains(
        "cancel",
        case=False,
        na=False
    )
]["Order ID"].nunique()


cancellation_rate = (
    cancelled_orders / total_orders
) * 100


average_order_value = (
    total_sales / total_orders
)


# ============================================================
# CATEGORY ANALYSIS
# ============================================================

category_sales = (
    df.groupby("Category")["Amount"]
    .sum()
    .sort_values(
        ascending=False
    )
)

top_category = category_sales.index[0]

top_category_sales = category_sales.iloc[0]


# ============================================================
# GEOGRAPHICAL ANALYSIS
# ============================================================

state_sales = (
    df.groupby("ship-state")["Amount"]
    .sum()
    .sort_values(
        ascending=False
    )
)

top_state = state_sales.index[0]

top_state_sales = state_sales.iloc[0]


# ============================================================
# LINEAR REGRESSION MODEL PERFORMANCE
# ============================================================

mae = metrics["MAE"].iloc[0]

rmse = metrics["RMSE"].iloc[0]

mape = metrics["MAPE"].iloc[0]

r2 = metrics["R2_Score"].iloc[0]


# ============================================================
# FUTURE SALES FORECAST
# ============================================================

forecast["Predicted_Sales"] = (
    forecast["Predicted_Sales"]
    .astype(str)
    .str.replace(
        " INR",
        "",
        regex=False
    )
    .str.replace(
        ",",
        "",
        regex=False
    )
)


forecast["Predicted_Sales"] = pd.to_numeric(
    forecast["Predicted_Sales"],
    errors="coerce"
)


forecast_total = (
    forecast["Predicted_Sales"].sum()
)

forecast_average = (
    forecast["Predicted_Sales"].mean()
)


# ============================================================
# ANOMALY ANALYSIS
# ============================================================

detected_anomalies = anomalies[
    anomalies["Anomaly"] == True
].copy()


number_of_anomalies = len(
    detected_anomalies
)


if number_of_anomalies > 0:

    anomaly_text = detected_anomalies[
        [
            "Date",
            "Daily_Sales",
            "Anomaly_Type"
        ]
    ].to_string(
        index=False
    )

else:

    anomaly_text = (
        "No significant sales anomalies detected."
    )


# ============================================================
# GROQ API
# ============================================================

api_key = os.getenv(
    "GROQ_API_KEY"
)


if not api_key:

    raise RuntimeError(
        "GROQ_API_KEY not found."
    )


client = Groq(
    api_key=api_key
)


# ============================================================
# AI PROMPT
# ============================================================

prompt = f"""
You are a professional Business Intelligence analyst.

Analyze this Amazon India sales project using ONLY the
data provided below.

BUSINESS DATA

Total Sales: {total_sales:,.2f} INR
Total Orders: {total_orders:,}
Total Quantity: {total_quantity:,}
Cancelled Orders: {cancelled_orders:,}
Cancellation Rate: {cancellation_rate:.2f}%
Average Order Value: {average_order_value:,.2f} INR

CATEGORY PERFORMANCE

Top Category: {top_category}
Top Category Sales: {top_category_sales:,.2f} INR

GEOGRAPHICAL PERFORMANCE

Top State by Sales Value: {top_state}
Top State Sales Value: {top_state_sales:,.2f} INR

SALES FORECAST

Forecasting Model: Linear Regression

Model Test Performance:
MAE: {mae:,.2f} INR
RMSE: {rmse:,.2f} INR
MAPE: {mape:.2f}%
R2 Score: {r2:.4f}

7-Day Expected Sales: {forecast_total:,.2f} INR
Average Daily Forecast: {forecast_average:,.2f} INR

ANOMALY DETECTION

Anomaly Detection Model: Isolation Forest

Number of Detected Anomalies: {number_of_anomalies}

Detected Sales Anomalies:

{anomaly_text}


TASK

Generate exactly 5 business insights.

You MUST generate one insight for each of these types,
in this exact order:

1. Sales
2. Category
3. Geography
4. Forecast
5. Anomaly

For each insight provide:

- Insight_Type
- Insight
- Recommendation


IMPORTANT RULES

- Use only the provided data.
- Do not invent statistics.
- Do not invent reasons for sales changes.
- Do not claim a cause of an anomaly unless the data proves it.
- The geography insight must refer to sales value,
  not sales volume.
- The forecast was generated using Linear Regression.
- Do not describe the forecast as highly accurate.
- When discussing forecast reliability, use the provided
  model evaluation metrics.
- MAPE represents average percentage forecasting error.
- R2 Score measures how much variation in test sales
  was explained by the model.
- Do not convert MAPE into an accuracy percentage.
- Anomalies were detected using Isolation Forest.
- For anomaly recommendations, recommend investigation
  using available business data rather than assuming causes.
- Keep insights concise and professional.
- Keep recommendations practical and actionable.
- Do not use markdown.
- Do not add explanations before or after the JSON.


RETURN FORMAT

Return ONLY a valid JSON array in exactly this format:

[
    {{
        "Insight_Type": "Sales",
        "Insight": "Your sales insight here",
        "Recommendation": "Your recommendation here"
    }},
    {{
        "Insight_Type": "Category",
        "Insight": "Your category insight here",
        "Recommendation": "Your recommendation here"
    }},
    {{
        "Insight_Type": "Geography",
        "Insight": "Your geography insight here",
        "Recommendation": "Your recommendation here"
    }},
    {{
        "Insight_Type": "Forecast",
        "Insight": "Your forecast insight here",
        "Recommendation": "Your recommendation here"
    }},
    {{
        "Insight_Type": "Anomaly",
        "Insight": "Your anomaly insight here",
        "Recommendation": "Your recommendation here"
    }}
]
"""


# ============================================================
# CALL GROQ / LLM
# ============================================================

print(
    "\nGenerating AI insights using Groq..."
)


response = client.chat.completions.create(

    model="openai/gpt-oss-20b",

    messages=[

        {
            "role": "system",

            "content": (
                "You are an expert business analyst. "
                "Return only valid JSON when requested."
            )
        },

        {
            "role": "user",
            "content": prompt
        }
    ],

    temperature=0.2,

    max_tokens=2000
)


# ============================================================
# GET AI RESPONSE
# ============================================================

ai_text = (
    response
    .choices[0]
    .message
    .content
    .strip()
)


# Remove markdown code fences if AI adds them

if ai_text.startswith(
    "```json"
):

    ai_text = ai_text[7:]


elif ai_text.startswith(
    "```"
):

    ai_text = ai_text[3:]


if ai_text.endswith(
    "```"
):

    ai_text = ai_text[:-3]


ai_text = ai_text.strip()


# ============================================================
# CONVERT AI RESPONSE TO JSON
# ============================================================

try:

    insights_data = json.loads(
        ai_text
    )


except json.JSONDecodeError as e:

    print(
        "\nERROR: AI response was not valid JSON."
    )

    print(
        "Raw AI response saved for inspection."
    )


    with open(
        "data/processed/ai_insights_raw.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            ai_text
        )


    raise RuntimeError(
        f"Could not convert AI response to JSON: {e}"
    )


# ============================================================
# VALIDATE AI OUTPUT
# ============================================================

if not isinstance(
    insights_data,
    list
):

    raise ValueError(
        "AI response must be a JSON array."
    )


if len(
    insights_data
) != 5:

    raise ValueError(
        f"Expected exactly 5 insights, "
        f"but received {len(insights_data)}."
    )


required_columns = [

    "Insight_Type",

    "Insight",

    "Recommendation"
]


for item in insights_data:

    for column in required_columns:

        if column not in item:

            raise ValueError(
                f"Missing required field: {column}"
            )


# ============================================================
# CREATE POWER BI INSIGHTS TABLE
# ============================================================

ai_insights_df = pd.DataFrame(

    insights_data,

    columns=required_columns
)


# ============================================================
# SAVE POWER BI CSV
# ============================================================

output_csv = (
    "data/processed/ai_insights.csv"
)


ai_insights_df.to_csv(

    output_csv,

    index=False,

    encoding="utf-8-sig"
)


print(
    "\nPower BI insights file saved to:"
)

print(
    output_csv
)


# ============================================================
# SAVE READABLE TEXT VERSION
# ============================================================

output_txt = (
    "data/processed/ai_insights.txt"
)


with open(

    output_txt,

    "w",

    encoding="utf-8"

) as file:

    for _, row in ai_insights_df.iterrows():

        file.write(
            f"INSIGHT TYPE: "
            f"{row['Insight_Type']}\n"
        )

        file.write(
            f"INSIGHT: "
            f"{row['Insight']}\n"
        )

        file.write(
            f"RECOMMENDATION: "
            f"{row['Recommendation']}\n"
        )

        file.write(
            "-" * 60 + "\n"
        )


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n")

print("=" * 60)

print(
    "AI GENERATED INSIGHTS"
)

print("=" * 60)


for _, row in ai_insights_df.iterrows():

    insight_type = str(
        row["Insight_Type"]
    )

    insight = str(
        row["Insight"]
    )

    recommendation = str(
        row["Recommendation"]
    )


    display_text = (

        f"\nINSIGHT TYPE: "
        f"{insight_type}\n"

        f"INSIGHT: "
        f"{insight}\n"

        f"RECOMMENDATION: "
        f"{recommendation}"
    )


    print(
        display_text
        .encode(
            "ascii",
            errors="replace"
        )
        .decode(
            "ascii"
        )
    )

    print(
        "-" * 60
    )


print(
    "\nAI analysis saved to:"
)

print(
    output_txt
)


print(
    "\n" + "=" * 60
)

print(
    "COMPLETED"
)

print(
    "=" * 60
)