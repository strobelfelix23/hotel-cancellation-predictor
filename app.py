import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import joblib
from datetime import date, timedelta
import math
from groq import Groq
import os


# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Hotel Booking Cancellation Predictor",
    page_icon="🏨",
    layout="wide"
)


# --------------------------------------------------
# HTML helpers
# --------------------------------------------------
def safe_html(html: str):
    st.markdown(html, unsafe_allow_html=True)


def card_html(class_name: str, inner_html: str) -> str:
    return f"<div class='{class_name}'>{inner_html}</div>"


def summary_row(label: str, value: str) -> str:
    return (
        f"<div class='summary-row'>"
        f"<div class='summary-label'>{label}</div>"
        f"<div class='summary-value'>{value}</div>"
        f"</div>"
    )


# --------------------------------------------------
# Custom CSS
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background-image:
        linear-gradient(rgba(15, 23, 42, 0.42), rgba(15, 23, 42, 0.52)),
        url("https://images.unsplash.com/photo-1506905925346-21bda4d32df4?auto=format&fit=crop&w=2600&q=90");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* Page width */
.block-container {
    max-width: 90vw !important;
    padding-top: 1.1rem !important;
    padding-bottom: 2.2rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

/* Remove unwanted lines / borders */
hr {
    display: none !important;
}

[data-testid="stDecoration"] {
    display: none !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border: none !important;
}

div[data-testid="stElementContainer"] {
    border: none !important;
}

section.main > div {
    border: none !important;
}

html, body {
    overflow-x: hidden !important;
}

header[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0);
}

/* General text */
h1, h2, h3, h4 {
    color: #0f172a;
    font-weight: 900;
}

p, span, label {
    color: #1e293b;
}

/* Hero */
.hero-card {
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(18px);
    border: none !important;
    border-radius: 24px;
    padding: 34px 40px;
    box-shadow: 0 20px 48px rgba(15, 23, 42, 0.22);
    margin-bottom: 20px;
}

.hero-card h1 {
    font-size: 2.65rem;
    margin-bottom: 0.65rem;
    line-height: 1.15;
}

.hero-card p {
    font-size: 1.18rem;
    color: #334155;
    max-width: 1300px;
    margin-bottom: 0;
    line-height: 1.6;
}

/* Tabs */
div[data-baseweb="tab-list"] {
    border-bottom: none !important;
    gap: 0.5rem !important;
}

button[data-baseweb="tab"] {
    font-size: 1.18rem !important;
    font-weight: 900 !important;
    color: #0f172a !important;
    background-color: rgba(226, 232, 240, 0.95) !important;
    border-radius: 16px !important;
    margin-right: 12px !important;
    padding: 1.05rem 1.75rem !important;
    border: none !important;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.14) !important;
}

button[data-baseweb="tab"]:hover {
    background-color: rgba(241, 245, 249, 1) !important;
    color: #0f172a !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background-color: rgba(255, 255, 255, 1) !important;
    color: #0f172a !important;
    box-shadow: 0 12px 28px rgba(37, 99, 235, 0.25) !important;
    outline: 4px solid rgba(37, 99, 235, 0.22) !important;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #f1f5f9 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 13px !important;
    color: #0f172a !important;
    font-weight: 700 !important;
    min-height: 48px !important;
}

.stNumberInput input:disabled,
.stTextInput input:disabled {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    opacity: 1 !important;
    background-color: #f1f5f9 !important;
}

            
/* Dropdown menu */
div[data-baseweb="menu"] {
    background-color: #f8fafc !important;
    border-radius: 14px !important;
    border: 1px solid #cbd5e1 !important;
    box-shadow: 0 14px 30px rgba(15, 23, 42, 0.18) !important;
}

div[role="option"] {
    background-color: #f8fafc !important;
    color: #0f172a !important;
}

div[role="option"]:hover {
    background-color: #e2e8f0 !important;
}

label, .stSelectbox label, .stNumberInput label, .stDateInput label {
    color: #0f172a !important;
    font-weight: 800 !important;
    font-size: 1.02rem !important;
}

/* Expander cards: remove white outlines */
div[data-testid="stExpander"] {
    background-color: rgba(248, 250, 252, 0.97) !important;
    border: none !important;
    outline: none !important;
    border-radius: 18px !important;
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.10);
    margin-bottom: 1rem;
    overflow: hidden;
}

div[data-testid="stExpander"] details {
    background-color: rgba(248, 250, 252, 0.97) !important;
    border: none !important;
    outline: none !important;
}

div[data-testid="stExpander"] summary {
    background-color: #e2e8f0 !important;
    color: #0f172a !important;
    font-weight: 900 !important;
    font-size: 1.08rem !important;
    border-radius: 18px 18px 0 0 !important;
    padding: 1.15rem 1.25rem !important;
    min-height: 60px !important;
    border: none !important;
    outline: none !important;
}

div[data-testid="stExpander"] summary:hover {
    background-color: #dbe4ee !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
button[kind="primary"] {
    width: auto;
    min-width: 280px;
    min-height: 56px;
    background: linear-gradient(90deg, #f59e0b 0%, #ea580c 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 1.05rem 1.45rem !important;
    font-weight: 950 !important;
    font-size: 1.15rem !important;
    box-shadow: 0 10px 22px rgba(234, 88, 12, 0.28);
}

.stButton > button:hover,
.stDownloadButton > button:hover,
button[kind="primary"]:hover {
    background: linear-gradient(90deg, #ea580c 0%, #c2410c 100%) !important;
    color: white !important;
}

/* Cards */
.clean-panel {
    background: rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(18px);
    border: none !important;
    border-radius: 26px;
    padding: 38px 40px;
    box-shadow: 0 20px 48px rgba(15, 23, 42, 0.22);
    margin-bottom: 22px;
}

.clean-panel h2 {
    font-size: 2.25rem;
    margin-bottom: 0.55rem;
}

.clean-panel p {
    font-size: 1.14rem;
    line-height: 1.55;
}

.result-card {
    background: rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(18px);
    border: none !important;
    border-radius: 26px;
    padding: 38px 40px;
    box-shadow: 0 20px 48px rgba(15, 23, 42, 0.22);
    margin-bottom: 22px;
}

.result-card h2 {
    font-size: 2.25rem;
    margin-bottom: 0.55rem;
}

.result-card h3 {
    font-size: 1.58rem;
}

.result-card p { 
    font-size: 1.14rem;
    line-height: 1.55;
}
.result-card * {
    color: #1e293b !important;
}
            
.placeholder-card {
    background: #f8fafc;
    border: none !important;
    border-radius: 20px;
    padding: 36px;
    text-align: center;
}

.small-muted {
    color: #64748b;
    font-size: 1.08rem;
}

.risk-badge {
    display: inline-block;
    padding: 10px 18px;
    border-radius: 999px;
    font-weight: 900;
    font-size: 1.06rem;
}

.summary-row {
    display: flex;
    justify-content: space-between;
    gap: 22px;
    border-bottom: 1px solid #e2e8f0;
    padding: 11px 0;
    font-size: 1.05rem;
}

.summary-label {
    color: #64748b;
    font-weight: 800;
}

.summary-value {
    color: #0f172a;
    font-weight: 900;
    text-align: right;
}

.date-summary-box {
    background-color: #f8fafc;
    border: none !important;
    border-radius: 14px;
    padding: 16px;
    margin-top: 8px;
    margin-bottom: 8px;
    box-shadow: inset 0 0 0 1px rgba(203, 213, 225, 0.65);
}

div[data-testid="stDataFrame"] {
    border-radius: 14px;
    border: 1px solid #dce5ef;
    overflow: hidden;
}

div[data-testid="stAlert"] {
    border-radius: 14px;
}
            
/* Dropdown menu: keep it bright */
div[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: #f8fafc !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 14px !important;
    box-shadow: 0 14px 30px rgba(15, 23, 42, 0.18) !important;
}

div[role="option"],
li[role="option"] {
    background-color: #f8fafc !important;
    color: #0f172a !important;
}

div[role="option"] *,
li[role="option"] * {
    color: #0f172a !important;
}

div[role="option"]:hover,
li[role="option"]:hover {
    background-color: #e2e8f0 !important;
}

/* Tooltip icon only */
[data-testid="stTooltipHoverTarget"] {
    color: #0f172a !important;
}

[data-testid="stTooltipHoverTarget"] svg {
    color: #0f172a !important;
    stroke: #0f172a !important;
}

/* Tooltip popup only */
div[data-baseweb="tooltip"],
div[role="tooltip"] {
    background-color: #97bfe8 !important;
    color: #000000 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 12px !important;
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.18) !important;
}
/* Tooltip text*/
div[data-baseweb="tooltip"],
div[role="tooltip"] * {
    background-color: #97bfe8 !important;
    color: #000000 !important;
    font-weight: 800 !important;
}

/* Batch Prediction file uploader */
div[data-testid="stFileUploader"] section {
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 16px !important;
}

div[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 16px !important;
}

div[data-testid="stFileUploaderDropzone"] > div {
    background-color: #ffffff !important;
}

div[data-testid="stFileUploaderDropzone"] * {
    color: #0f172a !important;
    font-weight: 800 !important;
}         

/* Upload button inside file uploader */
div[data-testid="stFileUploaderDropzone"] button {
    background-color: #e5e7eb !important;
    color: #e5e7eb !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
    font-weight: 900 !important;
    box-shadow: none !important;
}

/* Upload button text and icon */
div[data-testid="stFileUploaderDropzone"] button *,
div[data-testid="stFileUploaderDropzone"] button svg,
div[data-testid="stFileUploaderDropzone"] button path {
    color: #000000 !important;
    fill: #e5e7eb !important;
    stroke: #e5e7eb !important;
    font-weight: 900 !important;
}

/* Upload button hover */
div[data-testid="stFileUploaderDropzone"] button:hover {
    background-color: #d1d5db !important;
    color: #ffffff !important;
}

/* FORCE file uploader button style */
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"],
[data-testid="stFileUploaderDropzone"] button {
    background: #e5e7eb !important;
    background-color: #e5e7eb !important;
    color: #000000 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
    box-shadow: none !important;
    font-weight: 900 !important;
}

[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] *,
[data-testid="stFileUploaderDropzone"] button *,
[data-testid="stFileUploaderDropzone"] svg,
[data-testid="stFileUploaderDropzone"] path {
    color: #000000 !important;
    fill: #000000 !important;
    stroke: #000000 !important;
    font-weight: 900 !important;
}

[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"]:hover,
[data-testid="stFileUploaderDropzone"] button:hover {
    background: #d1d5db !important;
    background-color: #d1d5db !important;
    color: #000000 !important;}

/* Make Streamlit subheaders and metrics readable on Batch Prediction */
[data-testid="stMetric"],
[data-testid="stMetric"] *,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: #ffffff !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] *,
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: #ffffff !important;
    font-weight: 900 !important;
}

.batch-heading {
    color: #ffffff !important;
    font-weight: 950 !important;
    font-size: 2rem !important;
    margin-top: 22px !important;
    margin-bottom: 16px !important;
}
            
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Load model
# --------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("hotel_cancellation_random_forest_model.pkl")
    model_columns = joblib.load("model_columns.pkl")
    return model, model_columns


model, model_columns = load_model()

@st.cache_resource
def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY"))
    return Groq(api_key=api_key)
groq_client = get_groq_client()


# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def prepare_input_data(input_df: pd.DataFrame, model_columns: list) -> pd.DataFrame:
    df = input_df.copy()

    if "agent" in df.columns:
        df["has_agent"] = df["agent"].notna().astype(int)
        df = df.drop(columns=["agent"], errors="ignore")
    elif "has_agent" not in df.columns:
        df["has_agent"] = 0

    if "company" in df.columns:
        df["has_company"] = df["company"].notna().astype(int)
        df = df.drop(columns=["company"], errors="ignore")
    elif "has_company" not in df.columns:
        df["has_company"] = 0

    df = df.drop(
        columns=[
            "is_canceled",
            "country",
            "reservation_status",
            "reservation_status_date",
            "assigned_room_type",
            "reserved_room_type"            
        ],
        errors="ignore"
    )

    if "stays_in_weekend_nights" in df.columns and "stays_in_week_nights" in df.columns:
        df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

    if "adults" in df.columns and "children" in df.columns and "babies" in df.columns:
        df["total_guests"] = df["adults"] + df["children"] + df["babies"]

    if "total_of_special_requests" in df.columns:
        df["has_special_requests"] = (df["total_of_special_requests"] > 0).astype(int)

    df_encoded = pd.get_dummies(df, drop_first=False)

    bool_cols = df_encoded.select_dtypes(include=["bool"]).columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

    df_encoded = df_encoded.reindex(columns=model_columns, fill_value=0)

    return df_encoded


def count_weekend_and_week_nights(check_in: date, check_out: date):
    weekend_nights = 0
    week_nights = 0
    current_date = check_in

    while current_date < check_out:
        if current_date.weekday() in [5, 6]:
            weekend_nights += 1
        else:
            week_nights += 1
        current_date += timedelta(days=1)

    return weekend_nights, week_nights


def get_risk_level(probability: float) -> str:
    if probability < 0.33:
        return "Low Risk"
    elif probability < 0.66:
        return "Medium Risk"
    else:
        return "High Risk"


def get_risk_color(probability: float) -> str:
    if probability < 0.33:
        return "#16a34a"
    elif probability < 0.66:
        return "#f59e0b"
    else:
        return "#dc2626"


def get_recommendation(probability: float) -> str:
    if probability < 0.33:
        return "No immediate action required. Standard booking process is sufficient."
    elif probability < 0.66:
        return "Send a confirmation reminder before arrival and monitor the booking."
    else:
        return "High-risk booking. Consider requesting confirmation, deposit, or planning an overbooking buffer."
    
def get_booking_drivers(
    lead_time,
    deposit_type,
    market_segment,
    distribution_channel,
    previous_cancellations,
    total_of_special_requests,
    booking_changes,
    adr,
    customer_type,
    is_repeated_guest
):
    drivers = []

    if lead_time > 90:
        drivers.append(f"Lead time is {lead_time} days, which means the booking was made relatively early.")

    if deposit_type == "No Deposit":
        drivers.append("No deposit was made, which can reduce the guest's financial commitment.")
    elif deposit_type == "Non Refund":
        drivers.append("The booking has a non-refundable deposit, which can reduce cancellation risk.")

    if market_segment in ["Online TA", "Offline TA/TO"]:
        drivers.append(f"The booking came through {market_segment}, which may behave differently from direct bookings.")

    if distribution_channel in ["TA/TO", "GDS"]:
        drivers.append(f"The distribution channel is {distribution_channel}, meaning the booking did not come directly through the hotel.")

    if previous_cancellations > 0:
        drivers.append(f"The guest has {previous_cancellations} previous cancellation(s).")

    if total_of_special_requests == 0:
        drivers.append("There are no special requests, which may indicate lower booking commitment.")
    elif total_of_special_requests >= 2:
        drivers.append(f"The booking has {total_of_special_requests} special requests, which may indicate higher commitment.")

    if booking_changes > 0:
        drivers.append(f"The booking has already been changed {booking_changes} time(s).")

    if adr > 200:
        drivers.append(f"The ADR is high at {adr:.2f}, so the booking has high revenue relevance.")

    if customer_type in ["Transient", "Transient-Party"]:
        drivers.append(f"The customer type is {customer_type}, which can be more flexible than contract or group bookings.")

    if is_repeated_guest == 1:
        drivers.append("The guest is a repeated guest, which may indicate stronger customer relationship.")

    if not drivers:
        drivers.append("No strong individual booking-specific risk driver was detected.")

    return drivers

def generate_ai_explanation(input_data, probability, risk_level, prediction_text, recommendation,top_drivers):
    booking = input_data.to_dict(orient="records")[0]

    prompt = f"""
    You are an AI assistant for a hotel booking cancellation prediction app.

    Explain the prediction result in simple business English for a hotel manager.

    Booking data:
    {booking}

    Booking-specific risk and commitment factors:
    {top_drivers}

    Use these booking-specific factors to explain why the booking may have this cancellation probability.
    Do not give generic advice. Give recommendations based on the strongest drivers.
    Model result:
    - Cancellation probability: {probability * 100:.2f}%
    - Risk level: {risk_level}
    - Prediction: {prediction_text}
    - Recommended action: {recommendation}

    Your response must follow exactly this structure:

    1. Prediction Interpretation
    Briefly explain the cancellation probability and risk level.

    2. Main Risk Drivers
    List the most important model drivers from the provided top drivers.
    Explain how each driver may influence the cancellation risk.

    3. Business Impact
    Explain what this risk means for the hotel in terms of occupancy, revenue, or planning.

    4. Recommended Actions
    Give concrete actions linked to the identified risk drivers.
    Every recommendation must be justified by at least one booking characteristic.

    Avoid generic advice such as only "monitor the booking".
    
    Do not claim causal certainty. Keep it concise.
    """

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=1000
    )

    return response.choices[0].message.content

    
def arc_path(cx, cy, r, start_deg, end_deg):
    start_rad = math.radians(start_deg)
    end_rad = math.radians(end_deg)

    x1 = cx + r * math.cos(start_rad)
    y1 = cy + r * math.sin(start_rad)
    x2 = cx + r * math.cos(end_rad)
    y2 = cy + r * math.sin(end_rad)

    large_arc = 1 if abs(end_deg - start_deg) > 180 else 0

    return f"M {x1:.2f} {y1:.2f} A {r} {r} 0 {large_arc} 1 {x2:.2f} {y2:.2f}"


def render_gauge_component(probability: float):
    pct = max(0, min(100, probability * 100))

    cx = 305
    cy = 265
    r = 210

    green_path = arc_path(cx, cy, r, 180, 240)
    yellow_path = arc_path(cx, cy, r, 240, 300)
    red_path = arc_path(cx, cy, r, 300, 360)

    needle_angle = math.radians(180 + (pct / 100) * 180)
    needle_length = 178
    x2 = cx + needle_length * math.cos(needle_angle)
    y2 = cy + needle_length * math.sin(needle_angle)

    risk_color = get_risk_color(probability)

    gauge_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            html, body {{
                margin: 0;
                padding: 0;
                background: transparent;
                overflow: hidden;
                font-family: Arial, sans-serif;
            }}
            .gauge-card {{
                background: rgba(255,255,255,0.95);
                border-radius: 26px;
                padding: 28px 20px 18px 20px;
                box-sizing: border-box;
                width: 100%;
                height: 100%;
                display: flex;
                align-items: center;
                justify-content: center;
            }}
        </style>
    </head>
    <body>
        <div class="gauge-card">
            <svg width="610" height="350" viewBox="0 0 610 350" xmlns="http://www.w3.org/2000/svg">

                <!-- Gauge arcs -->
                <path d="{green_path}" fill="none" stroke="#16a34a" stroke-width="38" stroke-linecap="butt"/>
                <path d="{yellow_path}" fill="none" stroke="#f59e0b" stroke-width="38" stroke-linecap="butt"/>
                <path d="{red_path}" fill="none" stroke="#dc2626" stroke-width="38" stroke-linecap="butt"/>

                <!-- Segment labels above the colored bar -->
                <text x="105" y="86" text-anchor="middle" fill="#16a34a" font-size="18" font-weight="950">LOW</text>
                <text x="305" y="30" text-anchor="middle" fill="#f59e0b" font-size="18" font-weight="950">MEDIUM</text>
                <text x="505" y="86" text-anchor="middle" fill="#dc2626" font-size="18" font-weight="950">HIGH</text>

                <!-- Inner white area -->
                <circle cx="{cx}" cy="{cy}" r="128" fill="rgba(255,255,255,0.96)" />

                <!-- Needle -->
                <line x1="{cx}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}"
                      stroke="#111827" stroke-width="11" stroke-linecap="round"/>
                <circle cx="{cx}" cy="{cy}" r="20" fill="#111827"/>
                <circle cx="{cx}" cy="{cy}" r="8" fill="#f8fafc"/>

                <!-- Percentage display -->
                <rect x="225" y="282" width="160" height="50" rx="18" fill="#f8fafc" stroke="#cbd5e1"/>
                <text x="305" y="315" text-anchor="middle"
                      fill="{risk_color}" font-size="29" font-weight="950">{pct:.1f}%</text>

                <!-- Only min and max scale labels -->
                <text x="95" y="300" text-anchor="middle" fill="#0f172a" font-size="18" font-weight="950">0%</text>
                <text x="515" y="300" text-anchor="middle" fill="#0f172a" font-size="18" font-weight="950">100%</text>

            </svg>
        </div>
    </body>
    </html>
    """

    components.html(gauge_html, height=410, scrolling=False)
# --------------------------------------------------
# Option dictionaries
# --------------------------------------------------
hotel_options = {
    "City Hotel": "City Hotel – Urban/business-oriented hotel",
    "Resort Hotel": "Resort Hotel – Leisure/vacation-oriented hotel"
}

meal_options = {
    "BB": "BB – Bed & Breakfast",
    "HB": "HB – Half Board",
    "FB": "FB – Full Board",
    "SC": "SC – Self Catering",
    "Undefined": "Undefined – No meal information"
}

market_segment_options = {
    "Direct": "Direct – Booking made directly with the hotel",
    "Corporate": "Corporate – Business/company booking",
    "Online TA": "Online TA – Online travel agency",
    "Offline TA/TO": "Offline TA/TO – Offline travel agency or tour operator",
    "Complementary": "Complementary – Free or complimentary stay",
    "Groups": "Groups – Group booking",
    "Aviation": "Aviation – Airline-related booking"
}

distribution_channel_options = {
    "Direct": "Direct – Direct hotel distribution",
    "Corporate": "Corporate – Corporate distribution channel",
    "TA/TO": "TA/TO – Travel agent or tour operator",
    "GDS": "GDS – Global Distribution System"
}



deposit_type_options = {
    "No Deposit": "No Deposit – No deposit was made",
    "Non Refund": "Non Refund – Non-refundable deposit/payment",
    "Refundable": "Refundable – Refundable deposit/payment"
}

customer_type_options = {
    "Transient": "Transient – Individual booking, not part of a group or contract",
    "Transient-Party": "Transient-Party – Individual booking linked to a party/group",
    "Contract": "Contract – Booking linked to a contract",
    "Group": "Group – Group booking"
}


# --------------------------------------------------
# Hero section
# --------------------------------------------------
safe_html(
    card_html(
        "hero-card",
        "<h1>Hotel Booking Cancellation Predictor</h1>"
        "<p>Predict whether a hotel booking is likely to be canceled. "
        "The system uses a supervised machine learning model trained on historical hotel booking data "
        "and provides a cancellation probability, a risk level, and a recommended business action.</p>"
    )
)


# --------------------------------------------------
# Tabs
# --------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "Predict",
    "Batch Prediction",
    "About the Model"
])


# --------------------------------------------------
# Tab 1: Single prediction
# --------------------------------------------------
with tab1:
    left_col, right_col = st.columns([1.30, 1.10], gap="large")

    with left_col:
        safe_html(
            card_html(
                "clean-panel",
                "<h2>Booking Input</h2>"
                "<p class='small-muted'>Enter the booking characteristics below.</p>"
            )
        )

        with st.expander("🗓 1. Stay Details", expanded=True):
            hotel = st.selectbox(
                "Hotel Type",
                options=list(hotel_options.keys()),
                format_func=lambda x: hotel_options[x]
            )

            date_range = st.date_input(
                "Check-in and Check-out",
                value=(date(2026, 5, 24), date(2026, 5, 29)),
                min_value=date(2015, 1, 1),
                max_value=date(2026, 12, 31),
                help="Select check-in and check-out date. The model uses the check-in date as the arrival date."
            )

            if isinstance(date_range, tuple) and len(date_range) == 2:
                check_in_date, check_out_date = date_range
            else:
                check_in_date, check_out_date = date(2026, 5, 24), date(2026, 5, 29)

            if check_out_date <= check_in_date:
                st.error("Check-out date must be after check-in date.")

            stays_in_weekend_nights, stays_in_week_nights = count_weekend_and_week_nights(
                check_in_date,
                check_out_date
            )

            total_nights = stays_in_weekend_nights + stays_in_week_nights

            arrival_date_year = check_in_date.year
            arrival_date_month = check_in_date.strftime("%B")
            arrival_date_week_number = check_in_date.isocalendar().week
            arrival_date_day_of_month = check_in_date.day

            safe_html(
                "<div class='date-summary-box'>"
                f"<strong>{check_in_date.strftime('%a, %b %d, %Y')}</strong>"
                "&nbsp;→&nbsp;"
                f"<strong>{check_out_date.strftime('%a, %b %d, %Y')}</strong><br>"
                f"<span style='color:#64748b;'>{total_nights} nights: "
                f"{stays_in_weekend_nights} weekend nights, {stays_in_week_nights} week nights</span>"
                "</div>"
            )

            booking_date = st.date_input(
                "Booking Date",
                value=check_in_date - timedelta(days=45),
                min_value=date(2014, 1, 1),
                max_value=check_in_date,
                help="Date on which the hotel booking was made."
            )

            lead_time = (check_in_date - booking_date).days

            lead_time_display = st.text_input(
                "Lead Time in Days",
                value=f"{lead_time}",
                disabled=True,
                help="Number of days between booking date and check-in date."
            )

        with st.expander("👥 2. Guest Details", expanded=False):
            g1, g2, g3 = st.columns(3)

            with g1:
                adults = st.number_input("Adults", min_value=0, max_value=10, value=2)
            with g2:
                children = st.number_input("Children", min_value=0, max_value=10, value=0)
            with g3:
                babies = st.number_input("Babies", min_value=0, max_value=10, value=0)

            is_repeated_guest = st.selectbox(
                "Repeated Guest",
                [0, 1],
                format_func=lambda x: "Yes – Guest has booked before" if x == 1 else "No – First-time or non-repeated guest"
            )

        with st.expander("💳 3. Commercial Details", expanded=False):
            meal = st.selectbox(
                "Meal",
                options=list(meal_options.keys()),
                format_func=lambda x: meal_options[x]
            )

            market_segment = st.selectbox(
                "Market Segment",
                options=list(market_segment_options.keys()),
                format_func=lambda x: market_segment_options[x]
            )

            distribution_channel = st.selectbox(
                "Distribution Channel",
                options=list(distribution_channel_options.keys()),
                format_func=lambda x: distribution_channel_options[x]
            )


            deposit_type = st.selectbox(
                "Deposit Type",
                options=list(deposit_type_options.keys()),
                format_func=lambda x: deposit_type_options[x]
            )

            customer_type = st.selectbox(
                "Customer Type",
                options=list(customer_type_options.keys()),
                format_func=lambda x: customer_type_options[x]
            )

            adr = st.number_input(
                "ADR - Average Daily Rate",
                min_value=0.0,
                max_value=1000.0,
                value=120.0,
                help="Average daily rate of the booking (for all guests together)."
            )

        with st.expander("📌 4. Booking History and Requests", expanded=False):
            previous_cancellations = st.number_input("Previous Cancellations", min_value=0, max_value=30, value=0)
            previous_bookings_not_canceled = st.number_input("Previous Bookings Not Canceled", min_value=0, max_value=100, value=0)
            booking_changes = st.number_input("Booking Changes", min_value=0, max_value=30, value=0)
            days_in_waiting_list = st.number_input("Days in Waiting List", min_value=0, max_value=400, value=0)
            required_car_parking_spaces = st.number_input("Required Car Parking Spaces", min_value=0, max_value=10, value=0)
            total_of_special_requests = st.number_input("Total Special Requests", min_value=0, max_value=10, value=1)

            has_agent = st.selectbox(
                "Booked Through Agent",
                [0, 1],
                format_func=lambda x: "Yes – Booking made through an agent" if x == 1 else "No – No agent involved"
            )

            has_company = st.selectbox(
                "Company Booking",
                [0, 1],
                format_func=lambda x: "Yes – Booking linked to a company" if x == 1 else "No – No company involved"
            )

        submitted = st.button("Predict Cancellation Risk", type="primary")

    input_data = pd.DataFrame([{
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_year": arrival_date_year,
        "arrival_date_month": arrival_date_month,
        "arrival_date_week_number": arrival_date_week_number,
        "arrival_date_day_of_month": arrival_date_day_of_month,
        "stays_in_weekend_nights": stays_in_weekend_nights,
        "stays_in_week_nights": stays_in_week_nights,
        "adults": adults,
        "children": children,
        "babies": babies,
        "meal": meal,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": is_repeated_guest,
        "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled": previous_bookings_not_canceled,
        "booking_changes": booking_changes,
        "deposit_type": deposit_type,
        "days_in_waiting_list": days_in_waiting_list,
        "customer_type": customer_type,
        "adr": adr,
        "required_car_parking_spaces": required_car_parking_spaces,
        "total_of_special_requests": total_of_special_requests,
        "has_agent": has_agent,
        "has_company": has_company
    }])

    with right_col:
        if submitted or st.session_state.get("prediction_done", False):
            if submitted:

                st.session_state["ai_explanation"] = None
                prepared_input = prepare_input_data(input_data, model_columns)

                prediction = model.predict(prepared_input)[0]
                probability = model.predict_proba(prepared_input)[:, 1][0]
                top_drivers = get_booking_drivers(
                    lead_time=lead_time,
                    deposit_type=deposit_type,
                    market_segment=market_segment,
                    distribution_channel=distribution_channel,
                    previous_cancellations=previous_cancellations,
                    total_of_special_requests=total_of_special_requests,
                    booking_changes=booking_changes,
                    adr=adr,
                    customer_type=customer_type,
                    is_repeated_guest=is_repeated_guest
                    )

                st.session_state["top_drivers"] = top_drivers


                risk_level = get_risk_level(probability)
                risk_color = get_risk_color(probability)
                recommendation = get_recommendation(probability)
                prediction_text = "Canceled" if prediction == 1 else "Not Canceled"

                st.session_state["prediction_done"] = True
                st.session_state["probability"] = probability
                st.session_state["risk_level"] = risk_level
                st.session_state["risk_color"] = risk_color
                st.session_state["recommendation"] = recommendation
                st.session_state["prediction_text"] = prediction_text
                st.session_state["input_data"] = input_data
            
            else: 
                probability = st.session_state.get("probability")
                risk_level = st.session_state.get("risk_level")
                risk_color = st.session_state.get("risk_color")
                recommendation = st.session_state.get("recommendation")
                prediction_text = st.session_state.get("prediction_text")
                input_data = st.session_state.get("input_data")
                top_drivers = st.session_state.get("top_drivers")
            
            safe_html(
                card_html(
                    "result-card",
                    "<h2>Prediction Result</h2>"
                    "<p class='small-muted'>The model has analyzed the booking information.</p>"
                )
            )

            render_gauge_component(probability)

            result_inner = (
                "<div style='text-align:center;margin-bottom:18px;'>"
                "<div style='background-color:#f8fafc;border:1px solid #cbd5e1;border-radius:18px;"
                "padding:14px 18px;display:inline-block;box-shadow:0 8px 22px rgba(15,23,42,0.08);'>"
                "<div style='font-size:0.96rem;color:#64748b;font-weight:800;'>Exact cancellation probability</div>"
                f"<div style='font-size:2.55rem;color:{risk_color};font-weight:950;line-height:1.1;'>{probability * 100:.2f}%</div>"
                "</div></div>"
                "<div style='text-align:center;'>"
                f"<span class='risk-badge' style='background-color:{risk_color}22;color:{risk_color};'>{risk_level}</span>"
                "</div>"
                f"<div style='margin-top:18px;color:#334155;font-size:1.1rem;text-align:center;'>Prediction: <strong>{prediction_text}</strong></div>"
            )

            safe_html(card_html("result-card", result_inner))

            if st.session_state.get("ai_explanation"):
                recommendation_title = "AI Recommendation"
                recommendation_text = st.session_state["ai_explanation"]
            else:
                recommendation_title = "Recommended Action"
                recommendation_text = recommendation

            safe_html(
                card_html(
                    "result-card",
                    f"<h3>{recommendation_title}</h3><p style='font-size:1.08rem;color:#334155;'>{recommendation_text}</p>"
                )
            )

            if st.button("Generate AI Recommendation"):

                with st.spinner("Generating AI recommendation..."):

                    explanation = generate_ai_explanation(
                        input_data=input_data,
                        probability=probability,
                        risk_level=risk_level,
                        prediction_text=prediction_text,
                        recommendation=recommendation,
                        top_drivers=top_drivers
                    )

                    st.session_state["ai_explanation"] = explanation

                st.rerun()
        else:
            placeholder_inner = (
                "<h2>Prediction Result</h2>"
                "<p class='small-muted'>Fill in the booking details on the left and click <strong>Predict Cancellation Risk</strong>.</p>"
                "<div class='placeholder-card'>"
                "<div style='font-size:3rem;'>🏔️</div>"
                "<h3 style='margin-top:8px;'>No prediction yet</h3>"
                "<p style='color:#64748b;'>The risk gauge and recommendation will appear here.</p>"
                "</div>"
            )

            safe_html(card_html("result-card", placeholder_inner))

        live_summary_inner = (
            "<h3>Current Booking Summary</h3>"
            + summary_row("Hotel", hotel)
            + summary_row("Stay", f"{check_in_date.strftime('%Y-%m-%d')} to {check_out_date.strftime('%Y-%m-%d')}")
            + summary_row("Nights", f"{total_nights} total")
            + summary_row("Guests", f"{adults} adults, {children} children, {babies} babies")
            + summary_row("Meal", meal_options[meal])
            + summary_row("Market Segment", market_segment_options[market_segment])
            + summary_row("Deposit Type", deposit_type_options[deposit_type])
            + summary_row("Customer Type", customer_type_options[customer_type])
            + summary_row("ADR", f"{adr:.2f}")
        )

        safe_html(card_html("result-card", live_summary_inner))


# --------------------------------------------------
# Tab 2: Batch prediction
# --------------------------------------------------
with tab2:
    safe_html(
        card_html(
            "clean-panel",
            "<h2>Batch Prediction</h2>"
            "<p class='small-muted'>Upload a CSV file with hotel booking data. The app will return a cancellation prediction for each booking.</p>"
        )
    )

    st.markdown(
    "<div style='color:#ffffff;font-weight:900;font-size:1.15rem;margin-bottom:8px;'>Upload CSV file</div>",
    unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "",
        type=["csv"],
        label_visibility="collapsed"
    )
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)

        st.markdown(
            "<div class='batch-heading'>Uploaded Data Preview</div>",
            unsafe_allow_html=True
        )
        st.dataframe(batch_df.head(), use_container_width=True)

        if st.button("Run Batch Prediction"):
            prepared_batch = prepare_input_data(batch_df, model_columns)

            batch_predictions = model.predict(prepared_batch)
            batch_probabilities = model.predict_proba(prepared_batch)[:, 1]

            results_df = batch_df.copy()
            results_df["predicted_cancellation"] = batch_predictions
            results_df["cancellation_probability"] = batch_probabilities
            results_df["risk_level"] = results_df["cancellation_probability"].apply(get_risk_level)

            st.markdown(
                "<div class='batch-heading'>Prediction Results</div>",
                unsafe_allow_html=True
            )
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Total Bookings", len(results_df))
            with m2:
                st.metric("High Risk Bookings", int((results_df["risk_level"] == "High Risk").sum()))
            with m3:
                st.metric(
                    "Average Cancellation Probability",
                    f"{results_df['cancellation_probability'].mean() * 100:.1f}%"
                )

            st.dataframe(results_df, use_container_width=True)

            csv_result = results_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Results as CSV",
                data=csv_result,
                file_name="hotel_cancellation_predictions.csv",
                mime="text/csv"
            )


# --------------------------------------------------
# Tab 3: About the model
# --------------------------------------------------
with tab3:
    safe_html(
        card_html(
            "clean-panel",
            "<h2>About the Model</h2>"
            "<p>This application uses a supervised machine learning classification model to predict whether a hotel booking is likely to be canceled.</p>"
            "<p><strong>Target variable:</strong> is_canceled<br>"
            "<strong>Prediction task:</strong> Binary classification<br>"
            "<strong>Model:</strong> Random Forest Classifier<br>"
            "<strong>Output:</strong> Cancellation probability, risk level, and recommended business action.</p>"
        )
    )

    safe_html(
    """
    <div style="
        background-color:#facc15;
        color:#0f172a;
        border-radius:14px;
        padding:18px 22px;
        font-size:1.08rem;
        font-weight:700;
        margin-bottom:22px;
        box-shadow:0 10px 24px rgba(15,23,42,0.12);
    ">
        The model was trained on historical hotel booking data. Predictions for later periods should be interpreted as estimates based on historical patterns. This tool is a decision-support prototype and should not be used as the sole basis for real hotel revenue management decisions.
    </div>
    """
    )

    safe_html(
        card_html(
            "clean-panel",
            "<h3>Model Features</h3>"
            "<p>The application automatically transforms user input into the same feature structure used during model training. "
            "Categorical variables are one-hot encoded and then aligned with the saved training columns.</p>"
        )
    )