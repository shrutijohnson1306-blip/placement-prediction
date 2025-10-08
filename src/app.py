import streamlit as st
import pandas as pd
import psycopg2
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os
import plotly.express as px  # ✅ NEW

# ================================
# Load database credentials
# ================================
load_dotenv()

DB_HOST = os.getenv("DATABASE_HOST")
DB_PORT = os.getenv("DATABASE_PORT")
DB_NAME = os.getenv("DATABASE_NAME")
DB_USER = os.getenv("DATABASE_USER")
DB_PASSWORD = os.getenv("DATABASE_PASSWORD")

# Create connection engine
engine = create_engine(
    f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ================================
# Streamlit app
# ================================
st.title("📊 Placement Prediction Dashboard")

# Load data from database
@st.cache_data
def load_data():
    query = "SELECT * FROM placement_predictions"
    return pd.read_sql(query, engine)

df = load_data()

# Show raw data
st.subheader("Dataset Preview")
st.dataframe(df.head())

# ================================
# Insights
# ================================
st.subheader("🔎 Insights")

total_students = len(df)
placed_students = df["predicted_status"].sum()
not_placed_students = total_students - placed_students

st.metric("Total Students", total_students)
st.metric("Placed Students", placed_students)
st.metric("Not Placed Students", not_placed_students)

# ================================
# Placement probability distribution
# ================================
st.subheader("📈 Placement Probability Distribution")

# ✅ Use Plotly for scroll + zoom
fig = px.bar(
    df,
    x=df.index,
    y="placement_probability",
    labels={"x": "Student Index", "placement_probability": "Placement Probability"},
    title="Placement Probability Distribution",
)

# Add scroll (range slider) + zoom
fig.update_xaxes(rangeslider_visible=True)
fig.update_layout(dragmode="zoom")

st.plotly_chart(fig, use_container_width=True)

