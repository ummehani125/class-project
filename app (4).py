import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(page_title="Food Delivery Dashboard", layout="wide")

st.title("🚴 Food Delivery Performance Dashboard")
st.markdown("This interactive app analyzes food delivery parameters across different cities, time slots, and order values.")

# --- 1. Load and Clean Data ---
@st.cache_data
def load_data():
    # Default path or local path
    path = 'fd.csv' if os.path.exists('fd.csv') else '/content/fd.csv'
    if not os.path.exists(path):
        # Dummy data creation for local testing if file is missing
        return pd.DataFrame({
            'Order_ID': range(1001, 1101),
            'City': np.random.choice(['Karachi', 'Lahore', 'Islamabad'], 100),
            'Time_Slot': np.random.choice(['Lunch', 'Dinner', 'Late Night'], 100),
            'Delivery_Min': np.random.randint(15, 75, 100),
            'Order_Amount': np.random.randint(500, 3500, 100),
            'Status': np.random.choice(['Delivered', 'Cancelled'], 100, p=[0.85, 0.15])
        })
    
    data = pd.read_csv(path)
    data = data.drop_duplicates()
    for col in ["City", "Time_Slot", "Status"]:
        data[col] = data[col].astype(str).str.strip().str.title()
    
    for col in ["Delivery_Min", "Order_Amount"]:
        data[col] = data[col].fillna(data[col].median())
        q1, q3 = data[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        data = data[data[col].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]
    
    return data.reset_index(drop=True)

try:
    df = load_data()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# --- Sidebar Filters ---
st.sidebar.header("Filters")
city_filter = st.sidebar.multiselect("Select City", options=df["City"].unique(), default=df["City"].unique())
time_filter = st.sidebar.multiselect("Select Time Slot", options=df["Time_Slot"].unique(), default=df["Time_Slot"].unique())
status_filter = st.sidebar.multiselect("Select Status", options=df["Status"].unique(), default=df["Status"].unique())

filtered_df = df[
    (df["City"].isin(city_filter)) &
    (df["Time_Slot"].isin(time_filter)) &
    (df["Status"].isin(status_filter))
]

# --- Key Metrics ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Orders", len(filtered_df))
with col2:
    st.metric("Avg Delivery Time", f"{filtered_df['Delivery_Min'].mean():.1f} min")
with col3:
    st.metric("Avg Order Amount", f"Rs. {filtered_df['Order_Amount'].mean():.1f}")
with col4:
    delivery_rate = (filtered_df["Status"] == "Delivered").sum() / len(filtered_df) * 100 if len(filtered_df) > 0 else 0
    st.metric("Delivery Success Rate", f"{delivery_rate:.1f}%")

st.markdown("---")

# --- Row 1: Key Performance Indicators ---
layout_col1, layout_col2 = st.columns(2)

with layout_col1:
    st.subheader("Average Delivery Time by City")
    fig1 = px.bar(filtered_df.groupby("City")["Delivery_Min"].mean().reset_index(), 
                  x="City", y="Delivery_Min", color="City",
                  labels={'Delivery_Min': 'Avg Delivery (Min)'},
                  color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig1, use_container_width=True)

with layout_col2:
    st.subheader("Average Delivery Time by Time Slot")
    fig2 = px.bar(filtered_df.groupby("Time_Slot")["Delivery_Min"].mean().reset_index(), 
                  x="Time_Slot", y="Delivery_Min", color="Time_Slot",
                  labels={'Delivery_Min': 'Avg Delivery (Min)'},
                  color_discrete_sequence=px.colors.qualitative.Set1)
    st.plotly_chart(fig2, use_container_width=True)

# --- Row 2: Amounts & Status ---
layout_col3, layout_col4 = st.columns(2)

with layout_col3:
    st.subheader("Average Order Amount by City")
    fig3 = px.bar(filtered_df.groupby("City")["Order_Amount"].mean().reset_index(), 
                  x="City", y="Order_Amount", color="City",
                  labels={'Order_Amount': 'Avg Amount (Rs)'},
                  color_discrete_sequence=px.colors.qualitative.Pastel)
    st.plotly_chart(fig3, use_container_width=True)

with layout_col4:
    st.subheader("Delivered vs Cancelled Ratio")
    status_counts = filtered_df["Status"].value_counts().reset_index()
    fig4 = px.pie(status_counts, names="Status", values="count", 
                  color_discrete_sequence=["#4CAF50", "#F44336"])
    st.plotly_chart(fig4, use_container_width=True)

# --- Row 3: Distributions ---
layout_col5, layout_col6 = st.columns(2)

with layout_col5:
    st.subheader("Delivery Time Distribution")
    fig5 = px.histogram(filtered_df, x="Delivery_Min", nbins=15, kde=True,
                        color_discrete_sequence=["teal"])
    st.plotly_chart(fig5, use_container_width=True)

with layout_col6:
    st.subheader("Order Amount Distribution")
    fig6 = px.histogram(filtered_df, x="Order_Amount", nbins=15, kde=True,
                        color_discrete_sequence=["orange"])
    st.plotly_chart(fig6, use_container_width=True)

# --- Row 4: Scatter Plot & Boxplot ---
layout_col7, layout_col8 = st.columns(2)

with layout_col7:
    st.subheader("Delivery Time vs Order Amount")
    fig7 = px.scatter(filtered_df, x="Order_Amount", y="Delivery_Min", 
                      color="City", hover_data=["Time_Slot", "Status"], 
                      opacity=0.7)
    st.plotly_chart(fig7, use_container_width=True)

with layout_col8:
    st.subheader("Delivery Time Spread by City")
    fig8 = px.box(filtered_df, x="City", y="Delivery_Min", color="City",
                  color_discrete_sequence=px.colors.qualitative.Set3)
    st.plotly_chart(fig8, use_container_width=True)

# --- Row 5: Heatmap & Status Breakdown ---
layout_col9, layout_col10 = st.columns(2)

with layout_col9:
    st.subheader("Avg Delivery Time: City vs Time Slot")
    if not filtered_df.empty:
        pivot = filtered_df.pivot_table(index="City", columns="Time_Slot", values="Delivery_Min", aggfunc="mean").fillna(0)
        fig9 = px.imshow(pivot, text_auto=".1f", color_continuous_scale="YlGnBu")
        st.plotly_chart(fig9, use_container_width=True)
    else:
        st.write("No data available for heatmap.")

with layout_col10:
    st.subheader("Orders Status by City")
    fig10 = px.histogram(filtered_df, x="City", color="Status", barmode="group",
                         color_discrete_map={"Delivered": "#4CAF50", "Cancelled": "#F44336"})
    st.plotly_chart(fig10, use_container_width=True)

# --- Raw Data ---
if st.checkbox("Show Raw Filtered Data"):
    st.subheader("Filtered Dataset Preview")
    st.dataframe(filtered_df)
