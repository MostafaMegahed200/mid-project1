import streamlit as st
import pandas as pd
import plotly.express as px
import os

# =======================
# Page config
# =======================
st.set_page_config(page_title="Income Dataset Dashboard", layout="wide")

st.title("📊 U.S Income Dataset - Data Description")

# =======================
# Load data
# =======================
@st.cache_data
def load_data():
    base_dir = os.path.dirname(__file__)
    file_path = os.path.join(base_dir, "Train_cleaned.csv")
    return pd.read_csv(file_path)

df = load_data()

# =======================
# 🔥 SIDEBAR FILTERS
# =======================
st.sidebar.header("🔎 Filters")

filtered_df = df.copy()

# -------- Numeric filters --------
num_cols = df.select_dtypes(include="number").columns

for col in num_cols:
    min_val = float(df[col].min())
    max_val = float(df[col].max())

    if min_val != max_val:
        selected_range = st.sidebar.slider(
            f"{col} range",
            min_value=min_val,
            max_value=max_val,
            value=(min_val, max_val)
        )
        filtered_df = filtered_df[
            (filtered_df[col] >= selected_range[0]) &
            (filtered_df[col] <= selected_range[1])
        ]

# -------- Categorical filters --------
cat_cols = df.select_dtypes(include="object").columns

for col in cat_cols:
    options = df[col].dropna().unique()
    selected = st.sidebar.multiselect(
        f"{col}",
        options=sorted(options),
        default=sorted(options)
    )
    if selected:
        filtered_df = filtered_df[filtered_df[col].isin(selected)]

# =======================
# Metrics
# =======================
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Filtered Records", f"{len(filtered_df):,}")

with col2:
    st.metric("Total Columns", filtered_df.shape[1])

with col3:
    st.metric("Missing Values", int(filtered_df.isnull().sum().sum()))

with col4:
    mem = filtered_df.memory_usage(deep=True).sum() / 1024**2
    st.metric("Memory Usage", f"{mem:.2f} MB")

st.markdown("---")

# =======================
# First rows
# =======================
st.subheader("📋 Filtered Data Preview")
st.dataframe(filtered_df.head(10), use_container_width=True)

# =======================
# Statistical summary
# =======================
st.subheader("📊 Statistical Summary")
st.dataframe(filtered_df.describe().T, use_container_width=True)

# =======================
# Visualizations
# =======================
st.subheader("📈 Visualizations")

num_cols = filtered_df.select_dtypes(include="number").columns
cat_cols = filtered_df.select_dtypes(include="object").columns

col1, col2 = st.columns(2)

with col1:
    if len(num_cols) > 0:
        selected_num = st.selectbox("Choose numeric column", num_cols)
        fig1 = px.histogram(filtered_df, x=selected_num, nbins=50,
                            title=f"Distribution of {selected_num}")
        st.plotly_chart(fig1, use_container_width=True)

with col2:
    if len(cat_cols) > 0:
        selected_cat = st.selectbox("Choose categorical column", cat_cols)
        vc = filtered_df[selected_cat].value_counts().head(10)
        fig2 = px.pie(values=vc.values, names=vc.index,
                      title=f"{selected_cat} Distribution")
        st.plotly_chart(fig2, use_container_width=True)

# =======================
# Correlation
# =======================
if len(num_cols) > 1:
    st.subheader("🔥 Correlation Heatmap")
    corr = filtered_df[num_cols].corr()
    fig3 = px.imshow(corr, text_auto=True, aspect="auto")
    st.plotly_chart(fig3, use_container_width=True)

# =======================
# Download filtered data
# =======================
st.subheader("📥 Download Filtered Data")

csv = filtered_df.to_csv(index=False)
st.download_button(
    label="Download filtered dataset",
    data=csv,
    file_name="filtered_income_dataset.csv",
    mime="text/csv"
)