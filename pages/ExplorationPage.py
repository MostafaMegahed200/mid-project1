import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(page_title="Exploration", layout="wide")

st.title("📊 Data Exploration")
st.markdown("---")

# =======================
# Load data (same folder as Home.py)
# =======================
@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    file_path = os.path.join(base_dir, "Train_cleaned.csv")
    return pd.read_csv(file_path)

df = load_data()

# =======================
# Tabs (بديل dbc.Tabs)
# =======================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Correlation Exploration",
    "Gender vs Income",
    "Education vs Avg Earning",
    "Education Count",
    "Race Earning Comparison",
    "Race Earning by Age"
])

# =======================
# TAB 1 — Correlation
# =======================
with tab1:
    st.subheader("Correlation Matrix")

    corr = df.corr(numeric_only=True)
    fig = px.imshow(corr, text_auto=True, aspect="auto")
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "There is no strong relationship between variables except the generated "
        "earning column showing strong relation with wage_per_hour, which is expected."
    )

# =======================
# TAB 2 — Gender vs Income
# =======================
with tab2:
    st.subheader("Gender vs Income Above Limit")

    fig = px.histogram(
        df,
        x="gender",
        facet_col="income_above_limit",
        barmode="group"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Majority earn less than $50,000, with more females in the lower income group."
    )

# =======================
# TAB 3 — Education Avg Earning
# =======================
with tab3:
    st.subheader("Average Earning by Education Level")

    edu = (
        df[df["earning"] > 0]
        .groupby("education_level")["earning"]
        .mean()
        .reset_index()
        .round(2)
    )

    fig = px.pie(edu, names="education_level", values="earning")
    st.plotly_chart(fig, use_container_width=True)

    st.info("University education shows the highest average earning.")

# =======================
# TAB 4 — Education Count
# =======================
with tab4:
    st.subheader("Education Level Count")

    edu_count = df["education_level"].value_counts().reset_index()
    edu_count.columns = ["education_level", "count"]

    fig = px.bar(edu_count, x="education_level", y="count")
    st.plotly_chart(fig, use_container_width=True)

# =======================
# TAB 5 — Race vs Earning
# =======================
with tab5:
    st.subheader("Average Earning by Race")

    fig = px.histogram(
        df,
        x="race",
        y="earning",
        histfunc="avg"
    )
    st.plotly_chart(fig, use_container_width=True)

# =======================
# TAB 6 — Race vs Earning by Age
# =======================
with tab6:
    st.subheader("Race Earning by Age")

    ages = st.multiselect(
        "Select Age",
        options=sorted(df.age.unique())
    )

    if ages:
        filtered = df[df["age"].isin(ages)]

        fig = px.histogram(
            filtered,
            x="race",
            y="earning",
            color="age",
            barmode="group",
            histfunc="avg"
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Select at least one age to display the graph.")