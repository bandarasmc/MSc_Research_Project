

import streamlit as st
import plotly.express as px
import pandas as pd


def render_overview(filtered, start_year, end_year):


    st.header("Project Overview")

    st.markdown("""

    This research project aims to develop an interpretable spatiotemporal forecasting 
    approach using a Spatial-Temporal Graph Convolutional Network (STGCN).
    The study focusses on spatial and temporal patterns of 
    reported leptospirosis cases across districts in Sri Lanka 
    using district-level disease surveillance data covering the period from 2008 to 2024.
    Also this study integrates reported case counts with environmental and demographic variables 
    to explore trends and thereby forecast the future incidences.

    The Districts are represented as nodes in a spatial graph, 
    with inter-district relationships encoded through an adjacency matrix. 
    By incorporating spatial dependencies and temporal patterns, 
    the proposed approach seeks to support district-level forecasting 
    and improve the understanding of leptospirosis dynamics across Sri Lanka.

    The dashboard provides an interactive interface for exploring the study data, 
    examining district-level distributions, analysing temporal trends, 
    investigating environmental patterns, and presenting the progress of the 
    proposed forecasting and explainability components.

""")

    st.info(
        "Use the sidebar to explore different study periods "
        "and districts. The statistics and charts below update "
        "according to the selected filters."
    )

    # ---------------------------------------
    # 1. KEY PERFORMANCE INDICATORS
    # ---------------------------------------
    st.subheader("Study at a Glance")

    total_cases = filtered["Cases"].sum()
    number_districts = filtered["District"].nunique()
    number_years = filtered["Year"].nunique()
    number_months = filtered["Date"].nunique()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Reported Cases",
        f"{total_cases:,.0f}"
    )

    col2.metric(
        "Districts Represented",
        f"{number_districts}"
    )

    col3.metric(
        "Years Represented",
        f"{number_years}"
    )

    col4.metric(
        "District-Month Records",
        f"{len(filtered):,}"
    )

    st.caption(
        "These are reported case counts, not population-adjusted "
        "incidence rates. All metrics reflect the selected filters."
    )


# ---------------------------------------
# 2. DESCRIPTION OF THE DATA PROFILE
# ---------------------------------------
    st.divider()
    st.subheader("Description of the Data Profile")

    expected_variables = {
        "Disease surveillance": ["Cases"],
        "Climate": [
            "Precipitation_mm",
            "Temp_Min_C",
            "Temp_Max_C",
            "Soil_Moisture_0_7cm"
        ],
        "Demographic": ["Population"],
        "Agricultural": [
            "MRiceArea",
            "MRiceYield",
            "SRiceArea",
            "SRiceYield"
        ]
    }

    data_sources = {
        "Disease surveillance": "Epidemiology Department of Sri Lanka",
        "Climate": "Open-Meteo Climate Data API",
        "Demographic": "Department of Census and Statistics",
        "Agricultural": "Department of Census and Statistics"
    }

    # Build the data profile table
    profile_rows = []

    for domain, variables in expected_variables.items():
        available = [
            variable for variable in variables
            if variable in filtered.columns
        ]

        if available:
            profile_rows.append({
                "Data Domain": domain,
                "Variables": ", ".join(available),
                "Data Source": data_sources[domain]
            })

    profile_df = pd.DataFrame(profile_rows)

    st.dataframe(
        profile_df,
        use_container_width=True,
        hide_index=True
    )


    # ---------------------------------------
    # 3. AUTOMATICALLY CALCULATED FINDINGS
    # ---------------------------------------
    st.divider()
    st.subheader("Descriptive Highlights")

    monthly_totals = (
        filtered.groupby("Date", as_index=False)
        .agg(Cases=("Cases", "sum"))
        .sort_values("Date")
    )

    district_totals = (
        filtered.groupby("District", as_index=False)
        .agg(Cases=("Cases", "sum"))
        .sort_values("Cases", ascending=False)
    )

    year_totals = (
        filtered.groupby("Year", as_index=False)
        .agg(Cases=("Cases", "sum"))
        .sort_values("Cases", ascending=False)
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**District with the highest case total**")

        if not district_totals.empty:
            top = district_totals.iloc[0]

            st.metric(
                label=str(top["District"]),
                value=f"{top['Cases']:,.0f} cases"
            )

            st.caption(
                "Highest cumulative reported cases within "
                "the current filter selection."
            )

    with col2:
        st.markdown("**Year with the highest case total**")

        if not year_totals.empty:
            top_year = year_totals.iloc[0]

            st.metric(
                label=str(int(top_year["Year"])),
                value=f"{top_year['Cases']:,.0f} cases"
            )

            st.caption(
                "Highest annual total among the selected years "
                "and other active filters."
            )

    if not monthly_totals.empty:
        peak_month = monthly_totals.loc[
            monthly_totals["Cases"].idxmax()
        ]

        st.write(
            f"**Highest monthly total:** "
            f"{peak_month['Date']:%B %Y} "
            f"({peak_month['Cases']:,.0f} reported cases)."
        )

    # ---------------------------------------
    # 4. OVERVIEW TREND
    # ---------------------------------------
    st.divider()
    st.subheader("Monthly Trend at a Glance")

    if not monthly_totals.empty:
        fig = px.line(
            monthly_totals,
            x="Date",
            y="Cases",
            markers=True,
            title="Monthly reported cases in the selected period"
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Reported cases",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

   