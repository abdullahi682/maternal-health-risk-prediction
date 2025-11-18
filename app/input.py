import streamlit as st
import pandas as pd


def app():
    st.sidebar.header("Input Parameters")

    # Age
    age_value = st.sidebar.number_input(
        'Enter value for `Age`',
        min_value=10,
        max_value=70,
        value=25
    )

    # SystolicBP
    systolic_bp_value = st.sidebar.number_input(
        'Enter value for `SystolicBP`',
        min_value=70,
        max_value=160,
        value=120
    )

    # DiastolicBP
    diastolic_bp_value = st.sidebar.number_input(
        'Enter value for `DiastolicBP`',
        min_value=50,
        max_value=100,
        value=80
    )

    # BS
    bs_value = st.sidebar.number_input(
        'Enter value for `BS` (Blood Sugar)',
        min_value=0.0,
        max_value=20.0,
        value=7.0,
        format="%.1f"
    )

    # BodyTemp
    body_temp_value = st.sidebar.number_input(
        'Enter value for `BodyTemp`',
        min_value=95.0,
        max_value=105.0,
        value=98.0,
        format="%.1f"
    )

    # HeartRate
    heart_rate_value = st.sidebar.number_input(
        'Enter value for `HeartRate`',
        min_value=60,
        max_value=100,
        value=76
    )

    st.sidebar.markdown('---')
    return pd.DataFrame([[age_value, systolic_bp_value, diastolic_bp_value, bs_value, body_temp_value, heart_rate_value]],
                        columns=['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate'])