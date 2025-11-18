import streamlit as st
from data.base import about_maternal_health, warn

def app():
    st.markdown(about_maternal_health)
    st.warning(warn)
