import streamlit as st
import pandas as pd
import statsmodels.api as sm

st.title("Latin American Gender & Education Regression Tool")
st.write("Upload your dataset and run a regression analysis on gender equality and education.")

uploaded_file = st.file_uploader("Upload your CSV dataset", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### Preview of Data", df.head())

    cols = df.columns.tolist()
    y_var = st.selectbox("Select Dependent Variable (Y)", cols)
    x_vars = st.multiselect("Select Independent Variables (X)", cols)

    if y_var and x_vars:
        X = df[x_vars]
        X = sm.add_constant(X)
        y = df[y_var]

        model = sm.OLS(y, X).fit()
        st.write("### Regression Results")
        st.text(model.summary())
