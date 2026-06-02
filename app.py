import streamlit as st
import pickle
import numpy as np
import pandas as pd

# --------------------------
# PAGE CONFIG
# --------------------------

st.set_page_config(
    page_title="Loan Eligibility Prediction",
    page_icon="💰",
    layout="wide"
)

# --------------------------
# CUSTOM CSS
# --------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0A192F;
}

.main-title {
    color: white;
    text-align: center;
    font-size: 42px;
    font-weight: bold;
}

.sub-title {
    color: #64FFDA;
    text-align: center;
    font-size: 18px;
}

.metric-box {
    background-color: #112240;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    color: white;
    margin-bottom: 10px;
}

.result-approved {
    background-color: #0B6E4F;
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    color: white;
    font-size: 28px;
    font-weight: bold;
}

.result-rejected {
    background-color: #8B0000;
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    color: white;
    font-size: 28px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# --------------------------
# LOAD MODEL
# --------------------------

model = pickle.load(open("loan_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# --------------------------
# HEADER
# --------------------------

st.markdown(
    '<p class="main-title">💰 Loan Eligibility Prediction Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">Machine Learning Based Banking Decision Support System</p>',
    unsafe_allow_html=True
)

st.write("")

# --------------------------
# KPI CARDS
# --------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-box">
        <h3>Accuracy</h3>
        <h2>78.86%</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-box">
        <h3>Cross Validation</h3>
        <h2>80.62%</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-box">
        <h3>ROC-AUC</h3>
        <h2>73.87%</h2>
    </div>
    """, unsafe_allow_html=True)

st.write("---")

# --------------------------
# SIDEBAR INPUTS
# --------------------------

st.sidebar.header("Applicant Details")

gender = st.sidebar.selectbox(
    "Gender",
    ["Female", "Male"]
)

married = st.sidebar.selectbox(
    "Marital Status",
    ["No", "Yes"]
)

dependents = st.sidebar.selectbox(
    "Dependents",
    ["0", "1", "2", "3+"]
)

education = st.sidebar.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.sidebar.selectbox(
    "Self Employed",
    ["No", "Yes"]
)

applicant_income = st.sidebar.number_input(
    "Applicant Income",
    min_value=0.0
)

coapplicant_income = st.sidebar.number_input(
    "Coapplicant Income",
    min_value=0.0
)

loan_amount = st.sidebar.number_input(
    "Loan Amount",
    min_value=0.0
)

loan_term = st.sidebar.number_input(
    "Loan Amount Term",
    min_value=0.0
)

credit_history = st.sidebar.selectbox(
    "Credit History",
    [0.0, 1.0]
)

property_area = st.sidebar.selectbox(
    "Property Area",
    ["Rural", "Semiurban", "Urban"]
)

# --------------------------
# ENCODING
# --------------------------

gender = 1 if gender == "Male" else 0

married = 1 if married == "Yes" else 0

dependents = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3+": 3
}[dependents]

education = 0 if education == "Graduate" else 1

self_employed = 1 if self_employed == "Yes" else 0

property_area = {
    "Rural": 0,
    "Semiurban": 1,
    "Urban": 2
}[property_area]

# --------------------------
# PREDICTION
# --------------------------

st.subheader("Loan Approval Prediction")

if st.button("Predict Loan Eligibility"):

    data = np.array([[
        gender,
        married,
        dependents,
        education,
        self_employed,
        applicant_income,
        coapplicant_income,
        loan_amount,
        loan_term,
        credit_history,
        property_area
    ]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    st.write("")

    if prediction[0] == 1:

        st.markdown("""
        <div class="result-approved">
        ✅ LOAN APPROVED
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-rejected">
        ❌ LOAN REJECTED
        </div>
        """, unsafe_allow_html=True)

# --------------------------
# VISUALIZATION SECTION
# --------------------------

st.write("---")

st.subheader("Dataset Insights")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    approval_data = pd.DataFrame({
        "Status": ["Approved", "Rejected"],
        "Count": [422, 192]
    })

    st.bar_chart(
        approval_data.set_index("Status")
    )

with chart_col2:

    feature_data = pd.DataFrame({
        "Feature": [
            "Credit History",
            "Applicant Income",
            "Loan Amount",
            "Property Area",
            "Dependents"
        ],
        "Importance": [
            0.85,
            0.65,
            0.50,
            0.35,
            0.25
        ]
    })

    st.bar_chart(
        feature_data.set_index("Feature")
    )

# --------------------------
# FOOTER
# --------------------------

st.write("---")

st.markdown("""
<center>

### Loan Eligibility Prediction System

Built using

Python • Scikit-Learn • Streamlit

Model: Logistic Regression

</center>
""", unsafe_allow_html=True)