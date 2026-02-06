# src/app.py

import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Gallstone Risk Predictor", page_icon="🩺", layout="wide")

@st.cache_resource
def load_model():
    try:
        return joblib.load('saved_models/gallstone_pipeline.pkl')
    except FileNotFoundError:
        st.error("Model file not found. Please run the training script first.")
        return None

@st.cache_data
def load_data():
    try:
        return pd.read_csv('data/X_train_for_shap.csv')
    except FileNotFoundError:
        st.error("SHAP data file not found. Please run the training script first.")
        return None

@st.cache_resource
def get_shap_explainer(_model_pipeline, _X_train_shap):
    model = _model_pipeline.named_steps['classifier']
    preprocessor = _model_pipeline.named_steps['preprocessor']
    X_train_transformed = preprocessor.transform(_X_train_shap)
    return shap.Explainer(model, X_train_transformed), preprocessor

model_pipeline = load_model()
X_train_shap = load_data()

if model_pipeline is None or X_train_shap is None:
    st.stop()

explainer, preprocessor = get_shap_explainer(model_pipeline, X_train_shap)

# --- LLM Integration ---
client = None
if os.environ.get("GROQ_API_KEY"):
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
else:
    st.warning("Groq API key not found. LLM summary will be unavailable.", icon="⚠️")

def generate_clinical_summary(risk_prob, shap_values, feature_names):
    if not client:
        return "LLM client not initialized. Cannot generate summary."
    
    shap_df = pd.DataFrame({'feature': feature_names, 'shap': shap_values}).sort_values(by='shap', key=abs, ascending=False)
    top_factors = shap_df.head(3)['feature'].tolist()
    
    prediction_text = "High Risk" if risk_prob > 0.5 else "Low Risk"
    prompt = (f"You are a clinical AI assistant. A machine learning model predicted a **{prediction_text}** of "
              f"gallstones with a risk score of **{risk_prob:.0%}**. The top 3 factors were: "
              f"**{', '.join(top_factors)}**. Generate a concise, 2-3 sentence clinical summary explaining this.")
    try:
        chat_completion = client.chat.completions.create(messages=[{"role": "user", "content": prompt}], model="llama-3.3-70b-versatile")
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error generating summary: {e}"

st.title("🩺 Explainable AI for Gallstone Risk Stratification")
st.sidebar.header("Patient Data Input")

def user_input_features():
    st.sidebar.subheader("Demographics")
    age = st.sidebar.slider('Age', 18, 100, 50)
    gender = st.sidebar.selectbox('Gender', ('Male', 'Female'))
    bmi = st.sidebar.slider('Body Mass Index (BMI)', 15.0, 50.0, 25.0, 0.1)

    st.sidebar.subheader("Bioimpedance")
    tbw = st.sidebar.slider('Total Body Water (TBW)', 20.0, 80.0, 45.0, 0.1)
    vfr = st.sidebar.slider('Visceral Fat Rating (VFR)', 1, 30, 10)

    st.sidebar.subheader("Lab Values")
    glucose = st.sidebar.slider('Glucose (mg/dL)', 50, 200, 90)
    tc = st.sidebar.slider('Total Cholesterol (TC) (mg/dL)', 100, 400, 180)
    ldl = st.sidebar.slider('Low Density Lipoprotein (LDL) (mg/dL)', 50, 250, 110)
    hdl = st.sidebar.slider('High Density Lipoprotein (HDL) (mg/dL)', 20, 100, 50)
    triglyceride = st.sidebar.slider('Triglyceride (mg/dL)', 50, 500, 150)
    ast = st.sidebar.slider('Aspartat Aminotransferaz (AST) (IU/L)', 5, 200, 30)
    alt = st.sidebar.slider('Alanin Aminotransferaz (ALT) (IU/L)', 5, 200, 40)
    alp = st.sidebar.slider('Alkaline Phosphatase (ALP) (IU/L)', 30, 400, 100)

    data = {
        'Age': age, 'Gender': gender, 'Body Mass Index (BMI)': bmi,
        'Total Body Water (TBW)': tbw, 'Visceral Fat Rating (VFR)': vfr,
        'Glucose': glucose, 'Total Cholesterol (TC)': tc,
        'Low Density Lipoprotein (LDL)': ldl, 'High Density Lipoprotein (HDL)': hdl,
        'Triglyceride': triglyceride, 'Aspartat Aminotransferaz (AST)': ast,
        'Alanin Aminotransferaz (ALT)': alt, 'Alkaline Phosphatase (ALP)': alp
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

st.subheader("Patient Input Parameters")
st.write(input_df)

if st.button('Analyze Risk', type="primary"):
    with st.spinner('Analyzing...'):
        risk_prob = model_pipeline.predict_proba(input_df)[0][1]
        
        input_transformed = preprocessor.transform(input_df)
        shap_values = explainer.shap_values(input_transformed)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Risk Prediction")
            st.metric(label="Risk Score", value=f"{risk_prob:.1%}")
            st.progress(float(risk_prob))
        with col2:
            st.subheader("Clinical Summary (via LLM)")
            
            feature_names_out = preprocessor.get_feature_names_out()
            
            summary = generate_clinical_summary(risk_prob, shap_values[0], feature_names_out)
            st.info(summary)

        st.markdown("---")
        st.subheader("Prediction Explanation (SHAP Analysis)")
        st.write("Factors in **red** increase the risk, while factors in **blue** decrease it.")
        
        fig, ax = plt.subplots()
        shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                               base_values=explainer.expected_value, 
                                               data=input_transformed[0], 
                                               feature_names=feature_names_out), show=False)
        st.pyplot(fig, bbox_inches='tight')