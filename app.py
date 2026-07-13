import streamlit as st
import pickle
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Breast Cancer Classifier",
    page_icon="🔬",
    layout="wide"
)

# ── Load model and scaler ─────────────────────────────────
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_model()

# ── Feature names ─────────────────────────────────────────
FEATURES = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'smoothness_mean', 'compactness_mean', 'concavity_mean',
    'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se',
    'concave points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
    'smoothness_worst', 'compactness_worst', 'concavity_worst',
    'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# ── Header ────────────────────────────────────────────────
st.title("🔬 Breast Cancer Tumor Classifier")
st.markdown("""
This app predicts whether a tumor is **Benign** or **Malignant**
based on cell nucleus measurements, and explains **why** using SHAP.
""")

st.divider()

# ── Sidebar — User Inputs ─────────────────────────────────
st.sidebar.header("📋 Enter Tumor Measurements")
st.sidebar.markdown("Adjust the sliders to match patient data.")

def user_inputs():
    radius_mean         = st.sidebar.slider('Radius Mean',         6.0,  30.0, 14.0)
    texture_mean        = st.sidebar.slider('Texture Mean',        9.0,  40.0, 19.0)
    perimeter_mean      = st.sidebar.slider('Perimeter Mean',      40.0, 190.0, 92.0)
    area_mean           = st.sidebar.slider('Area Mean',           140.0, 2510.0, 655.0)
    smoothness_mean     = st.sidebar.slider('Smoothness Mean',     0.05, 0.17, 0.10)
    compactness_mean    = st.sidebar.slider('Compactness Mean',    0.02, 0.35, 0.10)
    concavity_mean      = st.sidebar.slider('Concavity Mean',      0.0,  0.43, 0.09)
    concave_points_mean = st.sidebar.slider('Concave Points Mean', 0.0,  0.21, 0.05)
    symmetry_mean       = st.sidebar.slider('Symmetry Mean',       0.1,  0.31, 0.18)
    fractal_dim_mean    = st.sidebar.slider('Fractal Dimension Mean', 0.05, 0.10, 0.06)

    radius_se           = st.sidebar.slider('Radius SE',           0.1,  2.9,  0.4)
    texture_se          = st.sidebar.slider('Texture SE',          0.3,  4.9,  1.2)
    perimeter_se        = st.sidebar.slider('Perimeter SE',        0.7,  22.0, 2.9)
    area_se             = st.sidebar.slider('Area SE',             6.0,  542.0, 40.0)
    smoothness_se       = st.sidebar.slider('Smoothness SE',       0.001, 0.031, 0.007)
    compactness_se      = st.sidebar.slider('Compactness SE',      0.002, 0.135, 0.025)
    concavity_se        = st.sidebar.slider('Concavity SE',        0.0,  0.40, 0.03)
    concave_points_se   = st.sidebar.slider('Concave Points SE',   0.0,  0.053, 0.012)
    symmetry_se         = st.sidebar.slider('Symmetry SE',         0.007, 0.079, 0.020)
    fractal_dim_se      = st.sidebar.slider('Fractal Dimension SE',0.0008, 0.030, 0.004)

    radius_worst        = st.sidebar.slider('Radius Worst',        7.0,  37.0, 16.0)
    texture_worst       = st.sidebar.slider('Texture Worst',       12.0, 50.0, 26.0)
    perimeter_worst     = st.sidebar.slider('Perimeter Worst',     50.0, 252.0, 107.0)
    area_worst          = st.sidebar.slider('Area Worst',          185.0, 4254.0, 881.0)
    smoothness_worst    = st.sidebar.slider('Smoothness Worst',    0.07, 0.22, 0.13)
    compactness_worst   = st.sidebar.slider('Compactness Worst',   0.02, 1.06, 0.25)
    concavity_worst     = st.sidebar.slider('Concavity Worst',     0.0,  1.25, 0.27)
    concave_points_worst= st.sidebar.slider('Concave Points Worst',0.0,  0.29, 0.11)
    symmetry_worst      = st.sidebar.slider('Symmetry Worst',      0.15, 0.66, 0.29)
    fractal_dim_worst   = st.sidebar.slider('Fractal Dimension Worst', 0.05, 0.21, 0.08)

    data = {
        'radius_mean': radius_mean,
        'texture_mean': texture_mean,
        'perimeter_mean': perimeter_mean,
        'area_mean': area_mean,
        'smoothness_mean': smoothness_mean,
        'compactness_mean': compactness_mean,
        'concavity_mean': concavity_mean,
        'concave points_mean': concave_points_mean,
        'symmetry_mean': symmetry_mean,
        'fractal_dimension_mean': fractal_dim_mean,
        'radius_se': radius_se,
        'texture_se': texture_se,
        'perimeter_se': perimeter_se,
        'area_se': area_se,
        'smoothness_se': smoothness_se,
        'compactness_se': compactness_se,
        'concavity_se': concavity_se,
        'concave points_se': concave_points_se,
        'symmetry_se': symmetry_se,
        'fractal_dimension_se': fractal_dim_se,
        'radius_worst': radius_worst,
        'texture_worst': texture_worst,
        'perimeter_worst': perimeter_worst,
        'area_worst': area_worst,
        'smoothness_worst': smoothness_worst,
        'compactness_worst': compactness_worst,
        'concavity_worst': concavity_worst,
        'concave points_worst': concave_points_worst,
        'symmetry_worst': symmetry_worst,
        'fractal_dimension_worst': fractal_dim_worst
    }

    return pd.DataFrame(data, index=[0])

input_df = user_inputs()

# ── Main Panel ────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Input Values")
    st.dataframe(input_df.T.rename(columns={0: 'Value'}))

with col2:
    st.subheader("🎯 Prediction")

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    if prediction == 1:
        st.error("⚠️ Malignant Tumor Detected")
        st.metric("Confidence", f"{probability[1]*100:.1f}%")
    else:
        st.success("✅ Benign Tumor")
        st.metric("Confidence", f"{probability[0]*100:.1f}%")

    st.markdown(f"""
    | Class | Probability |
    |-------|-------------|
    | Benign | {probability[0]*100:.1f}% |
    | Malignant | {probability[1]*100:.1f}% |
    """)

st.divider()

# ── SHAP Explanation ──────────────────────────────────────
st.subheader("🔍 Why did the model make this prediction?")
st.markdown("SHAP values show which features pushed the prediction toward Malignant or Benign.")

@st.cache_resource
def get_explainer():
    return shap.TreeExplainer(model)

explainer = get_explainer()

# Calculate SHAP for this patient
shap_values = explainer.shap_values(input_scaled)

# Handle both old and new SHAP formats
if isinstance(shap_values, list):
    sv = shap_values[1][0]
    base = explainer.expected_value[1]
else:
    sv = shap_values[0, :, 1]
    base = explainer.expected_value[1]

# Waterfall plot
fig, ax = plt.subplots(figsize=(10, 6))
shap.plots.waterfall(
    shap.Explanation(
        values=sv,
        base_values=base,
        data=input_scaled[0],
        feature_names=FEATURES
    ),
    show=False
)
st.pyplot(fig)
plt.close()

# ── Footer ────────────────────────────────────────────────
st.divider()
st.caption("Built with Random Forest + SHAP | Wisconsin Breast Cancer Dataset")