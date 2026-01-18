import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ----------------------
# Page Config
# ----------------------
st.set_page_config(page_title="🫁 Lung Cancer Risk Prediction", layout="centered")
st.title("🫁 Lung Cancer Risk Prediction Tool")
st.markdown("""
    This tool uses a calibrated SVM model to assess preliminary lung cancer risk based on lifestyle and symptoms.
    **Note:** This is not a diagnostic tool — always consult a healthcare professional.
""")

# ----------------------
# Load Model & Scaler
# ----------------------

# Load feature order from saved file, NOT from scaler
feature_order = pd.read_csv("model_feature_order.csv", header=None)[0].tolist()

@st.cache_resource
def load_model_and_scaler():
    model = joblib.load("lung_cancer_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_model_and_scaler()
    
    if not hasattr(scaler, "feature_names_in_"):
        st.error("❌ Scaler missing feature names. Retrain with pandas DataFrame.")
        st.stop()
        
    # Load feature order from clean CSV
    feature_order = pd.read_csv("model_feature_order.csv", header=None)[0].tolist()
    if len(feature_order) != 20:
        st.warning(f"⚠️ Expected 20 features, but loaded {len(feature_order)}!")
    st.success(f"✅ Model loaded with {len(feature_order)} features")

except Exception as e:
    st.error(f"❌ Failed to load model/scaler: {e}")
    st.stop()

# ----------------------
# Debug Panel (Collapsible)
# ----------------------
with st.expander("🔍 Model Feature Order (20 features)"):
    st.write(feature_order)

# ----------------------
# User Inputs
# ----------------------
st.header("👤 Patient Information")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=1, max_value=100, value=50)
with col2:
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)

# Compute derived features
normalized_age = (age - 20) / 80

if age < 40:
    age_group = "Young"
elif age < 60:
    age_group = "Middle-aged"
else:
    age_group = "Old"

# --- Lifestyle Factors ---
st.subheader("🚭 Lifestyle Factors")
lifestyle_features = ["SMOKING", "ALCOHOL_CONSUMING", "PEER_PRESSURE"]
lifestyle_labels = ["Smoking", "Alcohol Consuming", "Peer Pressure"]
lifestyle_input = {}
cols = st.columns(3)
for i, (feat, label) in enumerate(zip(lifestyle_features, lifestyle_labels)):
    with cols[i]:
        lifestyle_input[feat] = 1 if st.checkbox(label, key=f"lifestyle_{feat}") else 0

# --- Symptoms ---
st.subheader("🤒 Medical Symptoms")
symptom_features = [
    "YELLOW_FINGERS", "ANXIETY", "CHRONIC_DISEASE", "FATIGUE", "ALLERGY",
    "WHEEZING", "COUGHING", "SHORTNESS_OF_BREATH", "SWALLOWING_DIFFICULTY", "CHEST_PAIN"
]
symptom_labels = [
    "Yellow Fingers", "Anxiety", "Chronic Disease", "Fatigue", "Allergy",
    "Wheezing", "Coughing", "Shortness of Breath", "Swallowing Difficulty", "Chest Pain"
]

symptom_input = {}
for i in range(0, len(symptom_features), 2):
    cols = st.columns(2)
    for j in range(2):
        idx = i + j
        if idx < len(symptom_features):
            with cols[j]:
                symptom_input[symptom_features[idx]] = 1 if st.checkbox(
                    symptom_labels[idx], key=f"symptom_{symptom_features[idx]}"
                ) else 0

# ----------------------
# Build Input Dictionary (20 features)
# ----------------------
input_dict = {feat: 0 for feat in feature_order}

# Set core features
input_dict["AGE"] = age
input_dict["NORMALIZED_AGE"] = normalized_age

# Set age group (one-hot)
age_group_map = {
    "Young": "AGE_GROUP_Young",
    "Middle-aged": "AGE_GROUP_Middle-aged",
    "Old": "AGE_GROUP_Old"
}
for group_col in ["AGE_GROUP_Young", "AGE_GROUP_Middle-aged", "AGE_GROUP_Old"]:
    input_dict[group_col] = 1 if group_col == age_group_map[age_group] else 0

# Set gender
input_dict["GENDER_M"] = 1 if gender == "Male" else 0
input_dict["GENDER_F"] = 1 if gender == "Female" else 0

# Set lifestyle & symptoms
for feat, val in {**lifestyle_input, **symptom_input}.items():
    if feat in input_dict:
        input_dict[feat] = val

# ----------------------
# Prediction
# ----------------------
if st.button("🔮 Predict Lung Cancer Risk", type="primary", use_container_width=True):
    try:
        # Create DataFrame in exact feature order
        input_df = pd.DataFrame([input_dict])[feature_order]
        
        # >>> ADD THIS: Scale only the same features as in training <<<
        SCALE_FEATURES = [col for col in feature_order if col != "NORMALIZED_AGE"]
        input_scaled_part = pd.DataFrame(
            scaler.transform(input_df[SCALE_FEATURES]),
            columns=SCALE_FEATURES,
            index=input_df.index
        )
        input_scaled = pd.concat([
            input_df[["NORMALIZED_AGE"]],
            input_scaled_part
        ], axis=1)[feature_order]
        # <<< END ADD >>>
        
        # Get prediction probability
        raw_probability = model.predict_proba(input_scaled)[0][1]
        
        # Safety override for clearly healthy young individuals
        total_risk_factors = sum(lifestyle_input.values()) + sum(symptom_input.values())
        is_clearly_healthy = (age <= 40) and (total_risk_factors == 0)
        
        if is_clearly_healthy:
            adjusted_probability = min(raw_probability, 0.02)  # Cap at 2%
        else:
            adjusted_probability = raw_probability
            
            
        # ----------------------
        # Display Result
        # ----------------------
        st.subheader("📊 Prediction Result")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Cancer Probability", f"{adjusted_probability:.2%}")
        with col2:
            if adjusted_probability < 0.05:
                st.success("✅ **Low Risk**\n\nNo significant risk factors detected.")
            elif adjusted_probability < 0.75:
                st.warning("⚠️ **Moderate–High Risk**\n\nConsider medical consultation.")
            else:
                st.error("🚨 **Very High Risk**\n\nSeek immediate medical evaluation.")

        # ----------------------
        # Input Summary Table
        # ----------------------
        st.subheader("📋 Input Summary")
        summary_data = {
            "Age": age,
            "Normalized Age": f"{normalized_age:.3f}",
            "Age Group": age_group,
            "Gender": gender,
        }
        summary_data.update(lifestyle_input)
        summary_data.update(symptom_input)
        
        summary_df = pd.DataFrame(list(summary_data.items()), columns=["Feature", "Value"])
        st.table(summary_df)

        # ----------------------
        # Disclaimer
        # ----------------------
        st.info("""
        ⚠️ **Disclaimer**: This tool provides a preliminary risk assessment based on limited inputs. 
        It is **not a substitute for professional medical diagnosis or advice**. 
        Always consult a qualified healthcare provider for accurate evaluation.
        """)

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
        st.code(f"Debug: {str(e)}")