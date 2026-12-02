"""Local Streamlit interface for the trained SMS spam model."""
from pathlib import Path
import joblib
import streamlit as st

st.set_page_config(page_title="AI SMS Spam Detection", page_icon="📩", layout="centered")
st.title("AI-Based SMS Spam Detection")
st.write("Enter an SMS message to classify it as likely spam or ham.")
model_path = Path("outputs/sms_spam_model.joblib")

if not model_path.exists():
    st.warning("The trained model is not available yet. Run the training script first.")
    st.code("python sms_spam_detection.py")
    st.stop()

artifact = joblib.load(model_path)
model = artifact["model"]
st.caption(f"Model: {artifact['model_name']} · TF-IDF word unigrams and bigrams")
message = st.text_area("SMS message", placeholder="Paste a message here…", height=140)

if st.button("Classify message", type="primary", disabled=not message.strip()):
    prediction = int(model.predict([message.strip()])[0])
    if prediction == 1:
        st.error("Prediction: SPAM")
        st.warning("Do not click links or share OTPs, passwords, or banking details. Verify through an official channel.")
    else:
        st.success("Prediction: HAM (likely legitimate)")
        st.info("A HAM prediction is not a guarantee of safety. Verify unexpected requests independently.")

st.caption("Educational prototype only. Predictions are fallible; do not use for automatic deletion or blocking.")
