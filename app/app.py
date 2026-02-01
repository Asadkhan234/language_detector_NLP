import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("model/language_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# Streamlit UI
st.title("🌍 Language Detector")
st.write("Enter text below and the model will detect the language:")

# Text input
user_input = st.text_area("Type your text here:")

# Detect button
if st.button("Detect Language"):
    if user_input.strip() != "":
        X = vectorizer.transform([user_input])
        prediction = model.predict(X)
        st.success(f"Detected Language: **{prediction[0]}**")
    else:
        st.warning("Please enter some text to detect the language.")
