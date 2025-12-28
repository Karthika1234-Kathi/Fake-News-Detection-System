import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Streamlit app
st.title(" Fake News Detection System")

st.write("Enter a news article below and the system will predict whether it is **Fake News** or **True News**.")

# User input
user_input = st.text_area("Paste News Article Here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning(" Please enter some news text before predicting.")
    else:
        news_vector = vectorizer.transform([user_input])
        prediction = model.predict(news_vector)[0]
        result = " True News" if prediction == 0 else " Fake News"
        st.success(f"Prediction: {result}")
