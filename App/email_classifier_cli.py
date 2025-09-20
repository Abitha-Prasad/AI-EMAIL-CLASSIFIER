import streamlit as st
import joblib
import string
import nltk
from nltk.corpus import stopwords

# Download NLTK stopwords (first time only)
nltk.download('stopwords')

# Load model and vectorizer
model = joblib.load('models/email_classifier_model.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')

# Preprocess function
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    stop_words = set(stopwords.words('english'))
    filtered = [word for word in words if word not in stop_words]
    return ' '.join(filtered)

# Streamlit UI
st.title("📧 AI-Powered Phishing & Spam Email Detector")

email_input = st.text_area("Paste your email content here:")

if st.button("Classify Email"):
    cleaned = preprocess(email_input)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]

    label_map = {0: 'Legitimate', 1: 'Spam', 2: 'Phishing'}
    st.success(f"🔍 Prediction: **{label_map[prediction]}**")

