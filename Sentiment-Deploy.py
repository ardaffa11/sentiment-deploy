import streamlit as st
import re
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load Model & Komponen
model = joblib.load("model_svm.pkl")
vectorizer = joblib.load("vectorizer.pkl")
encoder = joblib.load("encoder.pkl")

# Preprocessing (harus sama)
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

slang_dict = {
    "btw": "by the way",
    "u": "you",
    "ur": "your",
    "idk": "i don't know",
    "lol": "laughing"
}

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [slang_dict.get(word, word) for word in tokens]
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]
    return ' '.join(tokens)

# Streamlit UI
st.title("Sentiment Analysis App")
st.write("Model: LinearSVC dengan TF-IDF Vectorizer")

user_input = st.text_area("Masukkan teks untuk analisis sentimen:")

if st.button("Prediksi Sentimen"):
    if user_input.strip() == "":
        st.warning("Masukkan teks terlebih dahulu!")
    else:
        cleaned = preprocess_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)
        label = encoder.inverse_transform(prediction)[0]
        st.success(f"**Hasil Prediksi:** {label}")

# Contoh Prediksi
st.markdown("--")
st.subheader("Contoh Input")
example_texts = [
    "I love how people are helping each other during the lockdown!",
    "This is the worst experience ever, government failed us.",
    "Not bad, just another boring day at home."
]

if st.button("Coba Contoh Prediksi"):
    for txt in example_texts:
        cleaned = preprocess_text(txt)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)
        label = encoder.inverse_transform(prediction)[0]
        st.write(f" **{txt}** →  *{label}*")
