import streamlit as st
import joblib
import spacy
# -------------------------
# LOAD MODELS
# -------------------------
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
nlp = spacy.load("en_core_web_sm")
def preprocess_text(text):
    text = text.lower()
    doc = nlp(text)
    tokens = []
    for token in doc:
        if not token.is_stop and token.is_alpha:
            tokens.append(token.lemma_)
    return " ".join(tokens)
# -------------------------
# STREAMLIT UI
# -------------------------
st.title(" Automatic Title Generator (TF-IDF + Logistic Regression )")
text_input = st.text_area("entrer ton article")
if st.button("Generate Title"):
    cleaned = preprocess_text(text_input)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)
    st.success("Generated Title:")
    st.write(prediction[0])