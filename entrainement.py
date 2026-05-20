import pandas as pd
import spacy
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
# -------------------------
# 1. LOAD SPACY MODEL
# -------------------------
nlp = spacy.load("en_core_web_sm")
# -------------------------
# 2. TEXT PREPROCESSING
# -------------------------
def preprocess_text(text):
    text = text.lower()
    doc = nlp(text)
    tokens = []
    for token in doc:
        if not token.is_stop and token.is_alpha:
            tokens.append(token.lemma_)
    return " ".join(tokens)
# -------------------------
# 3. LOAD DATASET
# -------------------------
df = pd.read_csv("dataset.csv")
X = df["article"]
y = df["title"]
# -------------------------
# 4. CLEAN TEXT
# -------------------------
X_clean = X.apply(preprocess_text)
# -------------------------
# 5. TF-IDF
# -------------------------
vectorizer = TfidfVectorizer(max_features=5000)
X_tfidf = vectorizer.fit_transform(X_clean)
# -------------------------
# 6. TRAIN MODEL (LOGISTIC REGRESSION)
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
# -------------------------
# 7. SAVE MODEL
# -------------------------
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")