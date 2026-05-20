import pandas as pd
import spacy
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
nlp = spacy.load("en_core_web_sm")
def preprocess_text(text):
    text = text.lower()
    doc = nlp(text)
    tokens = []
    for token in doc:
        if not token.is_stop and token.is_alpha:
            tokens.append(token.lemma_)
    return " ".join(tokens)
df = pd.read_csv("dataset.csv")
X = df["article"]
y = df["title"]
X_clean = X.apply(preprocess_text)
vectorizer = CountVectorizer(max_features=5000)
X_bow = vectorizer.fit_transform(X_clean)
X_train, X_test, y_train, y_test = train_test_split(
    X_bow,
    y,
    test_size=0.2,
    random_state=42
)
model = MultinomialNB()
model.fit(X_train, y_train)
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")