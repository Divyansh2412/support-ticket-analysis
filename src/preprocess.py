# src/preprocess.py
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

STOP = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP and len(t) > 1 and not t.isdigit()]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

def load_and_clean(path: str):
    df = pd.read_csv(path, parse_dates=["created_at"], low_memory=False)
    if "text" not in df.columns:
        raise ValueError("tickets.csv must have a 'text' column")
    df["clean_text"] = df["text"].fillna("").apply(clean_text)
    return df
