# src/clustering.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import pandas as pd

def cluster_tickets(df: pd.DataFrame, n_clusters=6):
    vect = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X = vect.fit_transform(df["clean_text"].fillna(""))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X)
    df["cluster"] = labels
    # get top terms per cluster
    order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
    terms = vect.get_feature_names_out()
    cluster_terms = {}
    for i in range(n_clusters):
        top_terms = [terms[ind] for ind in order_centroids[i, :10]]
        cluster_terms[i] = top_terms
    return df, cluster_terms
