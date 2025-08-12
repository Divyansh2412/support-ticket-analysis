# streamlit_app.py
import streamlit as st
import pandas as pd
from src.preprocess import load_and_clean
from src.clustering import cluster_tickets
from src.generate_reports import save_cluster_summary
import os
from PIL import Image

st.title("Support Ticket Analysis")

uploaded = st.file_uploader("Upload tickets.csv (columns: ticket_id, created_at, text)", type="csv")
if uploaded:
    df = load_and_clean(uploaded)
    st.write("Sample tickets:", df.head())
    n_clusters = st.slider("Number of clusters", 2, 12, 6)
    if st.button("Run Clustering"):
        dfc, cluster_terms = cluster_tickets(df, n_clusters)
        out = save_cluster_summary(dfc, cluster_terms, out_folder="reports")
        st.success("Clustering done. Summary saved to 'reports/'")
        st.write("Cluster counts:")
        st.dataframe(dfc.groupby("cluster").size().reset_index(name="count"))
        # show top terms
        for c, terms in cluster_terms.items():
            st.subheader(f"Cluster {c} — top terms")
            st.write(", ".join(terms))
            img_path = os.path.join(out, f"wordcloud_cluster_{c}.png")
            if os.path.exists(img_path):
                st.image(Image.open(img_path), caption=f"Cluster {c} wordcloud")
else:
    st.info("Upload a `tickets.csv` to begin.")
