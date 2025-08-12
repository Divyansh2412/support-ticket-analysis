# src/generate_reports.py
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os
import json

def save_cluster_summary(df, cluster_terms, out_folder="reports"):
    os.makedirs(out_folder, exist_ok=True)
    summary = {}
    for c, terms in cluster_terms.items():
        cnt = int((df["cluster"] == c).sum())
        summary[c] = {"count": cnt, "top_terms": terms}
        # wordcloud for cluster
        text = " ".join(df.loc[df["cluster"]==c, "clean_text"].dropna().tolist())
        if text.strip():
            wc = WordCloud(width=800, height=400).generate(text)
            plt.figure(figsize=(10,5))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(out_folder, f"wordcloud_cluster_{c}.png"))
            plt.close()
    with open(os.path.join(out_folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return out_folder
