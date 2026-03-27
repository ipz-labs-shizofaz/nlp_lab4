import json
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import nltk
import numpy as np
import spacy

# from nltk import FreqDist
from nltk.util import ngrams
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud

from settings import DATA_DIR, NEWS_JSON, OUTPUT_DIR, SPACY_MODEL, TOP_N_TERMS

# Ensure NLTK data is available
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)


def load_news_texts() -> list:
    # Load scraped articles from JSON
    path = os.path.join(DATA_DIR, NEWS_JSON)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data


def preprocess_texts(texts: list, nlp) -> tuple:
    # Tokenize, filter stop words, lemmatize — returns (lemmas, words, tokens)
    all_lemmas = []
    all_words = []
    all_tokens = []

    for text in texts:
        # Noise filtering
        text = re.sub(r"[0-9]+", "", text)
        text = text.lower()

        doc = nlp(text)
        for token in doc:
            if token.is_punct or token.is_space:
                continue
            all_tokens.append(token.text)
            if not token.is_stop:
                all_words.append(token.text)
                all_lemmas.append(token.lemma_)

    return all_lemmas, all_words, all_tokens


def tfidf_analysis(articles: list, out_dir: str) -> None:
    # TF-IDF bar chart + word cloud
    texts = [a["title"] + " " + a.get("text", "") for a in articles]

    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
    tfidf_matrix = vectorizer.fit_transform(texts)

    feature_names = vectorizer.get_feature_names_out()
    mean_tfidf = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
    top_indices = mean_tfidf.argsort()[::-1][:TOP_N_TERMS]

    top_terms = [feature_names[i] for i in top_indices]
    top_scores = [mean_tfidf[i] for i in top_indices]

    # Bar chart
    plt.figure(figsize=(14, 6))
    plt.barh(range(len(top_terms)), top_scores[::-1], color="steelblue")
    plt.yticks(range(len(top_terms)), top_terms[::-1])
    plt.xlabel("Mean TF-IDF Score")
    plt.title(f"Top {TOP_N_TERMS} Terms by TF-IDF")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "tf_idf_top_terms.png"), dpi=150)
    plt.close()
    print(f"[OK] TF-IDF bar chart saved")

    # WordCloud
    combined_text = " ".join(texts)
    wc = WordCloud(
        width=800, height=400, max_font_size=60, background_color="white"
    ).generate(combined_text)
    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud of News Corpus")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "wordcloud.png"), dpi=150)
    plt.close()
    print(f"[OK] WordCloud saved")


def lexical_dispersion_analysis(lemmas: list, out_dir: str) -> None:
    # Dispersion plot for top 10 most frequent lemmas
    freq = Counter(lemmas)
    top_10 = [word for word, _ in freq.most_common(10)]

    plt.figure(figsize=(14, 6))

    # Manual dispersion plot (to save to file instead of plt.show())
    for i, target in enumerate(top_10):
        positions = [j for j, w in enumerate(lemmas) if w == target]
        plt.plot(positions, [i] * len(positions), "|", markersize=10, label=target)

    plt.yticks(range(len(top_10)), top_10)
    plt.xlabel("Word Position in Text")
    plt.title("Lexical Dispersion Plot (Top 10 Lemmas)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lexical_dispersion.png"), dpi=150)
    plt.close()
    print(f"[OK] Lexical dispersion plot saved")


def word_length_distribution(words: list, out_dir: str) -> None:
    # Histogram of word lengths
    lengths = [len(w) for w in words]

    plt.figure(figsize=(12, 6))
    plt.hist(
        lengths,
        bins=range(1, max(lengths) + 2),
        color="coral",
        edgecolor="black",
        alpha=0.7,
    )
    plt.xlabel("Word Length (characters)")
    plt.ylabel("Frequency")
    plt.title("Word Length Distribution")
    plt.xticks(range(1, max(lengths) + 1))
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "word_length_distribution.png"), dpi=150)
    plt.close()
    print(f"[OK] Word length distribution saved")


def bigram_analysis(lemmas: list, out_dir: str) -> None:
    # Bigram frequency bar chart + co-occurrence network graph
    bigrams_list = list(ngrams(lemmas, 2))
    bigram_freq = Counter(bigrams_list)
    top_20 = bigram_freq.most_common(20)

    labels = [f"{a} {b}" for (a, b), _ in top_20]
    counts = [c for _, c in top_20]

    plt.figure(figsize=(14, 6))
    plt.barh(range(len(labels)), counts[::-1], color="mediumpurple")
    plt.yticks(range(len(labels)), labels[::-1])
    plt.xlabel("Frequency")
    plt.title("Top 20 Bigrams")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "bigram_top20.png"), dpi=150)
    plt.close()
    print(f"[OK] Bigram frequency chart saved")

    # Co-occurrence network (top 50 edges)
    top_50 = bigram_freq.most_common(50)
    G = nx.Graph()
    for (a, b), weight in top_50:
        G.add_edge(a, b, weight=weight)

    plt.figure(figsize=(16, 12))
    pos = nx.spring_layout(G, seed=42, k=2.5, iterations=100)
    weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w = max(weights) if weights else 1
    edge_widths = [1.5 + 4 * w / max_w for w in weights]
    edge_colors = [plt.cm.Blues(0.4 + 0.6 * w / max_w) for w in weights]

    degrees = dict(G.degree())
    node_sizes = [400 + 150 * degrees[n] for n in G.nodes()]

    nx.draw_networkx_edges(
        G, pos, width=edge_widths, edge_color=edge_colors, alpha=0.8
    )
    nx.draw_networkx_nodes(
        G, pos, node_size=node_sizes, node_color="steelblue", alpha=0.9, edgecolors="white", linewidths=1.5
    )
    nx.draw_networkx_labels(
        G, pos, font_size=9, font_color="black", font_weight="bold"
    )

    plt.title("Bigram Co-occurrence Network (Top 50)", fontsize=14)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "bigram_network.png"), dpi=150)
    plt.close()
    print(f"[OK] Bigram network graph saved")


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data
    articles = load_news_texts()
    texts = [a["title"] + " " + a.get("text", "") for a in articles]
    print(f"[INFO] Loaded {len(articles)} articles for analysis")

    # Load spacy model
    print(f"[INFO] Loading spacy model: {SPACY_MODEL}")
    nlp = spacy.load(SPACY_MODEL)

    # Preprocess
    all_lemmas, all_words, all_tokens = preprocess_texts(texts, nlp)
    print(
        f"[INFO] Tokens: {len(all_tokens)}, Words (no stops): {len(all_words)}, Lemmas: {len(all_lemmas)}"
    )

    # TF-IDF analysis
    print("\n--- TF-IDF Analysis ---")
    tfidf_analysis(articles, OUTPUT_DIR)

    # Lexical dispersion
    print("\n--- Lexical Dispersion ---")
    lexical_dispersion_analysis(all_lemmas, OUTPUT_DIR)

    # Word length distribution
    print("\n--- Word Length Distribution ---")
    word_length_distribution(all_words, OUTPUT_DIR)

    # Bigram analysis
    print("\n--- Bigram Analysis ---")
    bigram_analysis(all_lemmas, OUTPUT_DIR)

    print(f"\n[OK] All frequency analysis results saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
