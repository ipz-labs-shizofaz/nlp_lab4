import os

from fake_news_classifier import main as classify_main
from frequency_analysis import main as freq_main
from news_scraper import main as scrape_main
from settings import DATA_DIR, OUTPUT_DIR
from unsupervised_clustering import main as cluster_main


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Web scraping
    print("Web Scraping (BBC News)")
    scrape_main()

    # Fake/Real Classification
    print("\nFake/Real News Classification (SVM)")
    classify_main()

    # Frequency Analysis
    print("\nFrequency & Probability Analysis")
    freq_main()

    # Unsupervised Clustering
    print("\nUnsupervised Clustering (K-Means)")
    cluster_main()

    print("\nALL DONE. Results in:")


if __name__ == "__main__":
    main()
