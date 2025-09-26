"""
Pré-processamento para train_data (community_data.xlsx) e test_data.csv.
Responsável por:
- Carregar os datasets
- Separar X (steps) e y (labels)
- Criar representações: TF-IDF, tokenização BERT etc.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

def load_train_data(path: Path):
    """Carrega train_data (community_data.xlsx)"""
    df = pd.read_excel(path)
    return df["step"].astype(str), df["label"].astype(str)

def load_test_data(path: Path):
    """Carrega test_data (CSV)"""
    df = pd.read_csv(path)
    return df["step"].astype(str), df["label"].astype(str)

def build_tfidf(X_train, save_path: Path = None):
    """Treina TF-IDF e salva se save_path for passado"""
    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
    X_vec = vectorizer.fit_transform(X_train)
    if save_path:
        joblib.dump(vectorizer, save_path)
    return X_vec, vectorizer
