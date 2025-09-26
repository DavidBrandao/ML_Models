"""
Treinamento de modelos ML/NN/Transformers com GridSearchCV + 5-fold CV.
Responsável por:
- Definir os modelos
- Executar GridSearchCV
- Medir métricas + tempos
- Salvar modelos e hiperparâmetros
"""

from pathlib import Path
import time
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# placeholders para outros modelos (XGB, LGBM, CB, LSTM, DistilBERT)

def train_logreg(X, y, outdir: Path):
    """Exemplo: treina Logistic Regression com GridSearchCV"""
    param_grid = {"C": [0.1, 1, 10]}
    model = LogisticRegression(max_iter=500)
    gs = GridSearchCV(model, param_grid, cv=5, scoring="f1_macro", n_jobs=-1)
    start = time.time()
    gs.fit(X, y)
    train_time = time.time() - start

    joblib.dump(gs.best_estimator_, outdir / "logreg_model.pkl")
    (outdir / "logreg_params.json").write_text(str(gs.best_params_))

    return {
        "Model": "LogReg",
        "Accuracy": gs.best_score_,
        "TrainTime": train_time
    }
