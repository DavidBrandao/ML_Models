"""
Avaliação final no test_data.
Responsável por:
- Carregar modelos salvos
- Avaliar no test_data
- Gerar métricas + gráficos
"""

import joblib
import pandas as pd
from sklearn.metrics import classification_report

def evaluate_model(model_path, X_test, y_test):
    model = joblib.load(model_path)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    return report
