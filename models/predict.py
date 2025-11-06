# models/predict.py
"""
Funções utilitárias de predição e explicação leve por cliente.
"""
import joblib
import numpy as np
import pandas as pd

MODEL_DIR = "models"

model = joblib.load(f"{MODEL_DIR}/rf_model.joblib")
scaler = joblib.load(f"{MODEL_DIR}/scaler.joblib")
FEATURES = joblib.load(f"{MODEL_DIR}/features.joblib")  # lista de nomes

def predict_proba_row(row: pd.Series):
    """
    row: pd.Series contendo as FEATURES (mesmos nomes que FEATURES)
    retorna: dict com probabilidade, class, e contribuições por feature.
    """
    X = row[FEATURES].values.reshape(1, -1)
    X_scaled = scaler.transform(X)
    proba = model.predict_proba(X_scaled)[:,1][0]
    pred = int(proba >= 0.5)

    # método simples de contribuição:
    # normaliza X_scaled (já padronizado) e multiplica pelas importâncias
    importances = model.feature_importances_
    contributions = (np.abs(X_scaled[0]) * importances)
    # normalizar contribuições para soma 1
    if contributions.sum() > 0:
        contrib_norm = contributions / contributions.sum()
    else:
        contrib_norm = contributions

    contrib_map = dict(zip(FEATURES, contrib_norm.tolist()))

    return {
        "probabilidade": float(proba),
        "predicao": int(pred),
        "contribuicoes": contrib_map
    }

# teste rápido se executado diretamente
if __name__ == "__main__":
    import pandas as pd
    df = pd.read_csv("data/carteira_sintetica.csv")
    sample = df.iloc[0]
    print(predict_proba_row(sample))
