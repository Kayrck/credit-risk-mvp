"""
Treina um RandomForest para detectar inadimplencia.
Execute: python models/train.py
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
import os

DATA_PATH = "data/carteira_sintetica.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# 1) carregar dados
df = pd.read_csv(DATA_PATH)

# 2) features e target
NUMERIC_FEATURES = ["idade", "renda", "saldo_medio", "qtde_transacoes", "ultimos_pagamentos_atrasados"]
TEXT_FEATURE = "texto_observacao"
TARGET = "inadimplente"

# 3) pré-processamento simples: tratar nulos (aqui apenas preencher com mediana)
df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].fillna(df[NUMERIC_FEATURES].median())

# 4) criar X,y - neste MVP vamos ignorar features textuais na modelagem numérica
X = df[NUMERIC_FEATURES].copy()
y = df[TARGET].values

# 5) split treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 6) normalizar
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7) treinar RandomForest
model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
model.fit(X_train_scaled, y_train)

# 8) previsões e métricas
y_proba = model.predict_proba(X_test_scaled)[:,1]
y_pred = model.predict(X_test_scaled)

metrics = {
    "roc_auc": roc_auc_score(y_test, y_proba),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1": f1_score(y_test, y_pred, zero_division=0),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
}

print("Métricas:", metrics)

# 9) salvar artefatos: modelo, scaler, features
joblib.dump(model, os.path.join(MODEL_DIR, "rf_model.joblib"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
joblib.dump(NUMERIC_FEATURES, os.path.join(MODEL_DIR, "features.joblib"))
print("Modelos salvos em", MODEL_DIR)
