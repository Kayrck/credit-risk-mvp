from flask import Flask, render_template, jsonify, request
import pandas as pd
from models.predict import predict_proba_row
from app.utils import explain_text_with_openai
import joblib
import os

app = Flask(__name__, template_folder="templates", static_folder="static")

DATA_PATH = "data/carteira_sintetica.csv"
df = pd.read_csv(DATA_PATH)

FEATURES = joblib.load("models/features.joblib")

@app.route("/")
def index():
    q = request.args.get("q", "")
    risk_filter = request.args.get("risk", "")  
    df_view = df.copy()

    if q:
        df_view = df_view[df_view["texto_observacao"].str.contains(q, case=False, na=False)]

    from models.predict import model, scaler
    X = df_view[FEATURES]
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]
    df_view = df_view.assign(probabilidade=probs)

    if risk_filter == "high":
        df_view = df_view[df_view["probabilidade"] >= 0.5]

    return render_template("index.html", clientes=df_view.to_dict(orient="records"))


@app.route("/api/chart")
def api_chart():
    from models.predict import model, scaler
    X = df[FEATURES]
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]
    df2 = df.assign(probabilidade=probs)

    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
    counts = (
        pd.cut(df2["probabilidade"], bins=bins, labels=labels, include_lowest=True)
        .value_counts()
        .reindex(labels)
        .fillna(0)
        .astype(int)
    )

    return jsonify({"labels": labels, "counts": counts.tolist()})


# detalhe de cliente
@app.route("/client/<int:cliente_id>")
def client_detail(cliente_id):
    row = df[df["cliente_id"] == cliente_id]
    if row.empty:
        return "Cliente não encontrado", 404
    row = row.iloc[0]

    pred = predict_proba_row(row)

    if isinstance(pred, (float, int)):
        contribs = {}
        prob = float(pred)
    elif isinstance(pred, dict):
        contribs = pred.get("contribuicoes", {})
        prob = float(pred.get("probabilidade", 0))
    else:
        contribs = {}
        prob = 0.0

    openai_explanation = explain_text_with_openai(row["texto_observacao"], prob)

    return render_template(
        "client.html",
        client=row.to_dict(),
        probabilidade=prob,
        explicacao_ia=openai_explanation,
        contribuicoes=contribs, 
    )

if __name__ == "__main__":
    app.run(debug=True)
