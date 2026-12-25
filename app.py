import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

paket = joblib.load("model.joblib")
model = paket["model"]
USTUNLAR = paket["ustunlar"]
RAQAMLI = paket["raqamli"]
VARIANTLAR = paket["variantlar"]
DIAPAZON = paket["diapazon"]

with open("misollar.json", encoding="utf-8") as f:
    MISOLLAR = json.load(f)


@app.route("/")
def index():
    return render_template(
        "index.html", ustunlar=USTUNLAR, raqamli=RAQAMLI,
        variantlar=VARIANTLAR, diapazon=DIAPAZON,
    )


@app.route("/misollar")
def misollar():
    return jsonify(MISOLLAR)


@app.route("/tekshir", methods=["POST"])
def tekshir():
    malumot = request.get_json(force=True, silent=True) or {}
    try:
        chegara = float(malumot.pop("chegara", 0.5))
    except (TypeError, ValueError):
        return jsonify(xato="Chegara raqam bo'lishi kerak."), 400

    mijoz = {}
    for u in USTUNLAR:
        qiymat = malumot.get(u)
        if u in RAQAMLI:
            try:
                mijoz[u] = float(qiymat)
            except (TypeError, ValueError):
                return jsonify(xato=f"'{u}' maydoniga faqat raqam kiriting."), 400
        else:
            if qiymat not in VARIANTLAR[u]:
                return jsonify(xato=f"'{u}' maydoni noto'g'ri tanlangan."), 400
            mijoz[u] = qiymat

    qator = pd.DataFrame([mijoz])[USTUNLAR]
    ehtimol = float(model.predict_proba(qator)[0, 1])
    return jsonify(
        ehtimol=ehtimol,
        chegara=chegara,
        natija="ketadi" if ehtimol >= chegara else "qoladi",
    )


@app.route("/salomatlik")
def salomatlik():
    return "ok"


if __name__ == "__main__":
    app.run(debug=True)
