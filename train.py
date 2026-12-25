import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("Telco-Customer-Churn.csv")
df = df.drop(columns="customerID")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
y = (df.pop("Churn") == "Yes").astype(int)
X = df

RAQAMLI = ["tenure", "MonthlyCharges", "TotalCharges"]
KATEGORIK = [c for c in X.columns if c not in RAQAMLI]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


def pipeline(clf):
    prep = ColumnTransformer([
        ("num", StandardScaler(), RAQAMLI),
        ("cat", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
    ])
    return Pipeline([("prep", prep), ("model", clf)])


nomzodlar = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced",
        n_jobs=-1, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}

natijalar = {}
for nom, clf in nomzodlar.items():
    p = pipeline(clf).fit(X_train, y_train)
    ehtimol = p.predict_proba(X_test)[:, 1]
    natijalar[nom] = (roc_auc_score(y_test, ehtimol), p)
    print(f"{nom:20s} ROC-AUC={natijalar[nom][0]:.4f} "
          f"PR-AUC={average_precision_score(y_test, ehtimol):.4f}")

eng_yaxshi = max(natijalar, key=lambda k: natijalar[k][0])
model = natijalar[eng_yaxshi][1]
print("Tanlangan model:", eng_yaxshi)
print(classification_report(y_test, model.predict(X_test), digits=4))

# Formada ko'rsatish uchun: kategoriyalar ro'yxati va raqamli ustunlar diapazoni
variantlar = {c: sorted(X[c].unique().tolist()) for c in KATEGORIK}
diapazon = {c: [float(X[c].min()), float(X[c].max())] for c in RAQAMLI}

joblib.dump(
    {
        "model": model,
        "ustunlar": list(X.columns),
        "raqamli": RAQAMLI,
        "variantlar": variantlar,
        "diapazon": diapazon,
        "nom": eng_yaxshi,
    },
    "model.joblib",
    compress=3,
)

test = X_test.copy()
test["y"] = y_test
misollar = {
    "ketadi": test[test.y == 1].head(5).drop(columns="y").to_dict(orient="records"),
    "qoladi": test[test.y == 0].head(5).drop(columns="y").to_dict(orient="records"),
}
with open("misollar.json", "w", encoding="utf-8") as f:
    json.dump(misollar, f, ensure_ascii=False)
print("Saqlandi: model.joblib, misollar.json")
