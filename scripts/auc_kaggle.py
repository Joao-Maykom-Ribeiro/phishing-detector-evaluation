"""ROC AUC e acurácia dos dois modelos salvos no teste do Kaggle (os 16.489 e-mails do split aleatório).

Reconstrói a divisão 80/20 dos notebooks 01 e 02 (mesma limpeza, stratify=label, random_state=42)
e aplica os modelos de models/: baseline (salvo pelo 01) e normalizado (salvo pelo 02).
Serve para pôr a AUC do Kaggle ao lado da AUC nos 205 e-mails reais (scripts/auc205.py, notebook 03, seção 4).

uso (da raiz do projeto):
  .venv/Scripts/python -I scripts/auc_kaggle.py .
"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "src"))   # o modelo normalizado referencia limpeza.normalizar_lote

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from limpeza import carregar_dados

SEED = 42
df = carregar_dados(ROOT / "data" / "raw")
_, te = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
y = te["label"].values
print(f"teste: {len(te):,} e-mails | {y.sum():,} phishing, {(y == 0).sum():,} legítimos")
assert (len(te), y.sum()) == (16489, 8570), "divisão diferente da dos notebooks 01/02"

for nome, arq in [("baseline", "tfidf_logreg_baseline"), ("normalizado", "tfidf_logreg_limpo")]:
    p = joblib.load(ROOT / "models" / f"{arq}.joblib").predict_proba(te["text"].tolist())[:, 1]
    yp = (p >= 0.5).astype(int)
    print(f"{nome:12s} ROC AUC {roc_auc_score(y, p):.4f} | acurácia (0,5) {(yp == y).mean():.4f} | "
          f"falso positivo {yp[y == 0].mean():.4f}")
