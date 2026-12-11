"""ROC AUC e acurácia nos 205 e-mails reais do PhishFuzzer (Manual, phishing × legítimo, sem spam).

Reproduz a seção 2.4 do notebook 03 com o mesmo gerador e a mesma ordem de sorteios, então dá os mesmos números:
- ROC AUC, acurácia e falso positivo no limiar 0,5, com IC de 95% (2.000 bootstraps estratificados);
- AUC sob acaso: faixa de 95% com rótulos embaralhados (5.000 permutações) e p-valor unilateral;
- melhor limiar escolhido nos próprios 205 (teto otimista, não desempenho esperado) e seleção de limiar por divisão
  repetida pela metade (repeated holdout, 200 repetições estratificadas). É só diagnóstico: o limiar dos modelos
  continua 0,5 e nada é ajustado nesses e-mails.

uso (da raiz do projeto):
  .venv/Scripts/python -I scripts/auc205.py .
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "src"))   # o modelo normalizado referencia limpeza.normalizar_lote

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEED = 42
ARQ = ROOT / "data" / "external" / "phishfuzzer" / "PhishFuzzer_emails_original_seed_v1.json"
SHA256 = "394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765"
assert hashlib.sha256(ARQ.read_bytes()).hexdigest() == SHA256, "arquivo diferente do verificado (ver README)"

pf = pd.DataFrame(json.loads(ARQ.read_text(encoding="utf-8")))
pv = pf[(pf["Source"] == "Manual") & (pf["Type"] != "Spam")].copy()
urls_txt = lambda v: " ".join(map(str, v)) if isinstance(v, list) else ""
pv["texto"] = ((pv["Subject"].fillna("").astype(str) + " " + pv["Body"].fillna("").astype(str)).str.strip()
               + " " + pv["URL"].map(urls_txt)).str.strip()
y = (pv["Type"] == "Phishing").astype(int).values
print(f"{len(y)} e-mails: {y.sum()} phishing, {(y == 0).sum()} legítimos")

modelos = {"baseline": "tfidf_logreg_baseline", "normalizado": "tfidf_logreg_limpo"}
probs = {n: joblib.load(ROOT / "models" / f"{a}.joblib").predict_proba(pv["texto"].tolist())[:, 1]
         for n, a in modelos.items()}


def melhor_limiar(y, p):
    cands = np.r_[np.unique(p), np.inf]
    accs = [((p >= c).astype(int) == y).mean() for c in cands]
    i = int(np.argmax(accs))
    return accs[i], cands[i]


rng = np.random.default_rng(SEED)   # mesma sequência do rng_pv do notebook 03
i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
ic = lambda v: f"[{np.quantile(v, .025):.3f}-{np.quantile(v, .975):.3f}]"
for nome, p in probs.items():
    boot_auc, boot_acc, boot_fp = [], [], []
    for _ in range(2000):
        idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        yp = (p[idx] >= 0.5).astype(int)
        boot_auc.append(roc_auc_score(y[idx], p[idx]))
        boot_acc.append((yp == y[idx]).mean())
        boot_fp.append(yp[y[idx] == 0].mean())
    acc_max, lim = melhor_limiar(y, p)
    metade = []
    for _ in range(200):
        m = np.zeros(len(y), bool)
        m[np.r_[rng.permutation(i1)[:len(i1) // 2], rng.permutation(i0)[:len(i0) // 2]]] = True
        _, c = melhor_limiar(y[m], p[m])
        metade.append(((p[~m] >= c).astype(int) == y[~m]).mean())
    perm = np.array([roc_auc_score(rng.permutation(y), p) for _ in range(5000)])
    auc = roc_auc_score(y, p)
    yp = (p >= 0.5).astype(int)
    print(f"\n{nome}")
    print(f"  ROC AUC               {auc:.3f} {ic(boot_auc)}")
    print(f"  AUC sob acaso (95%)   {np.quantile(perm, .025):.3f}-{np.quantile(perm, .975):.3f}"
          f" | p unilateral {(np.sum(perm >= auc) + 1) / (len(perm) + 1):.4f}")
    print(f"  acurácia (0,5)        {(yp == y).mean():.3f} {ic(boot_acc)}")
    print(f"  falso positivo (0,5)  {yp[y == 0].mean():.3f} {ic(boot_fp)}  ({yp[y == 0].sum()} de {(y == 0).sum()})")
    print(f"  melhor limiar         {acc_max:.3f} (limiar {lim:.2f}, escolhido nos 205: teto otimista)")
    print(f"  repeated holdout      {np.mean(metade):.3f} {ic(metade)}  (limiar escolhido numa metade, medido na outra)")
