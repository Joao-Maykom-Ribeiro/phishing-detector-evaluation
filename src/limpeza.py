"""Carga do dataset e remoção de artefatos de corpus para detecção de phishing.

Duas etapas, aplicáveis separadamente:

1. ``normalizar``: regras fixas (sem ajuste a dados). E-mails, URLs e tokens com
   dígitos (anos, telefones, IDs, hashes) viram marcadores genéricos. Inclui as
   formas "espaçadas" dos corpora Enron/Ling (``http : / / www . x . com``).
2. ``marcadores_de_corpus``: ajustada nos dados de TREINO. Encontra tokens que,
   dentro de uma mesma classe, aparecem quase só em uma fonte. Eles identificam
   a origem, não o phishing. A lista vira ``stop_words`` do TF-IDF.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

FONTES = ["CEAS_08", "Enron", "Ling", "Nazario", "Nigerian_Fraud", "SpamAssasin"]

# Mesmo pré-processamento do TF-IDF, para a lista de marcadores casar com os tokens dele.
TOKEN_PATTERN = r"(?u)\b\w\w+\b"
STRIP_ACCENTS = "unicode"


def carregar_dados(raw_dir: str | Path) -> pd.DataFrame:
    """Junta as 6 fontes, cria ``text`` = assunto + corpo, remove vazios, duplicatas
    exatas e textos com rótulos conflitantes."""
    raw_dir = Path(raw_dir)
    df = pd.concat(
        [pd.read_csv(raw_dir / f"{f}.csv").assign(source=f) for f in FONTES],
        ignore_index=True,
    )
    df["text"] = (df["subject"].fillna("") + " " + df["body"].fillna("")).str.strip()
    df = df[df["text"].str.len() > 0]
    conflito = df.groupby("text")["label"].nunique().loc[lambda s: s > 1].index
    return df[~df["text"].isin(conflito)].drop_duplicates("text").reset_index(drop=True)


# --- 1. Normalização -------------------------------------------------------
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_EMAIL_ESPACADO = re.compile(r"[\w-]+(?: \. [\w-]+)* @ [\w-]+(?: \. [\w-]+)+")
_URL = re.compile(r"(?:(?:https?|ftp)://|www\.)\S+", re.I)
_URL_ESPACADO = re.compile(
    r"(?:(?:https?|ftp) : / / |www \. )[\w~-]+(?: ?[./:?=&%#~] ?[\w~-]+)*", re.I
)
_COM_DIGITO = re.compile(r"\b\w*\d\w*\b")
_SUBLINHADOS = re.compile(r"_{2,}")


def normalizar(texto: str) -> str:
    t = _EMAIL_ESPACADO.sub(" emailaddr ", texto)
    t = _EMAIL.sub(" emailaddr ", t)
    t = _URL_ESPACADO.sub(" urladdr ", t)
    t = _URL.sub(" urladdr ", t)
    t = _COM_DIGITO.sub(" numtok ", t)
    t = _SUBLINHADOS.sub(" ", t)
    return t


def normalizar_lote(textos) -> list[str]:
    """Versão para ``FunctionTransformer`` (precisa ser função de módulo para o pickle)."""
    return [normalizar(t) for t in textos]


# --- 2. Marcadores de corpus -----------------------------------------------
def marcadores_de_corpus(
    textos,
    labels,
    sources,
    classes=(0,),
    limiar: float = 0.9,
    taxa_min: float = 0.005,
    min_df: int = 20,
) -> pd.DataFrame:
    """Tokens concentrados em uma única fonte dentro da mesma classe.

    Para cada classe em ``classes`` e cada token, calcula a fração de e-mails de cada
    fonte (daquela classe) que contém o token. Normalizar por fonte evita que fontes
    grandes dominem. É marcador se a fonte de maior taxa concentrar ``>= limiar`` da
    soma das taxas e a taxa dela for ``>= taxa_min``.

    Retorna um DataFrame (token, classe, fonte, concentracao, taxa) ordenado por taxa.
    """
    labels, sources = np.asarray(labels), np.asarray(sources)
    cv = CountVectorizer(binary=True, min_df=min_df, token_pattern=TOKEN_PATTERN,
                         strip_accents=STRIP_ACCENTS, lowercase=True)
    X = cv.fit_transform(textos)
    vocab = cv.get_feature_names_out()
    linhas = []
    for c in classes:
        fontes = [s for s in np.unique(sources) if ((sources == s) & (labels == c)).any()]
        if len(fontes) < 2:  # sem comparação possível
            continue
        taxas = np.vstack([
            np.asarray(X[(sources == s) & (labels == c)].mean(axis=0)).ravel() for s in fontes
        ])
        conc = taxas.max(0) / (taxas.sum(0) + 1e-12)
        sel = np.where((conc >= limiar) & (taxas.max(0) >= taxa_min))[0]
        arg = taxas.argmax(0)
        linhas += [(vocab[i], c, fontes[arg[i]], conc[i], taxas.max(0)[i]) for i in sel]
    out = pd.DataFrame(linhas, columns=["token", "classe", "fonte", "concentracao", "taxa"])
    return out.sort_values("taxa", ascending=False).reset_index(drop=True)
