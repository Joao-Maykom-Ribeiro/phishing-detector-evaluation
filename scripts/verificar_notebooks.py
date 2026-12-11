"""Verifica se algum notebook contém texto de e-mail dos datasets (rodar antes de publicar o repositório).

uso (da raiz do projeto):
  .venv/Scripts/python -I scripts/verificar_notebooks.py data/raw \
      data/external/phishfuzzer/PhishFuzzer_emails_original_seed_v1.json notebooks/*.ipynb

Compara o código e todas as saídas de texto dos notebooks com todos os campos de texto dos datasets:
- trechos de corpo com >= 40 caracteres (janelas de 30 a cada 10, sem diferenciar maiúsculas/espaços);
- assunto/remetente inteiros (>= 15 caracteres);
- endereços de e-mail (inclusive no formato espaçado do Enron).
Coincidências inteiramente contidas na lista PERMITIDOS (textos inventados para o projeto e tokens
sem dado pessoal) são listadas, mas não reprovam. Imagens (gráficos) não são verificáveis por texto.
Sai com código 1 se encontrar qualquer ocorrência não permitida."""
import sys, json, re, html
from pathlib import Path
import pandas as pd

W, PASSO = 30, 10          # janelas de 30 chars a cada 10 → detecta qualquer trecho exibido com >= 40 chars
MIN_CAMPO_CURTO = 15       # assuntos/remetentes inteiros com >= 15 chars

norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
EMAIL_ESP = re.compile(r"[\w-]+(?: \. [\w-]+)* @ [\w-]+(?: \. [\w-]+)+")
TAG = re.compile(r"<[^>]+>")


def texto_notebook(p):
    nb = json.load(open(p, encoding="utf-8"))
    partes, imagens = [], 0
    for c in nb["cells"]:
        partes.append("".join(c["source"]))
        for o in c.get("outputs", []):
            partes.append("".join(o.get("text", "")))
            d = o.get("data", {})
            partes.append("".join(d.get("text/plain", "")))
            partes.append(html.unescape(TAG.sub(" ", "".join(d.get("text/html", "")))))
            partes.append("".join(d.get("text/markdown", "")))
            partes.append("".join(o.get("traceback", [])))
            imagens += sum(k.startswith("image/") for k in d)
    return norm(" ".join(partes)), imagens


def registros():
    raw = Path(sys.argv[1])
    for f in sorted(raw.glob("*.csv")):
        d = pd.read_csv(f)
        for col in d.columns:
            if col in ("label", "urls", "date"):
                continue
            for v in d[col].dropna():
                yield f.name, col, str(v)
    for r in json.load(open(sys.argv[2], encoding="utf-8")):
        for col in ("Subject", "Body", "Sender"):
            if r.get(col):
                yield "PhishFuzzer", col, str(r[col])
        for u in r.get("URL") or []:
            yield "PhishFuzzer", "URL", str(u)


# Textos escritos para o projeto (exemplos inventados) e tokens sem dado pessoal que coincidem com os dados
PERMITIDOS = [norm(s) for s in [
    "Your account has been suspended. Click here to verify your password immediately: http://secure-login.example.com",
    "Hi team, attached are the notes from today's meeting. Let me know if I missed anything.",
    "Dear friend, I am the next of kin of a deceased client with a fund of $10,500,000 that I need to transfer abroad.",
    "Your Netflix payment failed. Update your billing details within 24 hours to avoid suspension.",
]] + [
    # token do rodapé da lista SpamAssassin (tabela de marcadores do 02), com os espaços que o separam
    # das palavras vizinhas; fica fora do norm() porque ele removeria esses espaços
    " deathtospamdeathtospamdeathtospam ",
]
permitido = lambda j: any(j in p for p in PERMITIDOS)

nbs = {Path(p).name: texto_notebook(p) for p in sys.argv[3:]}
shingles = {n: {t[i:i + W] for i in range(len(t) - W + 1)} for n, (t, _) in nbs.items()}
end_nb = {n: set(EMAIL.findall(t)) | {e.replace(" ", "") for e in EMAIL_ESP.findall(t)} for n, (t, _) in nbs.items()}

achados = {n: [] for n in nbs}
excecoes = {n: {} for n in nbs}
end_dados, n_reg = set(), 0
for fonte, col, val in registros():
    n_reg += 1
    v = norm(val)
    end_dados.update(EMAIL.findall(v))
    end_dados.update(e.replace(" ", "") for e in EMAIL_ESP.findall(v))
    janelas = [v[i:i + W] for i in range(0, max(1, len(v) - W + 1), PASSO)] if len(v) >= W else []
    for n, (t, _) in nbs.items():
        hits = [j for j in janelas if j in shingles[n]]
        if hits and all(permitido(j) for j in hits):
            excecoes[n][hits[0]] = excecoes[n].get(hits[0], 0) + 1
        elif hits:
            achados[n].append((fonte, col, "trecho: " + next(j for j in hits if not permitido(j))))
        elif col.lower() in ("subject", "sender", "receiver") and len(v) >= MIN_CAMPO_CURTO and v in t:
            achados[n].append((fonte, col, "campo inteiro"))

print(f"registros verificados: {n_reg:,} | endereços de e-mail distintos nos dados: {len(end_dados):,}")
falhou = False
for n, (t, imgs) in nbs.items():
    ends = sorted(end_nb[n] & end_dados)
    print(f"\n{n}: {len(t):,} chars de texto verificados, {imgs} imagens (não verificáveis por texto)")
    print(f"  trechos/campos de e-mail encontrados: {len(achados[n])}")
    for j, k in excecoes[n].items():
        print(f"    (permitido) {k} registro(s) contêm '{j}', que está num texto inventado/token permitido")
    for a in achados[n][:10]:
        print("    ", a)
    print(f"  endereços de e-mail no notebook: {sorted(end_nb[n])}")
    print(f"  ...que existem nos dados: {ends}")
    falhou |= bool(achados[n] or ends)
print("\nRESULTADO:", "FALHOU" if falhou else "OK: nenhum texto de e-mail dos datasets nos notebooks")
sys.exit(1 if falhou else 0)
