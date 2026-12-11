# Phishing: por que 99% de acurácia não significa nada

Treinei um classificador de phishing, cheguei a 99,2% de acurácia e descobri que
ele não funciona. Este repositório é o registro dessa descoberta - cada etapa em
que a forma de medir ficou mais honesta e o número caiu.

| como eu medi | acurácia | ROC AUC | falso positivo nos legítimos |
|---|---|---|---|
| teste interno do Kaggle, divisão aleatória (16.489 e-mails) | 99,2% | 0,9995 | 0,9% |
| leave-one-source-out (cada uma das seis coleções) | 62,3-99,4% | 0,93-0,99 | 11,1% (média) |
| 300 e-mails reais do PhishFuzzer (phishing e spam × legítimo) | **52,0%** [46,7-57,7] | 0,50 [0,43-0,57] | **58%** |
| 205 e-mails reais, só phishing × legítimo | 59,5% [53,2-65,9] | 0,63 [0,55-0,70] | 58% |
| 205 e-mails reais, limiar por divisão repetida pela metade (*repeated holdout*) | 57,6% [50,5-64,1] | - | - |

Todos os números são do mesmo modelo: o modelo base (TF-IDF + regressão logística) salvo pelo notebook 01, com limiar
0,5 exceto na última linha. **Entre colchetes, intervalo de confiança de 95%** por bootstrap estratificado (2.000
reamostragens): é a única margem de erro usada neste texto. No leave-one-source-out, o pior caso é o Nazario (phishing de
2015-2022, 62,3%); falso positivo e AUC só existem para as quatro coleções que têm as duas classes. Na última linha, o
limiar é escolhido numa metade dos 205 e medido na outra, 200 repetições: ajustar o limiar não melhora o resultado. A ROC AUC é a chance de, num par sorteado com um phishing e um legítimo, o modelo dar nota
maior ao phishing: 0,5 é o acaso.

Um classificador constante que marca todo e-mail como phishing acerta 66,0% nesses mesmos 300 e-mails - mais que o modelo.

Nos 300 e-mails reais, 58% dos e-mails legítimos foram marcados como phishing.

## O que eu fiz

TF-IDF com regressão logística sobre um dataset público de ~80 mil e-mails,
combinado de seis coleções. Três notebooks: treino e análise de termos,
normalização de texto, e teste externo num conjunto que o modelo nunca viu.

## O que eu encontrei

**1. Os 99,2% eram vazamento.** Os termos de maior peso não eram verify, urgent
ou password - eram enron, vince e louise, puxando para "legítimo", e os anos
2004 e 2005, puxando para "phishing" (2001, 2007 e 2008 puxam para "legítimo"). O
modelo não aprendeu a reconhecer golpe. Aprendeu a reconhecer de qual coleção o
e-mail veio.

**2. O leave-one-source-out revela o tamanho do problema.** Treinando em cinco
coleções e testando na sexta, a acurácia do modelo base fica entre 84,7% (Enron) e
99,4% (Nigerian_Fraud) nas coleções antigas - e no Nazario, o corpus de phishing mais
recente, cai para 62,3%.

**3. Em e-mail real, o modelo é inútil.** 52% em 300 e-mails anotados à mão, com
58% de falso positivo nos legítimos. Normalizar o texto (trocar endereços, URLs e
números por marcadores) rendeu 1,3 ponto (53,3%), dentro do intervalo de confiança
de 95% do modelo base (46,7-57,7%).

## Por que isso aconteceu

O phishing do dataset de treino é, em grande parte, spam dos anos 2000: loteria,
príncipe nigeriano, Viagra. O phishing de hoje é curto, imita uma marca e pede
uma credencial. E o lado legítimo do dataset é quase todo CEAS_08 (44%, de 2008)
e Enron (40%, correio corporativo de 2001). O modelo aprendeu a separar "e-mail de empresa americana de 2001" de "spam
de 2004" - uma tarefa que ele cumpre com 99% e que não é a tarefa.

## Limitações

O teste externo tem 300 e-mails. Um resultado de 52% quer dizer algo entre 46,7% e
57,7% (o intervalo de confiança de 95% da tabela). Serve para distinguir "funciona" de "não funciona", não para comparar duas
versões que diferem em três pontos.

Trocar só o solver da regressão logística (liblinear no modelo base do notebook 01, lbfgs na variante "texto cru" do
notebook 02, com os mesmos dados) muda o Nazario no leave-one-source-out de 62,3% para 60,4%, quase 2 pontos.
Diferenças dessa ordem neste projeto não são sinal, e isso inclui o ganho de 1,3 ponto da normalização.

## Reproduzir

scripts/verificar_notebooks.py confere que nenhum notebook publicado contém texto
de e-mail dos datasets. As somas de verificação dos arquivos usados estão na
seção de dados. Os dados não são redistribuídos aqui.

### Instalação

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
```

### Execução

```bash
cd notebooks
../.venv/Scripts/jupyter lab            # interativo
# ou, de ponta a ponta:
../.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace 01_eda_baseline.ipynb
```

Ordem: 01 → 02 → 03. O 02 treina 28 modelos (cerca de 35 min). Para um teste rápido numa amostra: `NB_FRAC=0.05 jupyter nbconvert --execute ...`.
O 03 precisa dos modelos salvos pelos notebooks 01 e 02.

Dois scripts conferem, com os modelos salvos, os números da tabela de AUC das conclusões do 03:

```bash
.venv/Scripts/python -I scripts/auc_kaggle.py .   # AUC e acurácia no teste do Kaggle (16.489 e-mails)
.venv/Scripts/python -I scripts/auc205.py .       # AUC, acaso e limiar nos 205 reais (= seção 2.4 do 03)
```

Antes de publicar, confira os notebooks:

```bash
.venv/Scripts/python -I scripts/verificar_notebooks.py data/raw \
  data/external/phishfuzzer/PhishFuzzer_emails_original_seed_v1.json notebooks/*.ipynb
```

## Dados

- Dataset de treino: Kaggle, CC BY-SA 4.0 (atribuição no notebook 01)
- Teste externo: PhishFuzzer, Tóth et al., CC BY-NC 4.0 - uso não comercial.
  Citação completa em CITATION.md.

**Nenhum dataset é redistribuído neste repositório.** `data/` e `models/` estão no `.gitignore`. Baixe os dados das fontes originais
e respeite as licenças delas.

Os modelos treinados (`models/`) também não são versionados: rodar os notebooks 01 e 02, nessa ordem, os regenera,
junto com as tabelas de leave-one-source-out que o notebook 03 lê.

### Treino: Phishing Email Dataset (Kaggle, CC BY-SA 4.0)

Naser Abdullah Alam (Kaggle, 2024), [naserabdullahalam/phishing-email-dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset).
Reúne os corpora CEAS-08, Enron, Ling-Spam, Nazario, Nigerian Fraud e SpamAssassin.

Credenciais do Kaggle: salve o token em `~/.kaggle/access_token` (ou `~/.kaggle/kaggle.json` no formato antigo).
Nunca coloque o token dentro da pasta do projeto.

```bash
.venv/Scripts/kaggle datasets download -d naserabdullahalam/phishing-email-dataset -p data/raw --unzip
```

SHA-256 dos seis arquivos usados (o `phishing_email.csv`, já fundido, não é usado):

```
22375e7d5f5a8229dbe987914ee9b3705656c590038662a7df6054629b376074  CEAS_08.csv
99933d3233510cf5dc2ee7768ddc609425cb8002bf5d7691d9a7157ffa5fd318  Enron.csv
c133792260f18b251e9377b9cb31bef226322af6dc0d79841f61c67489929eca  Ling.csv
b8fbc4158fbdfaff1ed98584c43d72e283c6352d7ade4d457d34c1d79488d184  Nazario.csv
f5d6930763cae6feeae6484131c79655a7440abbb97d6f51eab757aea4e6ab4b  Nigerian_Fraud.csv
3bfe8f8abff89f69a98456be50413c2fcb20a476141116dd84ee1507b980c00e  SpamAssasin.csv
```

### Teste externo: PhishFuzzer (CC BY-NC 4.0, só uso não comercial)

Só o arquivo de e-mails originais, e dele só os 300 e-mails da coleção privada (`Source = "Manual"`), **apenas como teste**,
nunca no treino. O arquivo é fixado num commit e conferido por SHA-256 (o notebook 03 recusa um arquivo diferente):

```bash
mkdir -p data/external/phishfuzzer
curl -L -o data/external/phishfuzzer/PhishFuzzer_emails_original_seed_v1.json \
  https://raw.githubusercontent.com/DataPhish/PhishFuzzer/2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5/PhishFuzzer_emails_original_seed_v1.json
# SHA-256 esperado: 394d542e27dcef57321bc69f0f93b03e5965531f616eb3d3c79416cc60a30765
```

### Segurança ao lidar com os dados

Datasets de phishing contêm links e endereços reais de campanhas maliciosas. Neste projeto, os e-mails são lidos só como
texto (CSV/JSON). Nenhum link de dentro dos dados é acessado, nenhum HTML é renderizado e nenhum anexo é extraído.

## Próximo passo

O gargalo não é o modelo, é o dado: falta e-mail legítimo recente. Notificações
automáticas atuais, mantidas localmente e fora deste repositório.
