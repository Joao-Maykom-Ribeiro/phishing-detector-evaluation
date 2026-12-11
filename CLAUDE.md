# CLAUDE.md

## Estado do projeto (atualizado em 2026-12-11)

**Conclusão: o modelo (TF-IDF + regressão logística) não funciona em e-mail real.** A análise está encerrada; o
próximo passo é de dados (e-mail legítimo recente, principalmente notificações automáticas), não de modelo.

Medidas finais. Todas estão nos notebooks ou nos scripts. "base" = `models/tfidf_logreg_baseline.joblib` (nb 01), o
modelo canônico do README; "normalizado" = `models/tfidf_logreg_limpo.joblib` (nb 02, variante 2):

| medida | base | normalizado | onde |
|---|---|---|---|
| teste do Kaggle (16.489), acurácia no limiar 0,5 | 99,22% | 99,03% | nb 01 / 02, `scripts/auc_kaggle.py` |
| teste do Kaggle (16.489), ROC AUC | 0,9995 | 0,9993 | idem |
| LOSO, Nazario (pior fonte) | 62,3% | 62,3% | nb 01 (base), nb 02 (normalizado) |
| LOSO, falso positivo médio (4 fontes com as 2 classes) | 11,1% | 9,9% | idem |
| 300 Manual (phishing+spam × legítimo), acurácia | 52,0% [46,7–57,7] | 53,3% [47,7–59,3] | nb 03 |
| 300 Manual, classificador "sempre phishing" | 66,0% | | nb 03 |
| 205 reais (phishing × legítimo), acurácia no limiar 0,5 | 59,5% [53,2–65,9] | 60,0% [53,7–65,9] | nb 03 §2.4, `scripts/auc205.py` |
| 205 reais, ROC AUC | 0,629 [0,550–0,704] | 0,644 [0,565–0,721] | idem |
| 205 reais, AUC sob acaso (rótulos embaralhados) | 0,42–0,58, p = 0,0010 | p = 0,0004 | idem |
| 205 reais, limiar por divisão repetida pela metade (repeated holdout, 200 rep.) | 57,6% [50,5–64,1] | 59,2% [52,4–65,1] | idem |
| 205 reais, melhor limiar (teto otimista, só diagnóstico) | 61,5% | 62,9% | idem |
| 205 reais, falso positivo nos legítimos | 59 de 102 (58%) | 61 de 102 (60%) | idem |

- Convenção única de margem de erro: **IC de 95% por bootstrap estratificado** (2.000 reamostragens), entre colchetes.
  Não usar "±x pontos".
- "Acaso" nos 205 é 50,2% (103/205, sempre phishing). Com spam (300), a referência é a constante de 66,0%.
- **Um só modelo se chama baseline / modelo base: o do nb 01 (liblinear).** A variante 1 do nb 02 se chama "texto cru"
  (mesmos dados, solver lbfgs) e não é o modelo base. Só a troca de solver muda o Nazario de 62,3% para 60,4%:
  diferenças de ~2 pontos neste projeto não são sinal, inclusive o +1,3 da normalização (está nas Limitações do README).
- Os números do repeated holdout vêm do RNG do nb 03; `scripts/auc205.py` repete a mesma sequência.
  Uma versão antiga do script dava 59,6% para o normalizado: está errada, o valor é 59,2%.

## Decidido

- **Os 300 e-mails `Source = "Manual"` do PhishFuzzer não entram no treino nem na escolha de limiar**, e as reescritas
  do PhishFuzzer geradas a partir deles também não. Só servem como teste. O limiar dos modelos é 0,5 e não é ajustado
  nesses e-mails. O "melhor limiar" e o repeated holdout do nb 03 §2.4 são só diagnóstico (mostram que
  nenhum limiar resolve) e não definem um ponto de operação. A §2.4 fica, abrindo com o aviso de que 61,5%/62,9%
  são teto otimista, não desempenho esperado.
- Na tabela do topo do README entram só: métricas no limiar 0,5, a estimativa por repeated holdout e a AUC.
  Nunca o "melhor limiar".
- Os 3.000 e-mails públicos do PhishFuzzer vêm das mesmas bases do treino: servem só de controle de código, não como teste externo.
- Nenhuma análise vive em pasta temporária: todo script que produz um número citado fica em `scripts/`.
- Notebooks não exibem texto de e-mail. Rodar `scripts/verificar_notebooks.py` (ver README) antes de publicar.
- Dados e modelos não são redistribuídos (`data/` e `models/` no `.gitignore`). PhishFuzzer: CC BY-NC 4.0.
- Datasets de phishing são lidos só como texto: nunca acessar links, renderizar HTML ou abrir anexos dos dados.

## Comandos

```bash
.venv/Scripts/python -I scripts/auc_kaggle.py .   # ~1 min
.venv/Scripts/python -I scripts/auc205.py .       # ~1 min
```
