# Seção 3 — Protocolo experimental e validação estatística (rascunho)

> Rascunho para conversão em LaTeX na Fase 8. Números gerados por
> `uv run python src/main.py --stage protocol`; artefatos em
> `reports/tables/protocol_summary.json` e `reports/tables/split_summary.csv`.
> A Seção 3 não apresenta resultados de modelos; isso é feito na Seção 4.

## 3.1 Esquema de particionamento

A base foi dividida em três partições disjuntas, com **estratificação pelo
alvo** e `seed = 42`: 60% para treino (\(N_{\text{tr}} = 18.000\)), 20% para
validação (\(N_{\text{val}} = 6.000\)) e 20% para teste
(\(N_{\text{te}} = 6.000\)). A estratificação preserva a prevalência de
inadimplência em todas as partições (22,12%; Tabela
`reports/tables/split_summary.csv`), evitando que a variabilidade amostral da
classe minoritária contamine a comparação entre modelos.

Os índices de cada partição foram salvos em
`reports/tables/split_indices.json` e são reutilizados por posição
(`df.iloc[idx]`), preservando a ordem original. Isso garante que o tuning, a
seleção e a avaliação final usem exatamente as mesmas observações. A base não
possui coluna temporal por observação; portanto, **não foi possível adotar um
particionamento temporal** capaz de testar *lookahead bias* ou mudança de
regime. Essa limitação é retomada na discussão de validade externa.

O treino é usado para ajustar os modelos e a validação para tuning e seleção.
O teste permanece intocado até a avaliação final: ele é lido apenas para
metadados (tamanho e taxa do alvo) e não participa de nenhuma decisão de
modelagem.

## 3.2 Garantia contra vazamento de dados

Todo o pré-processamento — imputação, padronização e one-hot — está dentro de
um `Pipeline`, imediatamente antes do estimador. Assim, o `fit` das
transformações ocorre apenas no treino, e a validação e o teste são apenas
transformados com os parâmetros aprendidos no treino. As variáveis nominais
(`SEX`, `EDUCATION`, `MARRIAGE`) usam one-hot com
`handle_unknown="ignore"`, de modo que um nível ausente no treino não quebra a
inferência.

O `ID` foi excluído, e `X` contém somente os 23 atributos informativos
declarados no `config.yaml`; o alvo é mantido separado. Não há *target
encoding*, WOE ou qualquer atributo derivado do desfecho. A validação cruzada
é aplicada **dentro do treino** (`StratifiedKFold`, 5 folds, `shuffle=True`,
`seed=42`), nunca sobre treino+validação ou sobre o teste.

Uma auditoria automática (`audit_leakage`) ajusta o pré-processador no treino e
verifica dez invariantes: ausência de `ID` e do alvo em `X`, dimensionalidade
correta, mesmo esquema entre treino e validação, ausência de `NaN`, dimensão
preservada, médias do `StandardScaler` iguais às do treino, categorias do
one-hot provenientes apenas do treino, dimensionalidade esperada após o
encoding e unicidade dos nomes de colunas. A última execução aprovou **10/10**
checagens. O diagnóstico também registra que as médias do scaler diferem das
médias de treino+validação (481,29 nas numéricas e 0,0052 nas ordinais),
evidência de que o ajuste não usou o conjunto completo.

Após o agrupamento de níveis raros (`EDUCATION` {0,4,5,6} e `MARRIAGE` {0} →
`outros`), os 23 atributos originais geram **30 colunas** após o encoding:
14 numéricas, 6 ordinais e 10 dummies (2 de `SEX`, 4 de `EDUCATION`, 4 de
`MARRIAGE`).

## 3.3 Otimização de hiperparâmetros

A busca usa `RandomizedSearchCV` com validação cruzada estratificada de 5
folds no treino, `scoring="roc_auc"`, `refit=True` e `return_train_score=True`.
A escolha da ROC-AUC como critério de seleção se justifica por ser
*threshold-free* e menos sensível ao desbalanceamento do que a acurácia; as
métricas de decisão (F1 e custo esperado) são aplicadas depois, no limiar de
Bayes.

Para cada família, o espaço de busca reflete as premissas da Seção 2:

- **Logística L2/L1:** `C` log-uniforme entre \(10^{-3}\) e \(10^{2}\);
- **CART:** `max_depth`, `min_samples_leaf`, `criterion` e `ccp_alpha`;
- **SVM RBF:** `C` e `gamma`, com poucas configurações por causa do custo
  \(O(N^2)\);
- **Bagging/RF:** número de árvores, profundidade, `max_features` e
  `min_samples_leaf`;
- **Boosting (XGBoost/LightGBM):** número de árvores, profundidade/folhas,
  `learning_rate`, subsampling e regularização.

O orçamento é dimensionado para cerca de 30 minutos de execução: 6 a 12
iterações por modelo, com menos iterações no SVM e nos ensembles mais caros.
Os estimadores usam `n_jobs=1` internamente para não competir com o
paralelismo dos folds (`n_jobs=-1` na busca). O melhor modelo é escolhido
**na validação**; o teste é aberto uma única vez na avaliação final.

## 3.4 Reprodutibilidade

O ambiente é fixado por `uv.lock` e `.python-version` (Python 3.12); todas as
seeds vêm de `config.yaml`. O protocolo é reproduzível por
`uv run python src/main.py --stage protocol`, e as garantias acima são
verificadas por `uv run pytest -q` (22 testes) e `uv run ruff check .`.
