# Protocolo experimental e anti-vazamento

> **Fase 3.** Registro técnico da Seção 3 do relatório.
> **Execução:** `uv run python src/main.py --stage protocol`
> **Artefatos:** `reports/tables/protocol_summary.json` e
> `reports/tables/split_summary.csv`.
> **Escopo:** esta fase **não treina modelos**. Ela apenas fixa o split, a
> codificação, a validação cruzada e as garantias contra vazamento.

## 1. Objetivo

Garantir que todas as fases seguintes partam exatamente das mesmas partições da
Fase 1, que todo o pré-processamento seja ajustado apenas no treino e que o
conjunto de teste permaneça intocado até a avaliação final. O protocolo é
verificado por uma auditoria automática e por testes (`tests/test_protocol.py`).

## 2. Particionamento

- **Estratégia:** estratificada 60/20/20, `seed = 42`.
- **Fonte da verdade:** `reports/tables/split_indices.json`, gerado na Fase 1.
- **Leitura:** `load_splits` aplica `df.iloc[idx]` **preservando a ordem** dos
  índices salvos. Ordenar os índices mudaria os folds futuros da CV.
- **Validação:** os índices precisam ser inteiros, posicionais, sem duplicatas,
  disjuntos e cobrir todas as linhas; caso contrário, `load_splits` levanta
  `ValueError`.

| Partição | N | Positivos | Taxa | IC95% (Wilson) |
|---|---:|---:|---:|---|
| Treino | 18.000 | 3.982 | 22,12% | [21,52%; 22,73%] |
| Validação | 6.000 | 1.327 | 22,12% | [21,08%; 23,18%] |
| Teste | 6.000 | 1.327 | 22,12% | [21,08%; 23,18%] |

A base não possui coluna temporal por observação; portanto **não há split
temporal** e não é possível testar *lookahead bias* ou *drift*. Essa limitação
é discutida na Seção 2 e na conclusão do relatório.

**Política de uso:** treino para ajuste, validação para tuning e seleção,
teste aberto **uma única vez** na avaliação final. A Fase 3 lê o teste apenas
para metadados (N e taxa do alvo); ele não é transformado nem usado em
decisões.

## 3. Atributos e codificação

- **23 atributos informativos** (`d = 23`); `ID` excluído e alvo separado.
- **Numéricas (14):** `LIMIT_BAL`, `AGE`, `BILL_AMT1`–`BILL_AMT6`,
  `PAY_AMT1`–`PAY_AMT6`.
- **Ordinais (6):** `PAY_0`, `PAY_2`–`PAY_6`, mantidos como códigos; `-2` e `0`
  são documentados como níveis da legenda original.
- **Nominais (3):** `SEX`, `EDUCATION`, `MARRIAGE`.

**Agrupamento de níveis raros** (regra fixa da Fase 1, aplicada antes do split):

- `EDUCATION` {0, 4, 5, 6} → `outros` (n = 285 no total);
- `MARRIAGE` {0} → `outros` (n = 30);
- `MARRIAGE = 3` mantido (n = 188; taxa de inadimplência de 27,7%).

**Encoding resultante (30 colunas):**

| Grupo | Tratamento | Colunas |
|---|---|---:|
| Numéricas | imputação por mediana; escala só em logística/SVM | 14 |
| Ordinais | imputação por mediana; escala só em logística/SVM | 6 |
| `SEX` | one-hot | 2 |
| `EDUCATION` | one-hot após agrupamento | 4 |
| `MARRIAGE` | one-hot após agrupamento | 4 |
| **Total** | | **30** |

As nominais são convertidas para `str` antes do one-hot, garantindo categorias
homogêneas mesmo depois do agrupamento. O one-hot usa
`handle_unknown="ignore"`: um nível não visto no treino vira vetor de zeros em
vez de erro.

A base não tem valores faltantes; os imputadores são mantidos por robustez e
são ajustados apenas no treino.

## 4. Garantias contra vazamento

1. **Pipeline único:** cada modelo é `Pipeline([("prep", ...), ("model", ...)])`.
   O `fit` do pré-processamento ocorre dentro do `fit` do pipeline, apenas no
   treino.
2. **Sem `ID` e sem alvo em `X`:** `split_xy` usa exclusivamente as listas do
   `config.yaml`.
3. **Sem variáveis derivadas do alvo:** não há target encoding, WOE ou
   agregações que usem `y`.
4. **CV restrita ao treino:** `StratifiedKFold` é aplicada dentro do
   `RandomizedSearchCV` sobre `X_train`/`y_train`.
5. **Categoria nova não quebra:** `handle_unknown="ignore"` cobre níveis
   ausentes no treino.
6. **Teste intocado:** a Fase 3 não transforma o teste; a avaliação final é a
   única etapa que o utiliza.
7. **Reprodutibilidade:** o split vem de índices salvos; a CV usa `seed = 42`.

### Auditoria automática

`audit_leakage` ajusta o pré-processador no treino e verifica:

| Checagem | O que garante |
|---|---|
| `features_sem_id` | `ID` não entra em `X` |
| `features_sem_alvo` | alvo não entra em `X` |
| `d_informativo_23` | dimensionalidade informativa correta |
| `mesmas_colunas_treino_val` | treino e validação têm o mesmo esquema |
| `sem_nan_no_transform` | transformação não gera `NaN` |
| `dimensao_preservada` | treino e validação têm a mesma dimensão |
| `scaler_ajustado_no_treino` | médias do `StandardScaler` iguais às do treino |
| `onehot_ajustado_no_treino` | categorias do one-hot vêm só do treino |
| `dimensao_esperada` | 14 + 6 + 10 = 30 colunas |
| `nomes_de_colunas_unicos` | não há colunas duplicadas após o encoding |

Resultado da última execução: **10/10 checagens aprovadas**. O diagnóstico
registra a diferença entre as médias do treino e as médias de treino+validação
(481,29 para as numéricas e 0,0052 para as ordinais), evidência de que o scaler
não foi ajustado no conjunto completo.

## 5. Validação cruzada e otimização de hiperparâmetros

- **CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Métrica de seleção:** ROC-AUC (threshold-free e adequada ao
  desbalanceamento de 22,12%).
- **Busca:** `RandomizedSearchCV` com `refit=True`,
  `return_train_score=True`, `error_score="raise"` e `n_jobs=-1`.
- **Paralelismo:** os estimadores usam `n_jobs=1` internamente para evitar
  oversubscription quando a busca já paraleliza os folds.
- **Seleção:** o melhor modelo é escolhido na validação; o teste não participa.

### Orçamento de busca (perfil rápido, ~30 min no total)

| Modelo | `n_iter` | Espaço resumido |
|---|---:|---|
| `logreg_l2` | 12 | `C` log-uniforme \(10^{-3}\)–\(10^{2}\) |
| `logreg_l1` | 10 | `C` log-uniforme \(10^{-3}\)–\(10^{2}\) |
| `cart` | 12 | `max_depth`, `min_samples_leaf`, `criterion`, `ccp_alpha` |
| `svm_rbf` | 6 | `C` ∈ {0,1; 1; 10}, `gamma` ∈ {scale; 0,01; 0,03} |
| `bagging_cart` | 6 | `n_estimators`, `max_samples`, `max_features`, profundidade |
| `random_forest` | 8 | `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf` |
| `xgboost` | 12 | `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_lambda` |
| `lightgbm` | 10 | `n_estimators`, `num_leaves`, `learning_rate`, `min_child_samples`, `subsample`, `colsample_bytree` |

O dicionário `SEARCH_ITER_QUICK` (`n_iter = 2` por modelo) fica reservado para
testes de fumaça na Fase 4. O SVM é o modelo mais caro (\(O(N^2)\)); por isso
recebe menos configurações e `cache_size=2000`.

## 6. Reprodutibilidade

```bash
uv sync
uv run python src/main.py --stage protocol
uv run pytest -q
uv run ruff check .
```

- Versões exatas em `uv.lock`; Python fixado em `.python-version` (3.12).
- Seeds vêm de `config.yaml` (`seed: 42`).
- Artefatos: `reports/tables/protocol_summary.json` e
  `reports/tables/split_summary.csv`.
- Testes: 22 passando; `ruff` limpo.

## 7. Limitações do protocolo

- **Sem tempo:** o split estratificado não testa generalização temporal nem
  *drift*; a base é de Taiwan (2005) e a validade externa é limitada.
- **Validação única:** o tuning e a seleção usam o mesmo conjunto de validação;
  isso é aceitável para o escopo do projeto, mas introduz viés de seleção. O
  teste permanece como estimativa final não enviesada por essa escolha.
- **Sem *nested CV*:** o protocolo usa treino/validação/teste fixos, mais
  simples e compatível com o prazo; a limitação deve ser explicitada no
  relatório.
- **Custos assimétricos:** o protocolo não otimiza diretamente o custo; a
  decisão final usa o limiar de Bayes na Fase 5.
