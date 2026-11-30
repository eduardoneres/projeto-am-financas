# Pipeline de modelagem (Fases 4 a 6)

> Registro técnico das etapas `models`, `analysis` e `final` de `src/main.py`.
> Comandos e solução de problemas: `docs/execucao.md`.
> Particionamento, anti-vazamento e CV: `docs/protocolo_experimental.md`.
> Hipóteses pré-registradas: `docs/hipoteses.md`.

## 1. Organização do código

| Arquivo | Responsabilidade |
|---|---|
| `src/main.py` | CLI: `--stage protocol|models|analysis|final|all`, `--quick`, `--only`, `--force` |
| `src/projeto/config.py`, `data.py`, `eda.py` | leitura de `config.yaml` e da base, EDA e gate de sanidade (Fase 1) |
| `src/projeto/features.py` | agrupamento de níveis raros, `split_xy`, `ColumnTransformer` (aprendido só no treino) |
| `src/projeto/models.py` | pipelines e espaços de busca (`PARAM_SPACES`, `SEARCH_ITER`); **não treina** |
| `src/projeto/protocol.py` | split salvo, `make_search`, auditoria anti-vazamento |
| `src/projeto/train.py` | etapa `models`: Random Search, tabela de validação, campeão, salva modelos |
| `src/projeto/analysis.py` | etapa `analysis`: viés-variância, sensibilidade, curvas de aprendizado, checagem de hipóteses |
| `src/projeto/final.py` | etapa `final`: teste, calibração, limiar de Bayes, interpretabilidade |
| `src/projeto/evaluation.py` | métricas, bootstrap, calibradores, custo esperado, limiar de Bayes |
| `src/export_latex.py` | converte `reports/` em tabelas e figuras do Overleaf |

Cada modelo é um `Pipeline([("prep", ...), ("model", ...)])`, de modo que imputação, escala e
one-hot são ajustados só no treino (inclusive dentro de cada fold da CV).

## 2. Etapa `models` (Fase 4)

1. Lê treino e validação (o teste **não** é carregado).
2. Para cada modelo com espaço de busca, `RandomizedSearchCV` com CV estratificada de 5 folds,
   `scoring="roc_auc"`, número de configurações em `SEARCH_ITER` (perfil `--quick`: 2).
3. Registra, por modelo: AUC de CV (média e desvio), AUC de treino, AUC de validação, lacuna
   treino-validação, PR-AUC de validação, tempo de busca e de refit, melhores hiperparâmetros.
4. **Campeão** = maior ROC-AUC na validação (exclui o baseline). Também grava o melhor ensemble.
5. Salva cada modelo ajustado em `reports/models/<nome>.joblib` (não versionado).

**Saídas:** `validacao.csv`, `campeao.json`, `cv_<modelo>.csv` (resultados completos do Random Search).

## 3. Etapa `analysis` (Fase 4, cont.)

Usa só treino e validação. Cada análise sustenta uma parte da Seção 4.

| Análise | Método | Saída |
|---|---|---|
| Viés-variância | `B` réplicas bootstrap do treino (`B = 15` por padrão; opcional `bv: {n_boot: ...}` em `config.yaml`, que não consta no arquivo atual; `--quick` usa 3), previsão na validação | `vies_variancia.csv` |
| Sensibilidade | variar profundidade (CART), nº de árvores M (RF, XGBoost) e taxa η (XGBoost) mantendo os demais hiperparâmetros | `sweep_*.csv`, `sweep_*.png` |
| Curvas de aprendizado | logística L2, CART e campeão, 3 folds | `learning_curve.csv/.png` |
| Checagem de hipóteses | critérios 1 a 4 de `docs/hipoteses.md` calculados com os números | `checagem_hipoteses.json` |

**Decomposição empírica.** Com `p̄_i` a média das previsões das réplicas e `p_bi` a previsão da
réplica `b`, vale a identidade exata

`Brier médio = média_i (p̄_i − y_i)² + média_i Var_b(p_bi)`.

O 1º termo é **viés² + ruído irredutível** (com `y` observado não se separam) e o 2º é a variância.
A variância é aproximada por reamostragem do treino, não por novas amostras da população.
Essa ressalva deve constar na Seção 4 do relatório. A identidade é testada em
`tests/test_stages.py`.

## 4. Etapa `final` (Fases 5 e 6)

**Protocolo.** Esta é a única etapa que carrega o teste. Os calibradores e o limiar empírico são
ajustados na **validação**; o teste só mede o resultado. Ao final grava `teste_aberto.json`, e
reexecutar exige `--force`.

| Bloco | Método | Saída |
|---|---|---|
| Desempenho | ROC-AUC, PR-AUC, F1 (limiar 0,5), acurácia, Brier (se há probabilidade), IC 95% do AUC por bootstrap (1000 reamostras), latência de inferência | `teste.csv`, `custo_computacional.csv`, `roc_pr_teste.png` |
| Calibração | Platt e regressão isotônica ajustadas na validação; diagrama de confiabilidade e Brier no teste | `calibracao.json`, `calibracao.png` |
| Decisão (Risco de Bayes) | `p* = c_FP / (c_FP + c_FN)` (= 1/6 com 1 e 5); custo esperado por cliente com limiar 0,5, `p*`, limiar empírico, e comparação com a logística e o baseline | `decisao.json` |
| Checagem do critério 5 | o ganho de custo do campeão sobre a logística some após calibrar e usar `p*`? | `checagem_hipoteses.json` |
| Interpretabilidade | MDI (importância do modelo) vs MDA (permutação, na validação) vs \|coeficientes\| da logística L2, agregados por atributo original; PDP dos 2 atributos de maior MDA | `importancias.csv`, `importancias_mdi_mda.png`, `pdp_top2.png` |

## 5. Decisões técnicas e justificativas

| Decisão | Motivo |
|---|---|
| Métrica de seleção: ROC-AUC na validação | independe de limiar; fixada em `docs/hipoteses.md` antes dos experimentos |
| `PAY_*` como ordinais numéricos (padronizados na logística/SVM) | preserva a ordem dos atrasos; one-hot ficaria como experimento extra |
| One-hot só em `SEX`, `EDUCATION`, `MARRIAGE`, com níveis raros agrupados em "outros" | regra fixa da Fase 1, sem estatística aprendida |
| Escala só em logística e SVM | árvores não precisam; evita ajuste desnecessário |
| SVM RBF sem `predict_proba` | usa `decision_function`; probabilidades só via Platt (necessário para o limiar de Bayes) |
| Calibradores e limiar empírico na validação | o teste fica reservado para a medição final |
| Platt como calibração principal na decisão | paramétrica e estável; a isotônica é reportada para comparação |
| MDA calculada na validação | não usa o teste; mede dependência fora da amostra de treino |
| Importância de LightGBM por *gain* | comparável ao MDI de impureza; o padrão (*split*) conta divisões |
| PDP só em atributos não nominais | grade numérica; nominais exigiriam tratamento categórico |
| PDP sobre amostra de 4.000 linhas da validação, atributos numéricos convertidos para `float64` | a amostra limita o custo do PDP; a conversão para `float64` uniformiza os tipos numéricos antes de `PartialDependenceDisplay` |
| `BaggingClassifier` sem MDI | a classe não expõe `feature_importances_` |
| Gráficos de sensibilidade aceitam parâmetros numéricos e categóricos (inclusive `None`) | `max_depth=None` do CART entra como rótulo "None" no eixo |

## 6. Limitações conhecidas

- Base transversal sem data por cliente: não há split temporal nem teste de *drift*.
- A razão `c_FN / c_FP = 5` é hipótese de negócio, não dado.
- A variância da decomposição vem de bootstrap do treino (aproximação).
- Atributos sensíveis (`SEX`, `MARRIAGE`, `AGE`) usados no modelo; não há análise de equidade.

## 7. Do resultado ao relatório

`export_latex.py` gera `relatorio/tables/*.tex` e copia as figuras. O `relatorio/main.tex` usa
`\autotable` e `\figauto`: se o arquivo existir, entra; se não, aparece um esqueleto.
Cada `[TODO]` em vermelho é uma análise que o grupo precisa escrever com os números reais.
