# Decisões de dados

> Registro das decisões tomadas após a EDA. Revisar antes da modelagem (Fase 3).

## 1. Identificadores

- Excluir `ID`: identificador sequencial, sem poder preditivo.
- `d` informativo = **23** atributos (o CSV tem 25 colunas: `ID` + 23 atributos + alvo).

## 2. Faltantes e duplicatas

- **0** valores faltantes e **0** duplicatas exatas; nenhuma imputação é necessária.
- Manter `SimpleImputer` no `Pipeline` por robustez, ajustado apenas no treino.

## 3. Tipos e codificação

- **Numéricas:** `LIMIT_BAL`, `AGE`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6`.
- **Nominais:** `SEX`, `EDUCATION`, `MARRIAGE` → one-hot com `handle_unknown="ignore"`.
- **Ordinais:** `PAY_0`, `PAY_2`–`PAY_6` → manter os códigos ordinais e documentar
  os valores `-2` e `0`, ausentes da legenda oficial.
- **Agrupar níveis raros/indocumentados:**
  - `EDUCATION`: `0` (n=11), `5` (n=173) e `6` (n=33) → "outros/desconhecido";
    avaliar também agrupar `4` (n=68).
  - `MARRIAGE`: `0` (n=30) → "outros/desconhecido".
- **Justificativa:** evitar dummies com poucas observações e coeficientes instáveis,
  especialmente em modelos lineares e SVM.

## 4. Outliers

- **Não remover automaticamente.** `BILL_AMT*` têm valores negativos (cerca de
  350–420 por coluna) e `PAY_AMT*` têm caudas pesadas (assimetria 10,9–19,9;
  curtose 174–820).
- Árvores são robustas; para modelos lineares/SVM, padronizar e regularizar.
- Testar `log1p` para `PAY_AMT*` nos modelos lineares, comparando com a versão bruta.
- Se houver remoção, fazer apenas no treino e documentar o critério.

## 5. Colinearidade

- `BILL_AMT1`–`BILL_AMT6`: correlações de Pearson entre **0,86 e 0,95**;
  VIF entre **13,8 e 27,6**.
- Para modelos lineares: usar L2/L1, avaliar agregação (média/soma) ou PCA.
- Para árvores: manter; a importância pode ser diluída entre variáveis
  correlacionadas (viés do MDI).
- Não fazer seleção de atributos olhando o conjunto de teste.

## 6. Particionamento

- Split **estratificado 60/20/20**, `seed=42`.
- Índices salvos em `reports/tables/split_indices.json` para reutilização.
- A base não tem coluna temporal por observação; não é possível split temporal.
  Essa limitação deve ser discutida no relatório.
- O conjunto de teste permanece intocado até a avaliação final (Fase 6).

## 7. Métricas e custos

- **Principais:** ROC-AUC e PR-AUC, por causa do desbalanceamento (22,12% positivos).
- **Secundárias:** F1, acurácia e custo esperado.
- **Custos:** `c_FP = 1`, `c_FN = 5`; limiar de Bayes
  `p* = c_FP / (c_FP + c_FN) = 1/6 ≈ 0,167`.
- A acurácia do baseline (0,811) é inflada pela classe majoritária; não deve ser
  usada sozinha para comparar modelos.

## 8. Baseline e gate

- Baseline ingênuo: classe majoritária/prior.
- Baseline linear: regressão logística com padronização, validação cruzada
  estratificada de 5 folds.
- **Gate aprovado:** acurácia 0,811; F1 ponderado 0,772; ROC-AUC 0,723;
  todos abaixo de 0,92.
- O gate é uma auditoria de elegibilidade do dataset; não é a avaliação final.

## 9. Pendências para a Fase 3

- Implementar o `ColumnTransformer` com as codificações acima.
- Definir o agrupamento exato de `EDUCATION`/`MARRIAGE`.
- Testar `log1p` para `PAY_AMT*` nos modelos lineares.
- Reutilizar os índices do split salvos.
- Adicionar testes de anti-vazamento (scaler/imputador ajustados só no treino).
