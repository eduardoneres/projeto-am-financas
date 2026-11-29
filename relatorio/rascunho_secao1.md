# Seção 1 — Contextualização, sanidade dos dados e baseline (rascunho)

> Rascunho para conversão em LaTeX na Fase 8. Números gerados por
> `uv run python src/run_eda.py`; figuras em `reports/figures/` e tabelas em
> `reports/tables/`.

## 1.1 Contexto e formulação

A inadimplência de cartão de crédito é um problema de classificação binária com
custos assimétricos: conceder crédito a um cliente que não paga (falso negativo)
costuma ser mais caro do que recusar um bom pagador (falso positivo). Neste
projeto, usamos a base **Default of Credit Card Clients** (UCI, id 350), com
30.000 clientes de cartão de crédito em Taiwan (2005). O alvo
`default.payment.next.month` indica se o cliente será inadimplente no mês
seguinte (outubro/2005), a partir de informações de abril a setembro/2005.

Formalmente, seja $\mathbf{X} \in \mathbb{R}^{N \times d}$ a matriz de atributos
e $\mathbf{y} \in \{0,1\}^N$ o vetor de rótulos, com $N = 30.000$ e $d = 23$.
Para cada cliente $i$, $y_i = 1$ indica inadimplência. O objetivo é estimar
$P(y_i = 1 \mid \mathbf{x}_i)$ e usar essa probabilidade para decidir se o
crédito deve ser concedido ou mantido. A decisão ótima sob a matriz de perdas
considera $c_{FP} = 1$ (perda de receita ao recusar um bom pagador) e
$c_{FN} = 5$ (perda do principal ao conceder crédito a um mau pagador), o que
leva ao limiar de Bayes $p^* = c_{FP} / (c_{FP} + c_{FN}) = 1/6 \approx 0{,}167$.

A pergunta de pesquisa é: **qual família de modelos melhor separa e ordena os
clientes de risco, e como o ganho de ensembles se explica pelo trade-off
viés-variância?** A pergunta de negócio associada é: **qual modelo oferece
probabilidades calibradas o suficiente para aplicar o limiar de Bayes e reduzir
o custo esperado em relação ao limiar padrão de 0,5?**

## 1.2 Sanidade dos dados

A base tem 25 colunas: um identificador (`ID`), 23 atributos preditivos e o
alvo. Após excluir `ID`, restam **23 atributos informativos**, satisfazendo
$d \ge 8$. Não há valores faltantes, duplicatas exatas nem colunas constantes.
Os tipos são:

- **14 atributos numéricos:** `LIMIT_BAL`, `AGE`, `BILL_AMT1`–`BILL_AMT6` e
  `PAY_AMT1`–`PAY_AMT6`;
- **3 atributos nominais:** `SEX`, `EDUCATION` e `MARRIAGE`;
- **6 atributos ordinais:** `PAY_0`, `PAY_2`–`PAY_6` (status de pagamento de
  abril a setembro/2005).

O alvo é desbalanceado: **6.636 inadimplentes (22,12%)** e **23.364 não
inadimplentes (77,88%)**, uma razão de aproximadamente 3,5:1. Esse
desbalanceamento torna a acurácia uma métrica enganosa e justifica o uso de
ROC-AUC, PR-AUC, F1 e custo esperado.

Há valores extremos e caudas pesadas: `BILL_AMT*` contém valores negativos
(cerca de 350–420 por coluna) e `PAY_AMT*` apresenta assimetria entre 10,9 e
19,9 e curtose entre 174 e 820. Esses valores não foram removidos
automaticamente, pois podem carregar informação sobre o comportamento de
pagamento; árvores são robustas a eles, enquanto modelos lineares e SVM exigem
padronização e regularização.

Alguns códigos não estão documentados na legenda oficial do UCI: `EDUCATION`
contém 0, 5 e 6; `MARRIAGE` contém 0; `PAY_*` contém -2 e 0. Os níveis raros
serão agrupados em "outros/desconhecido" no pré-processamento, e os códigos de
`PAY_*` serão documentados como ordinais.

A base **não possui coluna temporal por observação**. Assim, não é possível
fazer um split temporal nem testar *lookahead bias*; será usado split
estratificado, e essa limitação será discutida na conclusão.

## 1.3 Métrica, baseline e gate de sanidade

Como o custo dos erros é assimétrico, a avaliação combina:

- **ROC-AUC e PR-AUC** para medir a capacidade de ordenação e separação;
- **F1** no limiar de decisão escolhido;
- **custo esperado** $c_{FP} \cdot FP + c_{FN} \cdot FN$ por observação;
- **acurácia** apenas como referência secundária.

O baseline ingênuo (classe majoritária) atinge 77,88% de acurácia, mas F1 = 0
para a classe positiva e ROC-AUC = 0,5. O baseline linear (regressão logística
com padronização, validação cruzada estratificada de 5 folds) atinge
**acurácia = 0,811**, **F1 ponderado = 0,772** e **ROC-AUC = 0,723**.

O gate de sanidade é **aprovado**:

- $N = 30.000 \ge 1.000$;
- $d = 23 \ge 8$;
- todas as métricas do baseline linear ficam abaixo de 0,92
  (máximo = 0,811 em acurácia).

A acurácia é a métrica máxima do gate, mas está inflada pela classe majoritária.
O ROC-AUC de 0,723 é o indicador mais informativo e mostra que há margem
substancial para modelos mais expressivos. O gate é uma auditoria de
elegibilidade do dataset; o baseline de modelagem será reavaliado apenas no
treino/validação na Fase 3, sem usar o teste.

## 1.4 Evidências da EDA para as premissas dos modelos

A Tabela 1 resume os atributos com maior AUC univariada no treino. O histórico
de pagamento domina o sinal: atrasos maiores indicam maior risco, enquanto
limite de crédito e valores pagos têm direção negativa.

| Atributo | AUC univariada | Direção |
|---|---:|---|
| `PAY_0` | 0,696 | positiva |
| `PAY_2` | 0,639 | positiva |
| `PAY_3` | 0,627 | positiva |
| `LIMIT_BAL` | 0,625 | negativa |
| `PAY_AMT1` | 0,613 | negativa |
| `PAY_4` | 0,611 | positiva |
| `PAY_AMT2` | 0,606 | negativa |
| `PAY_5` | 0,600 | positiva |
| `PAY_AMT3` | 0,597 | negativa |
| `PAY_6` | 0,590 | positiva |

**Colinearidade.** `BILL_AMT1`–`BILL_AMT6` têm correlações de Pearson entre
0,86 e 0,95 e VIF entre 13,8 e 27,6. Isso afeta a estabilidade e a
interpretação de coeficientes lineares, mas não é um problema para árvores.
Modelos lineares usarão regularização L2/L1; a agregação das faturas será
avaliada como alternativa.

**Categorias e ordinalidade.** A taxa de inadimplência por `PAY_0` cresce de
12,5% (-2), 16,5% (-1) e 12,6% (0) para 34,4% (1), 69,5% (2) e 78,7% (3). Os
níveis 4–8 são raros (n = 43, 13, 10, 7 e 6), com intervalos de confiança
largos. O padrão monotônico até o nível 3 sustenta o tratamento ordinal e
favorece modelos de árvore, que podem criar cortes em patamares.

**Linearidade no logit.** `LIMIT_BAL` apresenta log-odds decrescentes de forma
aproximadamente monotônica (de -0,55 no decil mais baixo para -2,13 no mais
alto), com platôs. `PAY_AMT1` e `PAY_AMT2` também caem com o aumento dos valores
pagos, mas com patamares intermediários. Isso sugere que um termo linear captura
a tendência geral, mas que não linearidades e interações podem melhorar o
desempenho de árvores e ensembles.

**Sobreposição de classes.** As distribuições de `LIMIT_BAL`, `AGE`,
`BILL_AMT1` e `PAY_AMT1` por classe se sobrepõem bastante, e as AUCs
univariadas ficam entre 0,59 e 0,70. Isso indica erro irredutível relevante e
que o ganho virá da combinação de atributos, não de um único preditor.

## 1.5 Decisões e limitações

**Decisões tomadas:**

1. Excluir `ID` das features.
2. Agrupar níveis raros/indocumentados de `EDUCATION` (0, 5, 6) e `MARRIAGE` (0).
3. Manter `PAY_*` como ordinal e documentar os códigos -2 e 0.
4. Não remover outliers automaticamente.
5. Usar split estratificado 60/20/20 com `seed=42`, salvando os índices.
6. Métricas principais: ROC-AUC e PR-AUC; F1 e custo esperado no limiar de Bayes.
7. Para modelos lineares/SVM: padronização e regularização; para árvores: sem
   padronização.

**Limitações:** a base é observacional, de Taiwan em 2005, e não possui
informação temporal por observação. Há risco de variáveis confundidoras não
observadas e de validade externa limitada. O conjunto de teste permanece
intocado até a avaliação final, mas o gate usa validação cruzada em toda a base
como auditoria de elegibilidade, o que deve ser explicitado no relatório.

**Próximos passos:** registrar as hipóteses prévias (Seção 2) e implementar o
protocolo experimental com `Pipeline` e validação cruzada apenas no treino
(Seção 3).
