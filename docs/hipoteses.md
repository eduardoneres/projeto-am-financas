# Registro prévio de hipóteses

> **Status:** preenchido antes dos experimentos de ensemble.
> **Data:** 29/11/2026.
> **Evidências usadas:** Fase 1 (`reports/tables/eda_summary.md`,
> `docs/decisoes_dados.md`, `reports/figures/`).
> **Regra:** este arquivo deve ser commitado **antes** de qualquer execução de
> Bagging, Random Forest ou Boosting. O histórico do Git comprova que a
> hipótese precede os resultados.

## 1. Decomposição de erro: viés ou variância?

**Hipótese:** o problema é dominado por **viés de aproximação no baseline
linear**, mas por **variância amostral no CART individual**.

Justificativa:

- A EDA mostra relações não lineares e platôs (`LIMIT_BAL`, `PAY_AMT1/2`),
  efeitos ordinais (`PAY_0`) e prováveis interações; um logit linear não
  captura isso sem engenharia manual de atributos.
- As AUCs univariadas ficam entre ~0,59 e 0,70 e as classes se sobrepõem muito:
  há erro irredutível relevante, mas também estrutura não linear aproveitável.
- Um CART profundo tem baixo viés e alta variância; um CART raso tem o
  contrário.
- Com N = 18.000 no treino, a variância do baseline linear é moderada; o
  gargalo principal dele é a forma funcional.

**Consequência esperada:** o maior ganho sobre a logística deve vir da redução
de viés (boosting); o Bagging/RF deve reduzir a variância das árvores, mas
dificilmente superar o boosting.

## 2. Previsão observável

Na validação (não no teste):

- **Boosting vs. logística tunada:** ganho de **0,03–0,06 ROC-AUC**.
- **Boosting vs. Random Forest:** ganho de **0,01–0,03 ROC-AUC**.
- **Random Forest vs. CART individual:** ganho de **0,03–0,06 ROC-AUC**.
- **PR-AUC:** a ordenação acompanha a de ROC-AUC; o ganho absoluto pode ser
  menor por causa da prevalência de 22,12%.
- **Custo esperado:** o campeão deve reduzir o custo em relação ao baseline
  quando avaliado no limiar de Bayes `p* = 1/6 ≈ 0,167`.

## 3. Critério de falseamento

A hipótese de dominância de viés é **refutada** se, na validação, ocorrer
qualquer um dos casos:

1. O Random Forest superar o boosting em **mais de 0,01 ROC-AUC**.
2. Nenhum ensemble superar a logística tunada em **mais de 0,01 ROC-AUC**
   (o que sugeriria que a estrutura não linear é ruído ou que o baseline já
   está próximo do limite de Bayes).
3. O boosting atingir o pico com poucas árvores e degradar rapidamente,
   enquanto o RF continua melhorando (amplificação de ruído).
4. O gap treino-validação do RF não for menor que o do CART individual
   (Bagging não reduziu variância de forma relevante).
5. O ganho em ROC-AUC desaparecer após calibração e otimização de limiar
   (ganho sem relevância prática).

## 4. Modelo mais adequado a priori

**Gradient Boosting (XGBoost/LightGBM)** é a família mais adequada *a priori*:

- aproxima funções não lineares e interações por soma de árvores;
- lida bem com escalas mistas, ordinalidade e colinearidade;
- controla variância via profundidade, `learning_rate`, subsampling e
  early stopping;
- é o candidato natural para reduzir o viés do baseline linear.

**Concorrentes:**

- **Random Forest:** principal concorrente; reduz variância e é robusto, mas
  pode ficar abaixo do boosting em viés.
- **Logística regularizada:** baseline interpretável; útil para contraste de
  coeficientes e para medir o ganho dos ensembles.
- **SVM RBF:** flexível e não linear, mas mais caro, sensível a escala/outliers
  e dependente de calibração de probabilidades.

## 5. Métricas e protocolo de decisão

- Métrica principal: **ROC-AUC** na validação.
- Métricas secundárias: **PR-AUC**, **F1** e **custo esperado**.
- O teste será aberto **uma única vez**, após a escolha do campeão.
- O limiar de Bayes é `p* = c_FP / (c_FP + c_FN) = 1 / 6 ≈ 0,167`.
- Nenhuma decisão de modelo, calibração ou limiar usará o teste.
