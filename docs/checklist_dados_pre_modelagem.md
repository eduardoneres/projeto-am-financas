# Checklist: Dados e Preparação Pré-Modelagem

> Cobre tudo que acontece **antes** de treinar modelos (Seção 1 do enunciado e partes da 2 e 3).
> - **Parte A:** análise exploratória (EDA), com 5 blocos. O enunciado pede foco no que condiciona
>   as premissas dos modelos, sem dezenas de gráficos exaustivos.
> - **Parte B:** preparação para a modelagem (split, vazamento, baseline, custos). Não é EDA,
>   mas precisa ser feita antes dos modelos.
>
> Regra do grupo: **o conjunto de teste não é aberto** em nenhuma etapa deste checklist.

---

## Parte 0: Preparação do ambiente
- [ ] Criar `notebooks/01_gate_sanidade.ipynb` (ou adaptar o notebook de apoio do professor)
- [ ] Seed fixa (`config.yaml`) e ambiente via `uv`
- [ ] Registrar fonte, licença e data do download em `data/README.md`

---

# PARTE A: Análise exploratória (EDA)

## A1. Inventário e qualidade
- [ ] Carregar de `data/raw/` sem alterar o original; conferir formato, encoding, separador e cabeçalho
- [ ] Registrar N, d e coluna alvo; `head()`, `tail()` e amostra aleatória
- [ ] Gate: **N ≥ 1000** e **d ≥ 8** atributos informativos
- [ ] Dicionário de variáveis: nome, descrição, unidade, tipo (contínua, ordinal, categórica, binária), papel e cardinalidade
- [ ] Marcar identificadores (ID) para exclusão e conferir se os tipos do pandas são os reais
- [ ] Faltantes: % por coluna e padrão (aleatório ou ligado ao alvo)
- [ ] Faltantes disfarçados (`-1`, `0`, `999`, `"?"`, códigos fora da legenda)
- [ ] Duplicatas, inconsistências lógicas e colunas constantes
- [ ] Outliers (IQR ou z-score): marcar, **não remover ainda**
- [ ] Decidir e justificar uma estratégia simples de tratamento de faltantes

> **Dica:** faça o split (B1) logo depois deste bloco e use só o treino nos blocos A2 a A5.

## A2. Variável alvo
- [ ] Classificação: proporção das classes e razão de desbalanceamento
- [ ] Regressão: histograma, assimetria, caudas e transformações
- [ ] Conferir a mesma proporção em treino, validação e teste
- [ ] Anotar o efeito sobre a métrica e sobre o limiar de decisão

## A3. Atributos
- [ ] Univariada: média, mediana, desvio, mínimo, máximo, assimetria e curtose; histogramas ou boxplots (log se cauda pesada)
- [ ] Categóricas: frequência por nível e níveis raros
- [ ] Escalas heterogêneas (afetam regularização e SVM, não árvores) e alta cardinalidade (afeta o MDI)
- [ ] Atributo × alvo: distribuição por classe, AUC univariada, taxa do alvo por nível com intervalo de confiança
- [ ] Ordinais: a taxa do alvo é monótona?
- [ ] Anotar os atributos mais informativos (comparar depois com MDI, MDA e coeficientes)
- [ ] Entre atributos: correlação (Pearson e Spearman) e heatmap
- [ ] Colinearidade (VIF ou pares com |ρ| alto) e grupos de atributos redundantes
- [ ] Atributos derivados candidatos (razões, médias, tendências)

## A4. Evidências sobre as premissas dos modelos (Seção 2)
- [ ] **Linearidade no logit:** log-odds por decil de cada contínua
- [ ] **Interações:** tabelas cruzadas ou comparação aditivo vs. árvore rasa
- [ ] **Não-linearidades e quebras de patamar** (justificam CART e boosting)
- [ ] **Sobreposição de classes** (sugere erro irredutível alto)
- [ ] **Escala e outliers:** sensibilidade do SVM e da regularização
- [ ] Escrever 3 a 5 linhas: qual família parece mais adequada a priori e por quê (alimenta `docs/hipoteses.md`)

## A5. Fechamento da EDA
- [ ] Salvar tabelas em `reports/tables/` e figuras em `reports/figures/` (poucas e relevantes)
- [ ] Listar as decisões tomadas (colunas removidas, tratamento de faltantes, transformações)

---

# PARTE B: Preparação para a modelagem

## B1. Particionamento (Seção 3)
- [ ] Escolher estratégia: estratificada, temporal (evitar *lookahead bias*) ou por grupo
- [ ] Separar treino, validação e teste e **salvar os índices**
- [ ] Imputação, normalização e codificação ajustadas só no treino, dentro do `Pipeline`

## B2. Vazamento de dados (Seção 3)
- [ ] Para cada atributo: "essa informação existe no momento da previsão?"
- [ ] Colunas derivadas do desfecho ou registradas depois
- [ ] Atributos quase perfeitos sozinhos (AUC univariada próxima de 1)
- [ ] Se há data, treino anterior ao teste
- [ ] Listar e justificar as colunas removidas

## B3. Baseline e gate de sanidade (Seção 1)
- [ ] Baseline ingênuo (majoritário ou prior)
- [ ] Baseline linear (regressão logística sem tuning) na **validação**
- [ ] Reportar acurácia, F1, ROC-AUC e PR-AUC
- [ ] Conferir que o baseline linear **não passa de 0,92** (o enunciado cita acurácia, F1 e ROC-AUC; em dúvida, perguntar ao professor)
- [ ] Escolher e justificar a métrica principal

## B4. Custos (Seção 5)
- [ ] Descrever o custo real de falso positivo e de falso negativo
- [ ] Propor `c_FP` e `c_FN` em `config.yaml` e anotar o limiar de Bayes p* = c_FP / (c_FP + c_FN)

## B5. Fechamento
- [ ] Atualizar `config.yaml` (alvo, colunas removidas, split)
- [ ] Commit do notebook e do `docs/hipoteses.md` **antes** dos ensembles
- [ ] Redigir a Seção 1 do relatório (1 a 2 páginas)

---

## Mapa para o relatório

| Bloco | Alimenta |
|---|---|
| A1, A2, B3 | Seção 1 (sanidade, métrica, baseline) |
| A3, A4 | Seção 2 (adequação das premissas, hipótese a priori) |
| B1, B2 | Seção 3 (particionamento e anti-vazamento) |
| B4 | Seção 5 (limiar de Bayes) |

## Armadilhas comuns
- Normalizar, imputar ou calcular estatísticas na base inteira antes do split (vazamento).
- Escolher atributos ou decisões olhando o conjunto de teste.
- Confundir quantidade de gráficos com qualidade da análise.
- Remover outliers sem checar se carregam informação do alvo.
- Ignorar o desbalanceamento ao escolher a métrica.

---

# Depois deste checklist: fases seguintes

| Fase | Seção | O que fazer |
|---|---|---|
| Formalismo e hipóteses | 2 | Premissas de ≥ 3 famílias; registro de hipótese de viés vs. variância e critério de falseamento |
| Protocolo e tuning | 3 | Random/Grid Search só no treino, validação cruzada |
| Modelos base | 4 | Treino, curvas de aprendizado, over/underfitting |
| Ensembles | 4 | Bagging/RF e Boosting; decomposição viés-variância; sensibilidade a M, profundidade e η |
| Avaliação final | 5 | Teste aberto **uma única vez**, ROC/PR, bootstrap |
| Calibração e decisão | 5 | Reliability diagram, Platt/isotônica, limiar de Bayes vs. 0,5 |
| Interpretabilidade | 5 | MDI vs. MDA, PDP dos 2 principais atributos, contraste com coeficientes |
| Conclusão | 6 | Hipótese confirmada ou refutada, limitações e trabalhos futuros |
