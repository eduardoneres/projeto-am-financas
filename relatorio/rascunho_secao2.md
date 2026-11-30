# Seção 2 — Formalismo teórico e premissas dos modelos (rascunho)

> Rascunho para conversão em LaTeX na Fase 8. As hipóteses estão registradas em
> `docs/hipoteses.md` e devem ser commitadas antes dos ensembles.

## 2.1 Formulação e notação

Seja $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ um conjunto de
observações, com $\mathbf{x}_i \in \mathbb{R}^{d}$ e $y_i \in \{0,1\}$. Neste
projeto, $N = 30.000$ na base completa ($N_{\text{treino}} = 18.000$ após o
split 60/20/20), $d = 23$ e $y_i = 1$ indica inadimplência no mês
seguinte. O objetivo é estimar a probabilidade condicional

$$
p(\mathbf{x}) = P(Y = 1 \mid \mathbf{X} = \mathbf{x}),
$$

e usar essa estimativa para decidir se o crédito deve ser concedido. Sob a
matriz de perdas com custos $c_{FP}$ para falsos positivos e $c_{FN}$ para
falsos negativos, a decisão que minimiza o risco de Bayes é

$$
\hat{y}(\mathbf{x}) =
\begin{cases}
1, & \text{se } p(\mathbf{x}) \ge p^{*},\\
0, & \text{caso contrário,}
\end{cases}
\qquad
p^{*} = \frac{c_{FP}}{c_{FP} + c_{FN}}.
$$

Com $c_{FP} = 1$ e $c_{FN} = 5$, tem-se $p^{*} = 1/6 \approx 0{,}167$. O risco
esperado é

$$
R = c_{FP} \, P(\hat{Y}=1, Y=0) + c_{FN} \, P(\hat{Y}=0, Y=1).
$$

As famílias de modelos diferem em como aproximam $p(\mathbf{x})$ ou a fronteira
de decisão. A seguir, discutimos as premissas de cada uma e sua plausibilidade
diante da EDA da Fase 1.

## 2.2 Logística regularizada (L2/L1)

O modelo logístico assume que o log-odds é uma função linear dos atributos:

$$
P(Y = 1 \mid \mathbf{X} = \mathbf{x}) = \sigma(\beta_0 + \boldsymbol{\beta}^{\top}\mathbf{x}),
\qquad
\sigma(z) = \frac{1}{1 + e^{-z}}.
$$

A verossimilhança é Bernoulli:

$$
L(\boldsymbol{\beta}) = \prod_{i=1}^{N} p_i^{y_i} (1 - p_i)^{1 - y_i},
$$

e o estimador regularizado minimiza a log-verossimilhança negativa com
penalidade

$$
\hat{\boldsymbol{\beta}} =
\arg\min_{\boldsymbol{\beta}}
-\sum_{i=1}^{N} \left[ y_i \log p_i + (1-y_i)\log(1-p_i) \right]
+ \lambda \lVert \boldsymbol{\beta} \rVert_q^q,
$$

com $q = 2$ (Ridge/L2) ou $q = 1$ (Lasso/L1). Na interpretação MAP, a
penalidade L2 corresponde a uma priori gaussiana
$\beta_j \sim \mathcal{N}(0, \tau^2)$ e a L1 a uma priori Laplace
$\beta_j \sim \mathrm{Laplace}(0, b)$. A regularização reduz variância e
estabiliza coeficientes, especialmente sob colinearidade; a L1 também faz
seleção de atributos.

**Premissas:** linearidade no logit, aditividade dos efeitos, independência
condicional das observações, ausência de confundidores omitidos e especificação
correta da ligação. **Adequação:** é o baseline interpretável natural e produz
probabilidades diretamente. Porém, a EDA mostra platôs em `LIMIT_BAL` e
`PAY_AMT1/2`, efeitos ordinais em `PAY_0` e prováveis interações; um logit
linear tende a ser **enviesado** nesse cenário. A colinearidade entre
`BILL_AMT1`–`BILL_AMT6` (|$\rho$| entre 0,86 e 0,95; VIF entre 13,8 e 27,6)
também exige regularização e cautela na interpretação dos coeficientes.

## 2.3 CART (árvores de decisão)

O CART particiona recursivamente o espaço de atributos em regiões
$R_1, \dots, R_M$ e aproxima a função alvo por uma constante em cada região:

$$
\hat{f}(\mathbf{x}) = \sum_{m=1}^{M} c_m \, \mathbb{I}(\mathbf{x} \in R_m).
$$

Em cada nó, a divisão é escolhida para minimizar a impureza dos filhos. Para
classificação binária, a impureza de Gini é

$$
G = 1 - \sum_{k=0}^{1} p_k^2,
$$

e a entropia é $-\sum_k p_k \log p_k$. O critério é guloso e axis-aligned: cada
split usa um único atributo e um limiar.

**Premissas:** aproximação constante por partes, partições axis-aligned,
independência das observações e ausência de suposição distribucional explícita.
**Adequação:** o CART captura não linearidades, interações e quebras de patamar
sem engenharia de atributos, e lida com escalas mistas e ordinalidade. Em
contrapartida, uma árvore profunda tem **alta variância** e é instável: pequenas
mudanças nos dados podem alterar a estrutura. A probabilidade emitida por uma
árvore é fracamente calibrada e o modelo tende a sobreajustar se não for podado.
Por isso, o CART é tratado como **base learner** para os ensembles, não como
candidato final isolado.

## 2.4 SVM com kernel RBF

A SVM de margem suave resolve

$$
\min_{\mathbf{w}, b, \boldsymbol{\xi}}
\frac{1}{2}\lVert \mathbf{w} \rVert^2
+ C \sum_{i=1}^{N} \xi_i
\quad \text{sujeito a} \quad
y_i(\mathbf{w}^{\top}\phi(\mathbf{x}_i) + b) \ge 1 - \xi_i,
\quad \xi_i \ge 0,
$$

o que corresponde à perda hinge com regularização L2. O kernel RBF induz

$$
K(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \lVert \mathbf{x} - \mathbf{x}' \rVert^2\right),
$$

permitindo fronteiras não lineares sem calcular explicitamente
$\phi(\mathbf{x})$. O parâmetro $C$ controla o trade-off entre margem e erros
de treino; $\gamma$ controla a escala/localidade da similaridade.

**Premissas:** a estrutura relevante é capturada pela similaridade no kernel;
as variáveis devem estar na mesma escala; o modelo não fornece probabilidades
nativas. **Adequação:** é uma alternativa flexível para capturar não
linearidades, mas o custo é $O(N^2)$ em memória/treino, há sensibilidade a
outliers e desbalanceamento, e a calibração de probabilidades exige
Platt/isotônica. Para $N = 18.000$ no treino, é viável, mas menos atraente que
ensembles de árvores em custo computacional e interpretabilidade.

## 2.5 Bagging e Random Forest

O Bagging ajusta $B$ modelos $h_b$ em amostras bootstrap e agrega:

$$
\hat{f}_{\text{bag}}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x}).
$$

Se os preditores têm variância $\sigma^2$ e correlação média $\rho$, a variância
da média é

$$
\mathrm{Var}\left(\hat{f}_{\text{bag}}\right)
= \rho \sigma^2 + \frac{1-\rho}{B}\sigma^2.
$$

O primeiro termo não desaparece com $B \to \infty$; por isso, o Random Forest
adiciona subamostragem aleatória de atributos em cada split para **reduzir
$\rho$** e, assim, reduzir a variância do ensemble. O RF também fornece
estimativas out-of-bag (OOB) e importância por impureza (MDI).

**Premissas:** os aprendizes base são instáveis e de alta variância; seus erros
não são perfeitamente correlacionados; não há suposição distribucional forte.
**Adequação:** dado que o CART individual é instável, o RF deve melhorar
substancialmente sobre ele. O modelo captura não linearidades e interações e é
robusto a escala e colinearidade. As limitações são o viés residual (o ensemble
não corrige sistematicamente o erro do CART), a calibração imperfeita das
probabilidades e o viés do MDI em favor de variáveis contínuas/de alta
cardinalidade.

## 2.6 Boosting

O boosting ajusta sequencialmente aprendizes fracos e combina-os de forma
aditiva:

$$
F_M(\mathbf{x}) = \sum_{m=1}^{M} \nu \, h_m(\mathbf{x}),
\qquad 0 < \nu \le 1,
$$

em que $\nu$ é a taxa de aprendizado. A cada etapa, o novo aprendiz é ajustado
aos resíduos (ou, de forma geral, ao gradiente negativo da perda) do modelo
anterior:

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \, h_m(\mathbf{x}).
$$

Para a perda logística, os resíduos são $r_{im} = y_i - p_i^{(m-1)}$; para a
perda quadrática, são $r_{im} = y_i - F_{m-1}(\mathbf{x}_i)$. O procedimento é
uma descida de gradiente no espaço de funções. A regularização vem do número de
iterações $M$, da profundidade das árvores, de $\nu$, de subsampling e de
early stopping.

**Premissas:** a função alvo é bem aproximada por uma soma de aprendizes
fracos; os erros são corrigidos sequencialmente; não há suposição
distribucional forte. **Adequação:** é a família mais adequada *a priori* para
reduzir o viés do baseline linear, pois captura não linearidades e interações e
lida bem com escalas mistas e colinearidade. O risco é a amplificação de ruído
e o overfitting se $M$ for grande ou $\nu$ não for bem regulado. O boosting
também exige calibração de probabilidades para o limiar de Bayes.

## 2.7 Adequação aos dados da Fase 1

| Evidência da EDA | Implicação para as premissas |
|---|---|
| `PAY_0` com taxa de inadimplência crescente até o nível 3 (12,5% → 78,7%) | Efeito ordinal e não linear; árvores capturam cortes; a logística precisa de codificação adequada |
| `LIMIT_BAL` e `PAY_AMT1/2` com log-odds aproximadamente monotônicos, mas com platôs | Termo linear captura a tendência, mas não as quebras; boosting/RF podem ganhar |
| `BILL_AMT1`–`BILL_AMT6` com |$\rho$| 0,86–0,95 e VIF 13,8–27,6 | Regularização para modelos lineares; árvores são robustas, mas o MDI pode diluir importância |
| AUCs univariadas relevantes entre ~0,59 e 0,70 e forte sobreposição de classes | Erro irredutível alto; ganhos dos ensembles tendem a ser modestos e devem ser medidos com bootstrap |
| Níveis raros de `EDUCATION`/`MARRIAGE` | Agrupar categorias para evitar dummies instáveis |
| Outliers e caudas pesadas em `PAY_AMT*` | Árvores são robustas; lineares/SVM exigem padronização e regularização |

Em síntese, a geometria dos dados favorece modelos que capturam **não
linearidades, interações e patamares**: CART, RF e boosting. A logística
regularizada permanece como baseline interpretável e contraste de coeficientes;
a SVM RBF é uma alternativa não linear, mas com custo e calibração adicionais.

## 2.8 Hipóteses pré-registradas e critério de falseamento

O registro completo está em `docs/hipoteses.md`. A Tabela abaixo resume as
previsões e os critérios que as refutariam.

| Hipótese | Previsão observável | Critério de falseamento |
|---|---|---|
| **H1 — Viés vs. variância** | O baseline linear é dominado por viés; o CART individual, por variância | O RF não reduzir o gap treino-validação em relação ao CART; ou o boosting não superar a logística |
| **H2 — Boosting vence** | Boosting supera a logística em 0,03–0,06 ROC-AUC e o RF em 0,01–0,03 | RF supera o boosting em > 0,01 ROC-AUC; ou nenhum ensemble supera a logística em > 0,01 |
| **H3 — RF reduz variância** | RF supera o CART individual em 0,03–0,06 ROC-AUC, com menor gap treino-validação | RF não supera o CART; ou o gap não diminui |
| **H4 — Modelo a priori** | Gradient Boosting é o campeão esperado | Outra família vence por > 0,01 ROC-AUC e apresenta melhor calibração/custo |

A hipótese H1 é a mais geral: se ela for refutada, a interpretação mecanística
do ganho dos ensembles muda. Se H2 for refutada, o relatório deve discutir por
que a redução de variância (RF) foi mais importante que a redução de viés
(boosting). Se H3 for refutada, o Bagging não foi eficaz em estabilizar o CART.

## 2.9 Ameaças à validade

- **Dados observacionais:** variáveis confundidoras não observadas podem afetar
  a relação entre atributos e inadimplência.
- **Validade externa:** a base é de Taiwan (2005); os resultados podem não
  generalizar para outras populações, períodos ou produtos de crédito.
- **Ausência de coluna temporal:** não é possível testar generalização temporal
  nem *lookahead bias*; o split é estratificado e essa limitação deve ser
  explicitada.
- **Desbalanceamento:** a prevalência de 22,12% e o custo assimétrico exigem
  métricas adequadas e calibração; acurácia isolada é enganosa.
- **Gate de sanidade:** usa validação cruzada em toda a base como auditoria de
  elegibilidade; as decisões de modelagem usam apenas treino/validação.
- **Seleção de hiperparâmetros:** a busca aleatória pode ter variabilidade;
  seeds fixas e o mesmo protocolo para todos os modelos reduzem o risco.
- **Calibração e limiar:** dependem da matriz de custos adotada
  ($c_{FP}=1$, $c_{FN}=5$); a análise de sensibilidade deve acompanhar o
  relatório.
