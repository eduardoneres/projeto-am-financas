# Projeto Final - Aprendizado de Máquina Supervisionado (Unicamp)

**Tema:** previsão de inadimplência de clientes de cartão de crédito, com decisão de concessão sob matriz de perdas
**Integrantes:** Eduardo Neres, Gabriel Giro
**Base de dados:** *Default of Credit Card Clients* (UCI, I-Cheng Yeh, 2009; 30.000 clientes, 23 atributos) — ver `data/README.md`

## Estrutura

```
config.yaml          # seed, split, CV, custos (c_FP, c_FN), colunas e caminhos
src/main.py          # pipeline: --stage protocol|models|analysis|final|all
src/run_eda.py       # EDA + gate de sanidade + split salvo
src/export_latex.py  # converte reports/ em tabelas e figuras para o relatório
src/projeto/         # config, data, eda, features, models, protocol, train,
                     # analysis, final, evaluation
data/                # base bruta (data/raw) e documentação da fonte (data/README.md)
notebooks/           # EDA e gate de sanidade
reports/tables/      # tabelas geradas pelo pipeline (versionadas)
reports/figures/     # figuras geradas pelo pipeline (versionadas)
reports/models/      # modelos .joblib (não versionados; gere com --stage models)
relatorio/           # fonte LaTeX (main.tex), rascunhos das seções e PDF final
docs/                # execução, hipóteses, protocolo, pipeline, decisões de dados
tests/               # protocolo, EDA e etapas de modelagem
```

## Reprodução

```bash
# 1. Sincronizar o ambiente com o lockfile determinístico
uv sync

# 2. Conferir a base em data/raw/ (ver data/README.md) e os parâmetros em config.yaml

# 3. EDA, gate de sanidade e split salvo
uv run python src/run_eda.py

# 4. Protocolo experimental (split salvo + auditoria anti-vazamento)
uv run python src/main.py --stage protocol

# 5. Modelos, análises e teste final (o teste é aberto uma única vez)
uv run python src/main.py --stage models
uv run python src/main.py --stage analysis
uv run python src/main.py --stage final

# 6. Tabelas e figuras para o relatório (depois, enviar relatorio/ ao Overleaf)
uv run python src/export_latex.py

# 7. Testes e lint (mesmos comandos do CI)
uv run pytest -q
uv run ruff check .
```

`--stage all` executa as etapas 4 a 5 em sequência. **Atenção:** a etapa `final` recusa rodar
uma segunda vez sem `--force` (o teste só pode ser aberto uma vez); não use `--quick` nela.
Opções, tempos e solução de problemas: `docs/execucao.md`.

Python fixado em `.python-version`; dependências exatas em `uv.lock`.
Todas as seeds vêm de `config.yaml` (`seed: 42`).

## Documentação

| Arquivo | Conteúdo |
|---|---|
| `docs/execucao.md` | mapa das fases, comandos, opções, avisos e problemas comuns |
| `docs/decisoes_dados.md` | decisões após a EDA (tipos, codificação, outliers) |
| `docs/hipoteses.md` | hipóteses pré-registradas e critérios de falseamento (**não editar**: registro anterior aos experimentos) |
| `docs/protocolo_experimental.md` | particionamento, anti-vazamento e validação cruzada |
| `docs/pipeline_modelagem.md` | etapas `models`, `analysis` e `final`, decisões técnicas e limitações |
| `docs/checklist_dados_pre_modelagem.md` | checklist de preparação dos dados |
| `docs/divisao_tarefas.md` | responsáveis por seção do relatório |

## Resultados já gerados

Valores lidos de `reports/tables/` (fonte da verdade; os números do relatório devem vir de lá).

- **Campeão na validação:** Random Forest (ROC-AUC 0,787 na validação).
- **Teste (aberto uma vez):** Random Forest com ROC-AUC 0,776 (IC 95% 0,761–0,791), contra 0,711 da
  logística L2; XGBoost e LightGBM ficam em 0,780 (`teste.csv`).
- **Decisão pelo risco de Bayes** (`c_FP = 1`, `c_FN = 5`, `p* = 1/6`): custo esperado por cliente de
  0,570 no teste, contra 0,748 com limiar 0,5 e 0,705 para a logística L2 no mesmo limiar (`decisao.json`).
- **Hipóteses** (`checagem_hipoteses.json`): o critério de falseamento 4 foi atendido (a lacuna
  treino-validação do RF, 0,102, não é menor que a da CART, 0,044). Os critérios 1, 2, 3 e 5 não
  foram atendidos. A análise cabe à Seção 4 do relatório.

## Checklist do trabalho

- [x] Gate de sanidade: N ≥ 1000, d ≥ 8, baseline linear ≤ 0,92
- [x] Hipóteses registradas em `docs/hipoteses.md` antes dos ensembles
- [x] Split sem vazamento (pré-processamento dentro do `Pipeline`)
- [x] ≥ 3 famílias de modelos + Bagging/RF + Boosting
- [x] Decomposição viés-variância e sensibilidade (M, profundidade, η)
- [x] Teste avaliado uma única vez; bootstrap; ROC/PR
- [x] Calibração + limiar de Bayes com matriz de perdas
- [x] MDI vs MDA, PDP dos 2 atributos principais, contraste com coeficientes
- [ ] Relatório PDF (10-15 pág.): pendente — `relatorio/main.tex` ainda tem `[TODO]` (integrantes, RAs, URL, análises das Seções 4 a 6)
- [ ] `uv.lock` commitado e conferido com `pyproject.toml`
- [ ] **Entrega: 30/11/2026, 23h59**
