# Projeto Final - Aprendizado de Máquina Supervisionado (Unicamp)

**Tema:** <título do problema financeiro>
**Integrantes:** <Nome 1>, <Nome 2>, <Nome 3>
**Base de dados:** <nome + link> (ver `data/README.md`)

## Estrutura

```
config.yaml          # seed, split, custos (c_FP, c_FN), caminhos
src/main.py          # pipeline principal
src/run_eda.py       # EDA + gate de sanidade 
src/projeto/         # data, eda, models, evaluation
notebooks/           # exploração e gate de sanidade
reports/             # figuras e tabelas geradas pelo pipeline
relatorio/           # fonte e PDF do relatório
docs/                # hipóteses pré-registradas, divisão de tarefas
tests/
```

## Reprodução

```bash
# 1. Sincronizar o ambiente com o lockfile determinístico
uv sync

# 2. Colocar a base em data/raw/ (ver data/README.md) e ajustar config.yaml

# 3. Validar o protocolo experimental (split salvo + anti-vazamento)
uv run python src/main.py --stage protocol

# 4.  Rodar a EDA e o gate de sanidade
uv run python src/run_eda.py

# 5. (Opcional) Notebooks
uv run --with jupyter jupyter lab
```

Python fixado em `.python-version`; dependências exatas em `uv.lock`.
Todas as seeds vêm de `config.yaml` (`seed: 42`).

## Checklist do trabalho

- [x] Gate de sanidade: N ≥ 1000, d ≥ 8, baseline linear ≤ 0,92
- [x] Hipóteses registradas em `docs/hipoteses.md` antes dos ensembles
- [x] Split sem vazamento (pré-processamento dentro do `Pipeline`)
- [ ] ≥ 3 famílias de modelos + Bagging/RF + Boosting
- [ ] Decomposição viés-variância e sensibilidade (M, profundidade, η)
- [ ] Teste avaliado uma única vez; bootstrap; ROC/PR
- [ ] Calibração + limiar de Bayes com matriz de perdas
- [ ] MDI vs MDA, PDP dos 2 atributos principais, contraste com coeficientes
- [ ] Relatório PDF (10-15 pág.) e `uv.lock` commitado
- [ ] **Entrega: 30/11/2026, 23h59**
