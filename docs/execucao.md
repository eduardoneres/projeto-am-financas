# Guia de execução

Como reproduzir o projeto do zero e onde cada resultado aparece. Todas as sementes vêm de
`config.yaml` (`seed: 42`) e o ambiente é fixado por `.python-version` e `uv.lock`.

## 1. Mapa das fases

| Fase | O que é | Comando | Principais saídas | Doc | Seção do relatório |
|---|---|---|---|---|---|
| 0 | Gate de sanidade (função do professor) | `notebooks/01_gate_sanidade.ipynb` | laudo de auditoria (colar no relatório) | `docs/decisoes_dados.md` | 1 |
| 1 | EDA, gate e split salvo | `uv run python src/run_eda.py` (exploração: `notebooks/01_eda_gate.ipynb`) | `reports/tables/eda_summary.*`, `split_indices.json`, `reports/figures/` | `docs/decisoes_dados.md` | 1 |
| 2 | Hipóteses pré-registradas | (texto) `docs/hipoteses.md`, commit **antes** da Fase 4 | histórico do Git | `docs/hipoteses.md` | 2 |
| 3 | Protocolo e anti-vazamento | `uv run python src/main.py --stage protocol` | `protocol_summary.json`, `split_summary.csv` | `docs/protocolo_experimental.md` | 3 |
| 4 | Tuning dos modelos e ensembles | `uv run python src/main.py --stage models` | `validacao.csv`, `campeao.json`, `cv_<modelo>.csv` | `docs/pipeline_modelagem.md` | 4 |
| 4 | Viés-variância, sensibilidade, curvas | `uv run python src/main.py --stage analysis` | `vies_variancia.csv`, `sweep_*`, `learning_curve.png`, `checagem_hipoteses.json` | `docs/pipeline_modelagem.md` | 4 |
| 5-6 | Teste, calibração, Bayes, interpretação | `uv run python src/main.py --stage final` | `teste.csv`, `decisao.json`, `calibracao.json`, `importancias.csv`, figuras | `docs/pipeline_modelagem.md` | 5 |
| 7 | Tabelas e figuras para o LaTeX | `uv run python src/export_latex.py` | `relatorio/tables/*.tex`, `relatorio/figures/*.png` | este guia | todas |

## 2. Reprodução passo a passo

```bash
# 0. Ambiente exato
uv sync

# 1. Dados: colocar data/raw/UCI_Credit_Card.csv (ver data/README.md)

# 2. EDA + gate + split salvo
uv run python src/run_eda.py

# 3. Protocolo e auditoria anti-vazamento
uv run python src/main.py --stage protocol

# 4. Modelos (etapa mais demorada)
uv run python src/main.py --stage models
uv run python src/main.py --stage analysis

# 5. Teste final: roda UMA vez (veja o aviso abaixo)
uv run python src/main.py --stage final

# 6. Relatório
uv run python src/export_latex.py        # depois, enviar a pasta relatorio/ ao Overleaf
```

`--stage all` executa as etapas 3 a 5 em sequência.

## 3. Opções

| Opção | Efeito |
|---|---|
| `--quick` | Execução de fumaça (2 iterações por modelo, poucas réplicas). **Só para testar o fluxo**; não use os números dela. |
| `--only a b ...` | Na etapa `models`, treina apenas esses modelos e mescla o resultado em `validacao.csv`. Ex.: `--only svm_rbf bagging_cart`. |
| `--force` | Reabre o teste na etapa `final`. **Evite**: invalida o protocolo (ver aviso). |

Modelos disponíveis: `baseline_prior`, `logreg_l2`, `logreg_l1`, `cart`, `svm_rbf`,
`bagging_cart`, `random_forest`, `xgboost`, `lightgbm`.

## 4. Aviso importante: o teste só abre uma vez

A etapa `final` é a única que carrega o conjunto de teste. Grava
`reports/tables/teste_aberto.json` assim que o teste é lido (com `"concluido": false`) e o completa ao terminar. Se a execução falhar no meio, o teste já foi visto: repetir exige `--force`, e o motivo deve constar no relatório. Se esse arquivo existir, a etapa recusa rodar de novo sem
`--force`. **Nunca rode `--stage final --quick`** para testar o fluxo: isso abriria o teste.
Para um teste rápido, use `--stage models --quick --only logreg_l2 cart`.

## 5. O que é versionado

| Caminho | Versionado? | Observação |
|---|---|---|
| `reports/tables/`, `reports/figures/` | sim | evidência do relatório |
| `reports/models/*.joblib` | **não** | binários reprodutíveis; cada pessoa gera os seus com `--stage models` |
| `data/raw/UCI_Credit_Card.csv` | sim (exceção no `.gitignore`) | base pública, ~3 MB |
| `*.log` na raiz (`models1.log`, `analysis.log`, `final.log`) | não | saída de execuções com `nohup`; não fazem parte da evidência (use `reports/`) |
| `*.ipynb` fora de `notebooks/` | não (`.gitignore`) | só `notebooks/*.ipynb` é versionado |
| `relatorio/tables/`, `relatorio/figures/` | opcional | gerados por `export_latex.py` |

## 6. Problemas comuns

| Mensagem / sintoma | Causa | Solução |
|---|---|---|
| `FileNotFoundError: Split não encontrado` | Fase 1 não rodou | `uv run python src/run_eda.py` |
| `FileNotFoundError: Nenhum modelo em reports/models` | etapa `models` não rodou nesta máquina | `uv run python src/main.py --stage models` |
| `SystemExit: O teste já foi aberto` | `final` já foi executado | não rode de novo; se for inevitável, `--force` e registre o motivo no relatório |
| `ModuleNotFoundError: projeto` | ambiente desatualizado | `uv sync` |
| `FutureWarning` sobre `penalty` | mudança de API do scikit-learn | inofensivo por ora |
| `KeyError` com nome do alvo | `config.yaml` não bate com o CSV | conferir `data.target` |
| LaTeX não acha tabela/figura | `export_latex.py` não rodou | rodar e enviar `relatorio/` inteira |
| Execução muito lenta | SVM RBF e Bagging são os mais caros | `--only` para rodá-los à parte; reduzir `SEARCH_ITER` em `models.py` |

## 7. Testes e qualidade

```bash
uv run pytest -q          # testes do protocolo, EDA e das etapas de modelagem
uv run ruff check .       # lint (mesmo comando do CI)
```

## 8. Fluxo de trabalho em dupla (Git)

- Um responsável por arquivo; notebooks `.ipynb` são JSON e dão conflito ruim.
- `git pull --no-rebase` antes de começar e antes do `push`.
- Mensagens de commit citam o issue (`Fecha #N: ...`) e cada issue aponta para o arquivo de `docs/`
  que descreve o trabalho.
- Nunca usar `git push --force`.
