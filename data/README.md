# Dados

## Fonte

- **Nome:** Default of Credit Card Clients
- **Autoria:** I-Cheng Yeh (2009)
- **Repositório:** UCI Machine Learning Repository
- **Link:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **DOI:** https://doi.org/10.24432/C55S3H
- **Licença:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Data de download:** 26/11/2026 (data do commit `59c0501`, que adicionou a base ao repositório)
- **Arquivo local:** `data/raw/UCI_Credit_Card.csv`
- **Contexto:** clientes de cartão de crédito em Taiwan (2005). O alvo é a inadimplência
  no mês seguinte (outubro/2005), prevista a partir do histórico de abril a setembro/2005.

### Como obter

1. Acesse o link do UCI e baixe `default of credit card clients.zip`.
2. Extraia o arquivo `.xls` e converta para CSV (ou baixe a versão CSV equivalente).
3. Salve como `data/raw/UCI_Credit_Card.csv`, com cabeçalho e separador vírgula.
4. Alternativa via Python:

   ```python
   from ucimlrepo import fetch_ucirepo

   ds = fetch_ucirepo(id=350)
   X, y = ds.data.features, ds.data.targets
   ```

   O pacote `ucimlrepo` não está nas dependências do projeto; use apenas para download.

> O arquivo bruto está versionado neste repositório como exceção no `.gitignore`
> (`!data/raw/UCI_Credit_Card.csv`), para garantir reprodutibilidade.

## Estatísticas básicas

- **N:** 30.000 observações
- **Colunas:** 25 (1 identificador + 23 atributos preditivos + 1 alvo)
- **Atributos informativos (d):** 23, após excluir `ID`
- **Valores faltantes:** 0
- **Duplicatas exatas:** 0
- **Alvo:** `default.payment.next.month`
  - `0` = não inadimplente: 23.364 (77,88%)
  - `1` = inadimplente: 6.636 (22,12%)
- **Desbalanceamento:** aproximadamente 3,5:1 (classe 0 : classe 1)

## Dicionário de variáveis

| Variável | Tipo | Descrição | Valores / unidade | Papel |
|---|---|---|---|---|
| `ID` | inteiro | Identificador do cliente | 1–30.000 | Excluir (não informativo) |
| `LIMIT_BAL` | contínua | Limite de crédito concedido (individual + familiar/suplementar) | NT$ | Atributo |
| `SEX` | nominal | Sexo | 1 = masculino; 2 = feminino | Atributo |
| `EDUCATION` | nominal | Escolaridade | 1 = pós-graduação; 2 = universidade; 3 = ensino médio; 4 = outros; 0, 5 e 6 não documentados | Atributo |
| `MARRIAGE` | nominal | Estado civil | 1 = casado; 2 = solteiro; 3 = outros; 0 não documentado | Atributo |
| `AGE` | contínua | Idade | anos | Atributo |
| `PAY_0` | ordinal | Status de pagamento em set/2005 | -1 = em dia; 1–8 = atraso de 1–8 meses; 9 = atraso de 9+ meses; -2 e 0 não documentados | Atributo |
| `PAY_2` | ordinal | Status de pagamento em ago/2005 | mesma escala de `PAY_0` | Atributo |
| `PAY_3` | ordinal | Status de pagamento em jul/2005 | mesma escala | Atributo |
| `PAY_4` | ordinal | Status de pagamento em jun/2005 | mesma escala | Atributo |
| `PAY_5` | ordinal | Status de pagamento em mai/2005 | mesma escala | Atributo |
| `PAY_6` | ordinal | Status de pagamento em abr/2005 | mesma escala | Atributo |
| `BILL_AMT1` | contínua | Valor da fatura em set/2005 | NT$ | Atributo |
| `BILL_AMT2` | contínua | Valor da fatura em ago/2005 | NT$ | Atributo |
| `BILL_AMT3` | contínua | Valor da fatura em jul/2005 | NT$ | Atributo |
| `BILL_AMT4` | contínua | Valor da fatura em jun/2005 | NT$ | Atributo |
| `BILL_AMT5` | contínua | Valor da fatura em mai/2005 | NT$ | Atributo |
| `BILL_AMT6` | contínua | Valor da fatura em abr/2005 | NT$ | Atributo |
| `PAY_AMT1` | contínua | Valor pago em set/2005 | NT$ | Atributo |
| `PAY_AMT2` | contínua | Valor pago em ago/2005 | NT$ | Atributo |
| `PAY_AMT3` | contínua | Valor pago em jul/2005 | NT$ | Atributo |
| `PAY_AMT4` | contínua | Valor pago em jun/2005 | NT$ | Atributo |
| `PAY_AMT5` | contínua | Valor pago em mai/2005 | NT$ | Atributo |
| `PAY_AMT6` | contínua | Valor pago em abr/2005 | NT$ | Atributo |
| `default.payment.next.month` | binária | Inadimplência no mês seguinte | 1 = sim; 0 = não | Alvo |

### Observações de codificação

- `EDUCATION` e `MARRIAGE` contêm o código `0`, e `EDUCATION` também contém `5` e `6`,
  ausentes da legenda oficial do UCI. Recomenda-se agrupá-los em "outros/desconhecido"
  ou tratá-los como categoria própria, documentando a decisão.
- `PAY_*` contém `-2` e `0`, também ausentes da legenda oficial. Interpretação usual
  (não confirmada na documentação): `-2` = sem consumo no mês; `0` = uso de crédito
  rotativo. Manter como ordinal e documentar a decisão.
- `BILL_AMT*` e `PAY_AMT*` podem ser negativos (créditos/estornos); não remover
  automaticamente sem justificativa.
- A base não tem coluna de data por observação; o split temporal não é possível.
  Usar split estratificado e discutir essa limitação no relatório.

## Citação

```bibtex
@misc{yeh2009default,
  author = {Yeh, I-Cheng},
  title = {Default of Credit Card Clients},
  year = {2009},
  publisher = {UCI Machine Learning Repository},
  doi = {10.24432/C55S3H},
  url = {https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients}
}
```
