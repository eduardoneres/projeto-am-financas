# Resumo da EDA e do gate de sanidade

- **N:** 30,000
- **d informativo:** 23
- **Faltantes:** 0
- **Duplicatas:** 0
- **Distribuição do alvo:** {0: 23364, 1: 6636}

## Gate de sanidade
- **Resultado:** APROVADO
- Acurácia: 0.8110 | F1 ponderado: 0.7720 | ROC-AUC: 0.7227
- Métrica máxima: 0.8110 (Acurácia)

## Top 10 atributos por AUC univariada
- `PAY_0`: 0.6963 (positiva)
- `PAY_2`: 0.6387 (positiva)
- `PAY_3`: 0.6265 (positiva)
- `LIMIT_BAL`: 0.6250 (negativa)
- `PAY_AMT1`: 0.6126 (negativa)
- `PAY_4`: 0.6105 (positiva)
- `PAY_AMT2`: 0.6064 (negativa)
- `PAY_5`: 0.5996 (positiva)
- `PAY_AMT3`: 0.5966 (negativa)
- `PAY_6`: 0.5903 (positiva)

## Top 10 VIF
- `BILL_AMT2`: 27.60
- `BILL_AMT3`: 24.96
- `BILL_AMT5`: 22.67
- `BILL_AMT4`: 20.69
- `BILL_AMT6`: 14.07
- `BILL_AMT1`: 13.84
- `PAY_5`: 4.72
- `PAY_4`: 4.29
- `PAY_3`: 3.61
- `PAY_6`: 3.20

## Top 10 correlações (Pearson)
- `BILL_AMT1` x `BILL_AMT2`: 0.951
- `BILL_AMT5` x `BILL_AMT6`: 0.943
- `BILL_AMT4` x `BILL_AMT5`: 0.941
- `BILL_AMT2` x `BILL_AMT3`: 0.939
- `BILL_AMT3` x `BILL_AMT4`: 0.933
- `BILL_AMT1` x `BILL_AMT3`: 0.901
- `BILL_AMT4` x `BILL_AMT6`: 0.899
- `BILL_AMT3` x `BILL_AMT5`: 0.895
- `BILL_AMT2` x `BILL_AMT4`: 0.890
- `BILL_AMT2` x `BILL_AMT5`: 0.862

## Taxa de inadimplência por categoria
### SEX
- 1: 24.01% (n=7101, IC95% [23.03%, 25.02%])
- 2: 20.89% (n=10899, IC95% [20.14%, 21.67%])
### EDUCATION
- 0: 0.00% (n=11, IC95% [0.00%, 25.88%])
- 1: 19.07% (n=6371, IC95% [18.12%, 20.05%])
- 2: 23.89% (n=8418, IC95% [22.99%, 24.81%])
- 3: 25.12% (n=2926, IC95% [23.58%, 26.72%])
- 4: 7.35% (n=68, IC95% [3.18%, 16.09%])
- 5: 6.36% (n=173, IC95% [3.59%, 11.03%])
- 6: 15.15% (n=33, IC95% [6.65%, 30.92%])
### MARRIAGE
- 0: 13.33% (n=30, IC95% [5.31%, 29.68%])
- 1: 22.99% (n=8137, IC95% [22.09%, 23.92%])
- 2: 21.31% (n=9645, IC95% [20.50%, 22.13%])
- 3: 27.66% (n=188, IC95% [21.76%, 34.45%])
### PAY_0
- -2: 12.47% (n=1620, IC95% [10.95%, 14.17%])
- -1: 16.53% (n=3419, IC95% [15.32%, 17.81%])
- 0: 12.64% (n=8807, IC95% [11.96%, 13.35%])
- 1: 34.38% (n=2269, IC95% [32.45%, 36.36%])
- 2: 69.53% (n=1618, IC95% [67.24%, 71.72%])
- 3: 78.72% (n=188, IC95% [72.33%, 83.97%])
- 4: 65.12% (n=43, IC95% [50.17%, 77.58%])
- 5: 46.15% (n=13, IC95% [23.21%, 70.86%])
- 6: 60.00% (n=10, IC95% [31.27%, 83.18%])
- 7: 85.71% (n=7, IC95% [48.69%, 97.43%])
- 8: 50.00% (n=6, IC95% [18.76%, 81.24%])

## Decisões de dados (a confirmar)
- Excluir `ID` das features.
- Agrupar níveis raros/indocumentados de `EDUCATION` (0, 5, 6) e `MARRIAGE` (0).
- Manter `PAY_*` como ordinal; documentar os códigos -2 e 0.
- Não remover outliers automaticamente; avaliar no contexto de crédito.
- Sem coluna temporal: split estratificado, com limitação documentada no relatório.
