# Relatório técnico

PDF final: 10 a 15 páginas, 6 seções. Fonte em LaTeX (Overleaf) ou Quarto.

## Conteúdo da pasta

| Arquivo | Papel |
|---|---|
| `main.tex` | fonte do relatório (Seções 1 a 6, reprodutibilidade e declaração de uso de ferramentas) |
| `rascunho_secao1.md`, `rascunho_secao2.md`, `rascunho_secao3.md` | rascunhos em Markdown das Seções 1 a 3, para converter em LaTeX |
| `tables/`, `figures/` | preenchidas por `src/export_latex.py` (vazias até rodar o export) |

Figuras e tabelas devem vir de `reports/`; não edite à mão os arquivos gerados em `tables/` e `figures/`.

## Como compilar

```bash
uv run python src/export_latex.py     # gera relatorio/tables/*.tex e copia relatorio/figures/*.png
```

Depois envie a pasta `relatorio/` inteira ao Overleaf (`main.tex` + `tables/` + `figures/`) e compile
com pdfLaTeX. Se uma tabela ou figura não existir, o `main.tex` mostra um esqueleto em vermelho.

## Pendências

Tudo em vermelho (`[TODO: ...]`) deve ser resolvido pelo grupo antes da entrega: nomes e RAs dos
integrantes, URL do repositório, laudo do gate de sanidade e as análises escritas das Seções 4 a 6.
Procure por `TODO` no `main.tex` para listar todas.
