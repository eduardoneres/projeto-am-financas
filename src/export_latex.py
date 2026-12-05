"""Converte reports/ (tabelas e figuras geradas pelo main.py) em arquivos do Overleaf.

Uso:  uv run python src/export_latex.py
Gera:  relatorio/tables/*.tex  e  relatorio/figures/*.png
Depois, envie a pasta relatorio/ inteira ao Overleaf (main.tex + tables/ + figures/).
"""
import json
import shutil

import pandas as pd

from projeto.config import ROOT

TAB, FIG = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
OUT, OUTF = ROOT / "relatorio" / "tables", ROOT / "relatorio" / "figures"

NOMES = {"baseline_prior": "Baseline (prior)", "logreg_l2": "Logística L2",
         "logreg_l1": "Logística L1", "cart": "CART", "svm_rbf": "SVM RBF",
         "bagging_cart": "Bagging (CART)", "random_forest": "Random Forest",
         "xgboost": "XGBoost", "lightgbm": "LightGBM"}

CRITERIOS = {
    "criterio1_RF_supera_boosting_em_mais_de_0.01": "RF supera o boosting em mais de 0,01 de AUC",
    "criterio2_nenhum_ensemble_supera_logistica_em_0.01": "Nenhum ensemble supera a logística em mais de 0,01",
    "criterio3_boosting_pico_precoce_e_degrada": "Boosting atinge pico com poucas árvores e degrada, enquanto o RF melhora",
    "criterio4_gap_RF_nao_menor_que_CART": "Lacuna treino--validação do RF não é menor que a da CART",
    "criterio5_ganho_some_apos_calibracao_e_limiar": "Ganho some após calibração e limiar de Bayes (custo)",
}


def esc(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"),
                 ("#", r"\#"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    return s


def fmt(v, nd=4) -> str:
    if isinstance(v, float | int) and not isinstance(v, bool):
        return "--" if pd.isna(v) else (str(v) if isinstance(v, int) else f"{v:.{nd}f}")
    return esc(NOMES.get(v, v))


def tabular(rows, header, align) -> str:
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write(name: str, text: str):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")
    print(f"  gerado: tables/{name}.tex")


def read_json(name: str):
    p = TAB / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pt(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def main():
    if not TAB.exists():
        raise SystemExit("reports/tables não existe: rode antes  uv run python src/main.py --stage all")

    s = read_json("sanity.json") or read_json("sanidade.json")
    if s:
        dist = s["target_dist"]
        prop = dist.get("1", dist.get(1, float("nan")))
        write("numeros",
              rf"\newcommand{{\Nobs}}{{{s['N']:,}}}".replace(",", ".") + "\n"
              rf"\newcommand{{\Dattr}}{{{s['d']}}}" + "\n"
              rf"\newcommand{{\PropPos}}{{{pt(100 * prop)}\%}}" + "\n")

    if (TAB / "validacao.csv").exists():
        v = pd.read_csv(TAB / "validacao.csv", index_col=0)
        rows = [[fmt(m), fmt(r.auc_cv), fmt(r.auc_treino), fmt(r.auc_val), fmt(r.lacuna)]
                for m, r in v.iterrows()]
        write("validacao", tabular(rows, ["Modelo", "AUC (CV)", "AUC treino", "AUC valid.", "Lacuna"], "lrrrr"))
        rows = [[fmt(m), r"\texttt{" + esc(r.params) + "}"] for m, r in v.iterrows() if r.params != "-"]
        write("hiperparametros", tabular(rows, ["Modelo", "Melhores hiperparâmetros"], "lp{10cm}"))

    if (TAB / "teste.csv").exists():
        t = pd.read_csv(TAB / "teste.csv", index_col=0)
        rows = [[fmt(m), fmt(r.roc_auc), fmt(r.pr_auc), fmt(r.f1),
                 f"[{r.auc_ic95_inf:.3f}; {r.auc_ic95_sup:.3f}]"] for m, r in t.iterrows()]
        write("teste", tabular(rows, ["Modelo", "ROC-AUC", "PR-AUC", "F1 (limiar 0,5)", "IC 95\\% do AUC"], "lrrrr"))

    if (TAB / "vies_variancia.csv").exists():
        b = pd.read_csv(TAB / "vies_variancia.csv", index_col=0)
        rows = [[fmt(m), fmt(r.brier), fmt(r.vies2_mais_ruido), fmt(r.variancia)] for m, r in b.iterrows()]
        write("vies_variancia", tabular(rows, ["Modelo", "Brier", r"Vi\'es$^2$ + ru\'ido", r"Vari\^ancia"], "lrrr"))

    if (TAB / "importancias.csv").exists():
        full = pd.read_csv(TAB / "importancias.csv", index_col=0)
        full["MDI"] = full["MDI"] / full["MDI"].sum()  # fração da importância total
        rows = [[r"\texttt{" + esc(a) + "}", fmt(r.MDI), fmt(r.MDA), fmt(r.abs_coef_linear),
                 f"{int(r.rank_MDI)} / {int(r.rank_MDA)} / {int(r.rank_abs_coef_linear)}"]
                for a, r in full.head(10).iterrows()]
        write("importancias", tabular(
            rows, ["Atributo", "MDI (norm.)", "MDA", r"$|\beta|$ (log.)", "Posto MDI/MDA/coef."], "lrrrr"))

    d = read_json("decisao.json")
    if d:
        c = d["custos"]
        rows = [["Limiar 0,5", fmt(d["custo_teste_limiar_0.5"])],
                [f"Limiar de Bayes $p^*={d['limiar_bayes_p_star']:.3f}$", fmt(d["custo_teste_limiar_bayes"])],
                [f"Limiar emp\\'irico (valida\\c{{c}}\\~ao) $={d['limiar_empirico_validacao']:.2f}$",
                 fmt(d["custo_teste_limiar_empirico"])]]
        if "custo_teste_bayes_sem_calibrar" in d:
            rows.append(["Bayes sem calibrar", fmt(d["custo_teste_bayes_sem_calibrar"])])
        if "custo_teste_bayes_logreg_l2" in d:
            rows.append(["Log\\'istica L2 (Bayes, Platt)", fmt(d["custo_teste_bayes_logreg_l2"])])
        if "custo_teste_bayes_baseline" in d:
            rows.append(["Baseline (prior), limiar de Bayes", fmt(d["custo_teste_bayes_baseline"])])
        write("decisao", tabular(rows, [f"Regra ($c_{{FP}}={c['c_fp']}$, $c_{{FN}}={c['c_fn']}$)",
                                        "Custo esperado"], "lr"))

    k = read_json("calibracao.json")
    if k:
        write("calibracao", tabular([[esc(n), fmt(x["brier"])] for n, x in k.items()],
                                    ["Probabilidade", "Brier (teste)"], "lr"))

    if (TAB / "custo_computacional.csv").exists():
        cc = pd.read_csv(TAB / "custo_computacional.csv", index_col=0)
        rows = [[fmt(m), fmt(r.tempo_busca_s, 1), fmt(r.tempo_refit_s, 1), fmt(r.latencia_ms_por_1000, 1)]
                for m, r in cc.iterrows()]
        write("custo_computacional", tabular(
            rows, ["Modelo", "Busca (s)", "Refit (s)", "Infer. (ms/1000)"], "lrrr"))

    h = read_json("checagem_hipoteses.json")
    if h:
        rows = []
        for key, label in CRITERIOS.items():
            if key in h:
                rows.append([esc(label), "Sim" if h[key]["refuta"] else "N\\~ao"])
        write("criterios", tabular(rows, ["Crit\\'erio de falseamento", "Ocorreu (refuta)?"], "p{10cm}c"))
        pr = h.get("previsoes_observadas_ganho_ROC_AUC", {})
        write("previsoes", tabular([[esc(a.replace("_", " ")), fmt(b)] for a, b in pr.items()],
                                   ["Compara\\c{c}\\~ao (ROC-AUC, valida\\c{c}\\~ao)", "Ganho observado"], "p{10cm}r"))

    if FIG.exists():
        OUTF.mkdir(parents=True, exist_ok=True)
        for f in FIG.glob("*.png"):
            shutil.copy(f, OUTF / f.name)
            print(f"  copiada: figures/{f.name}")


if __name__ == "__main__":
    main()
