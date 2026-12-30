# -*- coding: utf-8 -*-
"""
Δεύτερο πείραμα: Condition Monitoring of Hydraulic Systems (UCI id 447).
Εκτελεί όλη τη ροή και γράφει στο results/hydraulic/.

    python run_all_hydraulic.py              # χρησιμοποιεί το έτοιμο data/hydraulic_features.csv
    python run_all_hydraulic.py --rebuild    # υπολογίζει τα χαρακτηριστικά από τα ακατέργαστα σήματα (λήψη ~70 MB)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import export_text

from ai4i.config import RESULTS
from ai4i.plots import plot_importance, plot_tree_fig, to_latex
from ai4i.rules import write_rules
from hydraulic.analysis import (COMPONENTS, compact_tree, fit_component, plot_class_counts, plot_conditions_timeline,
                                plot_confusions, plot_cv_comparison, plot_top_feature, rules_for, runs,
                                summary_latex, thresholds_for)
from hydraulic.data import TARGET_SHORT, TARGET_TITLE, TARGETS, feature_columns, load_features


def main():
    """Εκτελεί το πείραμα του Hydraulic Systems και γράφει σχήματα, πίνακες, κανόνες και σύνοψη."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="ξαναϋπολογισμός χαρακτηριστικών από τα ακατέργαστα")
    ap.add_argument("--compact-depth", type=int, default=3)
    args = ap.parse_args()
    out = RESULTS / "hydraulic"
    for sub in ("figures", "tables", "rules"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # 1. Δεδομένα
    df = load_features(rebuild=args.rebuild)
    X_cols = feature_columns(df)
    groups = runs(df)
    info = {"cycles": len(df), "features": len(X_cols), "runs": int(groups.nunique()),
            "stable_cycles": int((df["stable"] == 0).sum()),
            "class_counts": {t: df[t].value_counts().sort_index().to_dict() for t in COMPONENTS}}
    print(json.dumps(info, indent=2, ensure_ascii=False))
    plot_conditions_timeline(df, out)
    plot_class_counts(df, out)

    # 2. Εκπαίδευση ανά εξάρτημα
    results = {t: fit_component(df, X_cols, t, groups, out) for t in COMPONENTS}
    table = pd.concat([r["table"] for r in results.values()], ignore_index=True)
    table.to_csv(out / "tables" / "hydraulic_model_comparison.csv", index=False)
    summary_latex(table, out / "tables" / "hydraulic_model_comparison.tex")
    plot_cv_comparison(table, out)
    plot_confusions(results, out)

    # 3. Ερμηνεύσιμα δέντρα, κανόνες, κατώφλια
    top_feat, thr_all, compact = {}, [], {}
    for t, r in results.items():
        Xtr, ytr, gtr = r["train"]
        Xte, yte = r["test"]
        plot_importance(r["best"], X_cols, out, f"H06_importance_{t}", f"Σημαντικότητα: {TARGET_TITLE[t]}", top=12)
        crit, ct, cvs = compact_tree(Xtr, ytr, gtr, r["cv"], args.compact_depth)
        compact[t] = {"criterion": crit, "cv_grouped_f1": float(cvs), "leaves": int(ct.get_n_leaves()),
                      "test_f1_macro": float(f1_score(yte, ct.predict(Xte), average="macro"))}
        top_feat[t] = X_cols[ct.tree_.feature[0]] if ct.tree_.node_count > 1 else X_cols[0]
        names = [str(c) for c in ct.classes_]
        plot_tree_fig(ct, X_cols, names, out, f"H07_tree_{t}",
                      f"{TARGET_TITLE[t]}: ερμηνεύσιμο δέντρο ({crit}, βάθος ≤ {args.compact_depth})")
        rules = rules_for(ct, X_cols, Xtr, ytr, t)
        write_rules(rules, out / "rules" / f"rules_{t}")
        (out / "rules" / f"tree_{t}.txt").write_text(export_text(ct, feature_names=X_cols, decimals=3), encoding="utf-8")
        thr_all.append(thresholds_for(ct, X_cols, t))
    plot_top_feature(df, top_feat, out)
    thr = pd.concat(thr_all, ignore_index=True)
    thr.to_csv(out / "tables" / "hydraulic_thresholds.csv", index=False)
    tt = thr[["component", "feature", "description", "threshold", "unit", "samples_at_node"]].copy()
    tt["component"] = tt["component"].map(TARGET_SHORT)
    tt.columns = ["Εξάρτημα", "Χαρακτηριστικό", "Αισθητήρας", "Κατώφλι", "Μονάδα", "Δείγματα κόμβου"]
    to_latex(tt, out / "tables" / "hydraulic_thresholds.tex",
             "Κρίσιμα κατώφλια των ερμηνεύσιμων δέντρων (Hydraulic Systems).", "tab:hyd_thr",
             {"Κατώφλι": "{:.3f}"}, colspec="lllrlr")
    print(thr.to_string())

    summary = {"data": info,
               "best": {t: {k: (v.item() if hasattr(v, "item") else v) for k, v in r["best_row"].to_dict().items()}
                        for t, r in results.items()},
               "compact": compact, "labels": {t: {str(k): v for k, v in TARGETS[t].items()} for t in COMPONENTS}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    print(f"\nΈξοδος στο {out}")


if __name__ == "__main__":
    main()
