# -*- coding: utf-8 -*-
"""
Πρώτο πείραμα: AI4I 2020. Εκτελεί όλη τη ροή και γράφει σχήματα, πίνακες και κανόνες στο results/.
Τα αποτελέσματα είναι αναπαραγώγιμα (random_state=42).

    python run_all.py                    # ή F5 στο Spyder
    python run_all.py --multi drop       # εναλλακτικός κανόνας για πολλαπλούς τύπους βλάβης
    python run_all.py --compact-depth 5  # βάθος ερμηνεύσιμου δέντρου
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # χωρίς παράθυρα: τα σχήματα μόνο σώζονται

try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import export_text

from ai4i.config import CLASSES_MC, ENG, FEATURE_SETS, PRIORITY, RESULTS, SEED
from ai4i.data import label_report, load_data, prepare, split
from ai4i.models import best_model, compact_tree, run_task
from ai4i.plots import (binary_eval_figure, eda, multiclass_confusion_figure, plot_depth_curves,
                        plot_importance, plot_pruning, plot_tree_fig)
from ai4i.rules import (extract_rules, rules_to_latex, split_thresholds, threshold_table,
                        thresholds_to_latex, write_rules)


def main():
    """Εκτελεί το πείραμα του AI4I 2020 από τη φόρτωση των δεδομένων έως τη σύνοψη των αποτελεσμάτων."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=None, help="τοπικό ai4i2020.csv (παρακάμπτει το ucimlrepo)")
    ap.add_argument("--out", type=Path, default=RESULTS, help="φάκελος εξόδου")
    ap.add_argument("--multi", choices=["priority", "drop"], default="priority",
                    help="γραμμές με πολλούς τύπους βλάβης: προτεραιότητα HDF>PWF>OSF>TWF ή εξαίρεση")
    ap.add_argument("--compact-depth", type=int, default=4, help="βάθος του ερμηνεύσιμου δέντρου")
    args = ap.parse_args()
    out = args.out
    for sub in ("figures", "tables", "rules"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # 1. Δεδομένα και EDA
    raw, source = load_data(args.csv)
    df = prepare(raw)
    rep = label_report(df)
    rep["source"] = source
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    eda(df, out, rep)

    # 2. Ετικέτες και χωρισμός
    df, tr, te, trm, tem = split(df, args.multi)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rep["split"] = {"train": len(tr), "test": len(te), "train_failures": int(tr.y_bin.sum()),
                    "test_failures": int(te.y_bin.sum()),
                    "multiclass_train": trm["y_mc"].value_counts().to_dict(),
                    "multiclass_test": tem["y_mc"].value_counts().to_dict(),
                    "multiclass_excluded": df.loc[~df["y_mc"].isin(CLASSES_MC), "y_mc"].value_counts().to_dict(),
                    "multi_rule": args.multi}

    # 3. Εκπαίδευση και σύγκριση
    rb = run_task("binary", tr, tr["y_bin"], te, te["y_bin"], cv, out)
    rm = run_task("multiclass", trm, trm["y_mc"], tem, tem["y_mc"], cv, out)
    best_b_row, best_b = best_model(rb)
    best_m_row, best_m = best_model(rm)
    cols_b, cols_m = FEATURE_SETS[best_b_row["features"]], FEATURE_SETS[best_m_row["features"]]

    # 4. Αξιολόγηση στο test
    p_m = best_m.predict(tem[cols_m])
    binary_eval_figure(rb["models"], best_b_row["criterion"], te, out)
    multiclass_confusion_figure(tem.y_mc, p_m, f"Πολυκλασική, {best_m_row['features']} ({best_m_row['criterion']})", out)
    report_b = classification_report(te.y_bin, best_b.predict(te[cols_b]), target_names=["OK", "Failure"], digits=3)
    report_m = classification_report(tem.y_mc, p_m, digits=3, zero_division=0)
    (out / "tables" / "classification_reports.txt").write_text(
        f"BINARY  best: {best_b_row['features']}/{best_b_row['criterion']}\n{report_b}\n\n"
        f"MULTICLASS  best: {best_m_row['features']}/{best_m_row['criterion']}\n{report_m}\n", encoding="utf-8")
    print(report_b); print(report_m)
    plot_importance(best_b, cols_b, out, "11_importance_binary", "Σημαντικότητα χαρακτηριστικών (δυαδική)")
    plot_importance(best_m, cols_m, out, "12_importance_multiclass", "Σημαντικότητα χαρακτηριστικών (πολυκλασική)")
    plot_depth_curves(tr, tr["y_bin"], cv, out, "binary")
    plot_depth_curves(trm, trm["y_mc"], cv, out, "multiclass")
    plot_pruning(tr, tr["y_bin"], cv, out)

    # 5. Ερμηνεύσιμα δέντρα, κανόνες, κατώφλια
    d = args.compact_depth
    comp = {"binary": compact_tree(tr[ENG], tr["y_bin"], "f1", cv, d),
            "multiclass": compact_tree(trm[ENG], trm["y_mc"], "f1_macro", cv, d)}
    cb, cm_ = comp["binary"][1], comp["multiclass"][1]
    plot_tree_fig(cb, ENG, ["OK", "Βλάβη"], out, "13_tree_binary_compact",
                  f"Δέντρο απόφασης (δυαδική, {comp['binary'][0]}, βάθος ≤ {d})")
    plot_tree_fig(cm_, ENG, list(cm_.classes_), out, "14_tree_multiclass_compact",
                  f"Δέντρο απόφασης (πολυκλασική, {comp['multiclass'][0]}, βάθος ≤ {d})")

    rules_b = extract_rules(cb, ENG, tr, tr["y_bin"], only_classes=[1])
    rules_b["THEN"] = "Failure"
    rules_m = extract_rules(cm_, ENG, trm, trm["y_mc"], only_classes=PRIORITY)
    rules_full_m = extract_rules(best_m, cols_m, trm, trm["y_mc"], only_classes=PRIORITY)
    write_rules(rules_b, out / "rules" / "rules_binary_compact")
    write_rules(rules_m, out / "rules" / "rules_multiclass_compact")
    write_rules(rules_full_m, out / "rules" / "rules_multiclass_best")
    rules_to_latex(rules_m, out / "tables" / "rules_multiclass.tex")
    for name, clf in (("binary_compact", cb), ("multiclass_compact", cm_)):
        (out / "rules" / f"tree_{name}.txt").write_text(export_text(clf, feature_names=ENG, decimals=2), encoding="utf-8")

    thr = threshold_table({"Δυαδικό (compact)": split_thresholds(cb, ENG),
                           "Πολυκλασικό (compact)": split_thresholds(cm_, ENG),
                           "Πολυκλασικό (best)": split_thresholds(best_m, cols_m)})
    thr.to_csv(out / "tables" / "thresholds.csv", index=False)
    thresholds_to_latex(thr, out / "tables" / "thresholds.tex")
    print(thr.to_string())

    # 6. Σύνοψη
    py = lambda v: v.item() if isinstance(v, (np.floating, np.integer)) else v
    summary = {
        "data": rep,
        "binary_best": {k: py(v) for k, v in best_b_row.to_dict().items()},
        "multiclass_best": {k: py(v) for k, v in best_m_row.to_dict().items()},
        "compact": {t: {"criterion": c, "cv_score": float(s), "depth": int(m.get_depth()), "leaves": int(m.get_n_leaves()),
                        "test_score": float(f1_score(te.y_bin, m.predict(te[ENG])) if t == "binary"
                                            else f1_score(tem.y_mc, m.predict(tem[ENG]), average="macro"))}
                    for t, (c, m, s) in comp.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(summary["compact"], indent=2))
    print(f"\nΈξοδος στο {out}")


if __name__ == "__main__":
    main()
