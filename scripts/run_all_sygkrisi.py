# -*- coding: utf-8 -*-
"""
Σύγκριση δέντρων απόφασης με άλλα μοντέλα, στα δύο datasets.
Επαναλαμβανόμενη CV 5 x 5-fold (25 εκτιμήσεις ανά μοντέλο), ίδια folds για όλα τα μοντέλα.
AI4I: stratified · Hydraulic: ομαδοποιημένη ανά μπλοκ κύκλων.
Γράφει στο results/sygkrisi/. Διάρκεια ~3-5 λεπτά.

    python run_all_sygkrisi.py
    python run_all_sygkrisi.py --repeats 10      # 10 x 5-fold, πιο σταθερά αλλά διπλάσιος χρόνος
"""
import argparse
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

from ai4i.config import RESULTS
from ai4i.plots import to_latex
from sygkrisi.compare import evaluate, make_models, pairwise_tests, summarize
from sygkrisi.tasks import tasks, tree_params
from sygkrisi.plots import plot_accuracy_vs_interpretability, plot_comparison

def main():
    """Αξιολογεί όλα τα μοντέλα σε όλες τις εργασίες και γράφει πίνακες, στατιστικούς ελέγχους και σχήματα."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    out = RESULTS / "sygkrisi"
    for sub in ("figures", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # F1 ανά fold για κάθε μοντέλο και εργασία
    all_scores = []
    for ds, task, X, y, avg, groups in tasks():
        params = tree_params(ds, task)
        all_scores.append(evaluate(make_models(params), X, y, avg, groups, n_repeats=args.repeats,
                                   dataset=ds, task=task))
    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(out / "tables" / "fold_scores.csv", index=False)

    # Συγκεντρωτικός πίνακας και στατιστικοί έλεγχοι
    summary = summarize(scores)
    summary.to_csv(out / "tables" / "model_comparison.csv", index=False)
    wide = summary.pivot_table(index="model", columns=["dataset", "task"], values="f1_mean", observed=True)
    print("\nΜέσο F1:\n", wide.round(3).to_string())

    tests = pairwise_tests(scores)
    tests.to_csv(out / "tables" / "statistical_tests.csv", index=False)
    print("\nΣτατιστικοί έλεγχοι (corrected resampled t-test):\n", tests.round(4).to_string())

    # Πίνακες LaTeX
    t = summary.copy()
    t["Εργασία"] = t["dataset"] + ": " + t["task"]
    t["F1"] = t.apply(lambda r: f"{r.f1_mean:.3f} ± {r.f1_std:.3f}", axis=1)
    to_latex(t[["Εργασία", "model", "F1", "fit_time_s", "interpretable"]]
             .rename(columns={"model": "Μοντέλο", "fit_time_s": "Χρόνος/fold [s]", "interpretable": "Ερμηνεύσιμο"}),
             out / "tables" / "model_comparison.tex",
             f"Σύγκριση μοντέλων: F1 (δυαδική) ή macro-F1, μέσος όρος ± std σε {args.repeats}×5-fold CV.",
             "tab:model_cmp", {"Χρόνος/fold [s]": "{:.2f}"}, colspec="llrrl")
    tt = tests.copy()
    tt["Εργασία"] = tt["dataset"] + ": " + tt["task"]
    to_latex(tt[["Εργασία", "A", "B", "mean_diff_A_minus_B", "p_value", "significant_5%"]]
             .rename(columns={"mean_diff_A_minus_B": "Διαφορά F1 (A−B)", "p_value": "p", "significant_5%": "Σημαντική"}),
             out / "tables" / "statistical_tests.tex",
             "Ζευγαρωτές συγκρίσεις με corrected resampled t-test (Nadeau \\& Bengio, 2003), επίπεδο 5\\%.",
             "tab:stat_tests", {"Διαφορά F1 (A−B)": "{:+.3f}", "p": "{:.3f}"}, colspec="lllrrl")

    plot_comparison(summary, out)
    plot_accuracy_vs_interpretability(summary, out)
    print(f"\nΈξοδος στο {out}")


if __name__ == "__main__":
    main()
