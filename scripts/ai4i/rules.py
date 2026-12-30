"""Εξαγωγή κανόνων IF-THEN και κρίσιμων κατωφλίων από εκπαιδευμένο δέντρο."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .config import TRUE_THRESHOLDS
from .plots import to_latex

def extract_rules(clf: DecisionTreeClassifier, feature_names: list[str], X: pd.DataFrame, y: pd.Series,
                  only_classes: list | None = None) -> pd.DataFrame:
    """
    Κάθε διαδρομή ρίζα->φύλλο γίνεται κανόνας IF-THEN. Οι συνθήκες στο ίδιο χαρακτηριστικό
    συγχωνεύονται στο στενότερο διάστημα. Support/confidence υπολογίζονται από τα πραγματικά
    (μη σταθμισμένα) δείγματα του X, ώστε να μην επηρεάζονται από το class_weight.
    """
    t = clf.tree_
    leaf_of = clf.apply(X[feature_names])
    yv = np.asarray(y)
    classes = clf.classes_
    rules = []

    def walk(node, bounds):
        """Αναδρομική διάσχιση από τον κόμβο node. bounds: διάστημα (κάτω, άνω) ανά χαρακτηριστικό."""
        if t.children_left[node] == t.children_right[node]:  # φύλλο
            in_leaf = leaf_of == node
            n = int(in_leaf.sum())
            if n == 0:
                return
            cls = classes[int(np.argmax(t.value[node][0]))]
            if only_classes is not None and cls not in only_classes:
                return
            hits = int((yv[in_leaf] == cls).sum())
            conds = []
            for f, (lo, hi) in bounds.items():
                if f == "type":  # ordinal κωδικοποίηση -> σύνολο τύπων
                    names = [n for v, n in enumerate("LMH")
                             if (lo is None or v > lo) and (hi is None or v <= hi)]
                    conds.append("type = " + names[0] if len(names) == 1 else "type ∈ {" + ",".join(names) + "}")
                elif lo is not None and hi is not None:
                    conds.append(f"{lo:g} < {f} ≤ {hi:g}")
                elif hi is not None:
                    conds.append(f"{f} ≤ {hi:g}")
                else:
                    conds.append(f"{f} > {lo:g}")
            rules.append({"IF": " AND ".join(conds) or "(πάντα)", "THEN": str(cls), "support": n,
                          "correct": hits, "confidence": hits / n,
                          "coverage_of_class": hits / max(1, int((yv == cls).sum()))})
            return
        f = feature_names[t.feature[node]]
        thr = round(float(t.threshold[node]), 2)
        lo, hi = bounds.get(f, (None, None))
        left = dict(bounds); left[f] = (lo, thr if hi is None else min(hi, thr))
        right = dict(bounds); right[f] = (thr if lo is None else max(lo, thr), hi)
        walk(t.children_left[node], left)
        walk(t.children_right[node], right)

    walk(0, {})
    df = pd.DataFrame(rules)
    if len(df):
        df = df.sort_values(["THEN", "support"], ascending=[True, False]).reset_index(drop=True)
    return df


def split_thresholds(clf: DecisionTreeClassifier, feature_names: list[str]) -> pd.DataFrame:
    """Πίνακας με το χαρακτηριστικό, το κατώφλι και το πλήθος δειγμάτων κάθε εσωτερικού κόμβου."""
    t = clf.tree_
    rows = []
    for node in range(t.node_count):
        if t.children_left[node] != t.children_right[node]:
            rows.append({"feature": feature_names[t.feature[node]], "threshold": float(t.threshold[node]),
                         "depth_samples": int(t.n_node_samples[node])})
    return pd.DataFrame(rows)


def threshold_table(thr_by_model: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Για κάθε γνωστό κατώφλι παραγωγής, το πλησιέστερο κατώφλι που έμαθε κάθε δέντρο."""
    rows = []
    for mode, feat, rule, true_v in TRUE_THRESHOLDS:
        row = {"Βλάβη": mode, "Χαρακτηριστικό": feat, "Κανόνας παραγωγής": rule}
        for name, thr in thr_by_model.items():
            cand = thr.loc[thr.feature == feat, "threshold"]
            if feat == "wear_min":  # TWF: τυχαίο στο [200,240], εξετάζονται μόνο κατώφλια > 150
                cand = cand[cand > 150]
            if len(cand):
                best = cand.iloc[(cand - true_v).abs().argmin()]
                row[name] = round(float(best), 1)
                row[f"{name} σφάλμα %"] = round(100 * abs(best - true_v) / true_v, 2)
            else:
                row[name] = np.nan
                row[f"{name} σφάλμα %"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)



def write_rules(rules: pd.DataFrame, path_stem):
    """Γράφει τους κανόνες σε .csv και σε ευανάγνωστο .txt."""
    rules.to_csv(f"{path_stem}.csv", index=False)
    with open(f"{path_stem}.txt", "w", encoding="utf-8") as fh:
        for i, x in rules.iterrows():
            fh.write(f"R{i + 1}: IF {x['IF']}\n     THEN {x['THEN']}   "
                     f"[support={x['support']}, confidence={x['confidence']:.2f}, "
                     f"coverage={x['coverage_of_class']:.2f}]\n")


def rules_to_latex(rules: pd.DataFrame, path):
    """Γράφει τους κανόνες σε πίνακα LaTeX, με αρίθμηση R1, R2, ..."""
    t = rules.copy()
    t.insert(0, "#", [f"R{i + 1}" for i in range(len(t))])
    to_latex(t[["#", "IF", "THEN", "support", "confidence"]], path,
             "Κανόνες IF-THEN για τους τύπους βλάβης (ερμηνεύσιμο δέντρο, train set).", "tab:rules",
             {"confidence": "{:.2f}"}, colspec=r"l>{\raggedright\arraybackslash}p{8.5cm}lrr")


def thresholds_to_latex(thr: pd.DataFrame, path):
    """Κρατά τις στήλες των πολυκλασικών δέντρων (κατώφλι + σφάλμα %)."""
    cols = ["Βλάβη", "Χαρακτηριστικό", "Κανόνας παραγωγής"] + [c for c in thr.columns if c.startswith("Πολυκλασικό")]
    short = {c: c.replace("Πολυκλασικό ", "").replace("(", "").replace(")", "") for c in cols[3:]}
    to_latex(thr[cols].rename(columns=short), path,
             "Κρίσιμα κατώφλια που έμαθε το δέντρο σε σύγκριση με τους κανόνες παραγωγής του AI4I 2020.",
             "tab:thresholds")
