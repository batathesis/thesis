"""Γραφήματα (PDF + PNG) και πίνακες LaTeX."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

from .config import C, C_NONE, CLASSES_MC, DERIVED, ENG, FEATURE_SETS, LABEL, SEED

def savefig(fig, out: Path, name: str):
    """Αποθηκεύει PDF (για LaTeX) και PNG 300 dpi. Στο Spyder δείχνει και το σχήμα στο Plots pane."""
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"{name}.{ext}", dpi=300 if ext == "png" else None)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def _mkdirs(out: Path):
    """Δημιουργεί τους υποφακέλους εξόδου, αν δεν υπάρχουν."""
    for sub in ("figures", "tables", "rules"):
        (out / sub).mkdir(parents=True, exist_ok=True)


def to_latex(df: pd.DataFrame, path: Path, caption: str, label: str, fmt: dict | None = None,
             colspec: str | None = None):
    """Απλός πίνακας booktabs χωρίς εξάρτηση από jinja2."""
    fmt = fmt or {}
    esc = lambda s: (str(s).replace("{", r"\{").replace("}", r"\}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
                     .replace("#", r"\#").replace("<", r"$<$").replace(">", r"$>$")
                     .replace("≤", r"$\leq$").replace("·", r"$\cdot$").replace("∈", r"$\in$"))
    cols = list(df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\small", r"\begin{tabular}{" + (colspec or "l" + "r" * (len(cols) - 1)) + "}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(esc(fmt[c].format(v) if c in fmt and pd.notna(v) else v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")



def eda(df: pd.DataFrame, out: Path, rep: dict):
    """
    Διερευνητική ανάλυση του AI4I: πίνακας περιγραφικών στατιστικών και σχήματα 01 έως 06.

    df: δεδομένα μετά το prepare(), out: φάκελος εξόδου, rep: αποτέλεσμα του label_report().
    """
    num = ["air_K", "proc_K", "rpm", "torque_Nm", "wear_min"] + DERIVED
    desc = df[num].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)
    desc.insert(0, "feature", [LABEL[c] for c in desc.index])
    desc.to_csv(out / "tables" / "eda_summary.csv", index=False)
    to_latex(desc, out / "tables" / "eda_summary.tex",
             "Περιγραφικά στατιστικά των χαρακτηριστικών (AI4I 2020, n=10.000).", "tab:eda",
             {c: "{:.2f}" for c in desc.columns[1:]})

    # Ποσοστό βλάβης ανά τύπο προϊόντος
    by_type = (df.groupby("type")["failure"].agg(["count", "sum", "mean"])
               .rename(index={0: "L", 1: "M", 2: "H"}).reset_index())
    by_type.columns = ["Τύπος", "Πλήθος", "Βλάβες", "Ποσοστό"]
    by_type.to_csv(out / "tables" / "failure_by_type.csv", index=False)

    # Σχ. 1: πλήθος ανά τύπο βλάβης
    fig, ax = plt.subplots(figsize=(6, 3.2))
    counts = pd.Series(rep["mode_counts"])
    bars = ax.bar(counts.index, counts.values, color=C["engineered"], width=0.6)
    ax.bar_label(bars, padding=2)
    ax.set_ylabel("Πλήθος γραμμών")
    ax.set_title(f"Τύποι βλάβης (n={rep['rows']:,}, Machine failure=1: {rep['machine_failure']})".replace(",", "."))
    ax.grid(axis="x", visible=False)
    savefig(fig, out, "01_failure_counts")

    # Σχ. 2: κατανομές χαρακτηριστικών, με/χωρίς βλάβη
    fig, axes = plt.subplots(2, 4, figsize=(11, 5))
    for ax, c in zip(axes.flat, ["air_K", "proc_K", "rpm", "torque_Nm", "wear_min", *DERIVED]):
        bins = np.histogram_bin_edges(df[c], bins=40)
        ax.hist(df.loc[df.failure == 0, c], bins=bins, density=True, color=C_NONE, label="Χωρίς βλάβη")
        ax.hist(df.loc[df.failure == 1, c], bins=bins, density=True, histtype="step", lw=1.5,
                color=C["fail"], label="Βλάβη")
        ax.set_title(LABEL[c], fontsize=9)
        ax.set_yticks([])
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Κανονικοποιημένες κατανομές χαρακτηριστικών ανά κλάση")
    fig.tight_layout()
    savefig(fig, out, "02_feature_distributions")

    # Σχ. 3: πίνακας συσχέτισης (αποκλίνουσα κλίμακα, ουδέτερο κέντρο)
    cols = ["type", "air_K", "proc_K", "rpm", "torque_Nm", "wear_min", *DERIVED, "failure"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 else "#191919")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Συσχέτιση χαρακτηριστικών")
    savefig(fig, out, "03_correlation")

    ok = df.failure == 0
    # Σχ. 4: HDF
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df.loc[ok, "rpm"], df.loc[ok, "dT_K"], s=3, c=C_NONE, label="Χωρίς βλάβη", rasterized=True)
    m = df.HDF == 1
    ax.scatter(df.loc[m, "rpm"], df.loc[m, "dT_K"], s=12, c=C["HDF"], label="HDF")
    ax.axhline(8.6, ls="--", c="k", lw=.8); ax.axvline(1380, ls="--", c="k", lw=.8)
    ax.set_xlabel(LABEL["rpm"]); ax.set_ylabel("ΔT = T_διεργ. − T_αέρα [K]")
    ax.set_title("HDF: ΔT < 8,6 K και n < 1380 rpm"); ax.legend(markerscale=2, frameon=False)
    savefig(fig, out, "04_hdf")

    # Σχ. 5: PWF
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df.loc[ok, "rpm"], df.loc[ok, "torque_Nm"], s=3, c=C_NONE, label="Χωρίς βλάβη", rasterized=True)
    m = df.PWF == 1
    ax.scatter(df.loc[m, "rpm"], df.loc[m, "torque_Nm"], s=12, c=C["PWF"], label="PWF")
    n = np.linspace(1150, 2900, 200)
    for p in (3500, 9000):
        ax.plot(n, p / (n * 2 * np.pi / 60), "k--", lw=.8)
        ax.annotate(f"P = {p} W", (n[-1], p / (n[-1] * 2 * np.pi / 60)), fontsize=8, ha="right", va="bottom")
    ax.set_ylim(0, 80); ax.set_xlabel(LABEL["rpm"]); ax.set_ylabel(LABEL["torque_Nm"])
    ax.set_title("PWF: P = T·ω εκτός [3500, 9000] W"); ax.legend(markerscale=2, frameon=False)
    savefig(fig, out, "05_pwf")

    # Σχ. 6: OSF / TWF
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df.loc[ok, "wear_min"], df.loc[ok, "torque_Nm"], s=3, c=C_NONE, label="Χωρίς βλάβη", rasterized=True)
    m = df.OSF == 1
    ax.scatter(df.loc[m, "wear_min"], df.loc[m, "torque_Nm"], s=12, c=C["OSF"], label="OSF")
    m = df.TWF == 1
    ax.scatter(df.loc[m, "wear_min"], df.loc[m, "torque_Nm"], s=16, c=C["TWF"], marker="x", label="TWF")
    w = np.linspace(60, 260, 200)
    for t, ls in ((11000, "--"), (12000, "-."), (13000, ":")):
        ax.plot(w, t / w, color="k", ls=ls, lw=.8, label=f"{t} min·Nm")
    ax.set_ylim(0, 80); ax.set_xlabel(LABEL["wear_min"]); ax.set_ylabel(LABEL["torque_Nm"])
    ax.set_title("OSF: φθορά·ροπή > 11k / 12k / 13k (L / M / H)")
    ax.legend(markerscale=1.5, fontsize=8, frameon=False)
    savefig(fig, out, "06_osf_twf")


def plot_depth_curves(Xtr, ytr, cv, out: Path, task: str):
    """Σχήμα 07: F1 της CV ως προς το μέγιστο βάθος, για κάθε κριτήριο και σύνολο χαρακτηριστικών."""
    scoring = "f1" if task == "binary" else "f1_macro"
    depths = list(range(1, 16))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    res = []
    for fs, cols in FEATURE_SETS.items():
        for crit, ls in (("gini", "-"), ("entropy", "--")):
            mean, std = [], []
            for d in depths:
                s = cross_val_score(DecisionTreeClassifier(criterion=crit, max_depth=d,
                                                           random_state=SEED), Xtr[cols], ytr, cv=cv,
                                    scoring=scoring, n_jobs=-1)
                mean.append(s.mean()); std.append(s.std())
                res.append({"features": fs, "criterion": crit, "max_depth": d, "mean": s.mean(), "std": s.std()})
            mean, std = np.array(mean), np.array(std)
            ax.plot(depths, mean, ls=ls, lw=2, color=C[fs], marker="o", ms=4, label=f"{fs}, {crit}")
            ax.fill_between(depths, mean - std, mean + std, color=C[fs], alpha=0.08, lw=0)
    ax.set_xlabel("max_depth"); ax.set_ylabel(f"CV {'F1' if task == 'binary' else 'macro-F1'}")
    ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Επίδραση βάθους ({'δυαδική' if task == 'binary' else 'πολυκλασική'}, class_weight=None)")
    savefig(fig, out, f"07_depth_curve_{task}")
    pd.DataFrame(res).to_csv(out / "tables" / f"depth_curve_{task}.csv", index=False)


def plot_pruning(Xtr, ytr, cv, out: Path):
    """Cost-complexity pruning (CART): F1 και πλήθος φύλλων ως συνάρτηση του ccp_alpha."""
    base = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    path = base.cost_complexity_pruning_path(Xtr[ENG], ytr)
    alphas = np.unique(path.ccp_alphas[:-1])
    if len(alphas) > 40:
        alphas = np.unique(np.quantile(alphas, np.linspace(0, 1, 40)))
    f1m, leaves = [], []
    for a in alphas:
        clf = DecisionTreeClassifier(criterion="gini", ccp_alpha=a, random_state=SEED)
        f1m.append(cross_val_score(clf, Xtr[ENG], ytr, cv=cv, scoring="f1", n_jobs=-1).mean())
        leaves.append(clf.fit(Xtr[ENG], ytr).get_n_leaves())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(alphas, f1m, marker="o", ms=3, color=C["engineered"])
    axes[0].set_xscale("symlog", linthresh=1e-5); axes[0].set_xlabel("ccp_alpha"); axes[0].set_ylabel("CV F1")
    axes[0].set_title("F1 ως προς το κλάδεμα")
    axes[1].plot(alphas, leaves, marker="o", ms=3, color=C["engineered"])
    axes[1].set_xscale("symlog", linthresh=1e-5); axes[1].set_yscale("log")
    axes[1].set_xlabel("ccp_alpha"); axes[1].set_ylabel("Πλήθος φύλλων")
    axes[1].set_title("Μέγεθος δέντρου ως προς το κλάδεμα")
    fig.tight_layout()
    savefig(fig, out, "08_ccp_pruning")
    pd.DataFrame({"ccp_alpha": alphas, "cv_f1": f1m, "leaves": leaves}).to_csv(
        out / "tables" / "ccp_pruning.csv", index=False)


def plot_confusion(ax, cm, labels, title):
    """Σχεδιάζει πίνακα σύγχυσης στο ax, με πλήθη και ποσοστά ανά πραγματική κλάση."""
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels, rotation=30 if len(labels) > 2 else 0)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.0%})", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.6 else "#191919")
    ax.set_xlabel("Πρόβλεψη"); ax.set_ylabel("Πραγματική"); ax.set_title(title, fontsize=10)


def plot_importance(clf, cols, out: Path, name: str, title: str, top: int | None = None):
    """Ραβδόγραμμα σημαντικότητας χαρακτηριστικών (μόνο θετικές τιμές, προαιρετικά οι top μεγαλύτερες)."""
    imp = pd.Series(clf.feature_importances_, index=cols).sort_values()
    imp = imp[imp > 0]
    if top is not None:
        imp = imp.iloc[-top:]
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(imp) + 1))
    ax.barh([LABEL.get(c, c) for c in imp.index], imp.values, color=C["engineered"], height=0.6)
    for y_, v in enumerate(imp.values):
        ax.text(v + 0.005, y_, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("Σημαντικότητα (μείωση impurity)"); ax.set_title(title, fontsize=10)
    ax.grid(axis="y", visible=False)
    savefig(fig, out, name)


def plot_tree_fig(clf, cols, class_names, out: Path, name: str, title: str):
    """Σχεδιάζει το δέντρο απόφασης, με μέγεθος σχήματος ανάλογο του βάθους του."""
    depth = clf.get_depth()
    fig, ax = plt.subplots(figsize=(min(26, 4 + 3.2 * 2 ** min(depth, 4) / 2), 2.2 * depth + 1))
    plot_tree(clf, feature_names=cols, class_names=class_names, filled=True, rounded=True,
              impurity=False, proportion=False, precision=1, fontsize=7, ax=ax)
    ax.set_title(title)
    savefig(fig, out, name)




def binary_eval_figure(models: dict, criterion: str, te: pd.DataFrame, out: Path):
    """Πίνακες σύγχυσης raw vs engineered και καμπύλη Precision-Recall στο test."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    pr = {}
    for ax, fs in zip(axes[:2], ("raw", "engineered")):
        clf = models[(fs, criterion)]
        p = clf.predict(te[FEATURE_SETS[fs]])
        plot_confusion(ax, confusion_matrix(te.y_bin, p), ["OK", "Βλάβη"], f"Δυαδική, {fs} ({criterion})")
        pr[fs] = clf.predict_proba(te[FEATURE_SETS[fs]])[:, 1]
    for fs, proba in pr.items():
        prec, rec, _ = precision_recall_curve(te.y_bin, proba)
        axes[2].step(rec, prec, where="post", lw=2, color=C[fs],
                     label=f"{fs} (AP={average_precision_score(te.y_bin, proba):.2f})")
    axes[2].axhline(te.y_bin.mean(), ls=":", c="k", lw=.8, label="τυχαίος")
    axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision"); axes[2].set_ylim(0, 1.02)
    axes[2].legend(frameon=False, fontsize=8); axes[2].set_title("Καμπύλη Precision-Recall (test)", fontsize=10)
    fig.tight_layout()
    savefig(fig, out, "09_binary_confusion_pr")


def multiclass_confusion_figure(y_true, y_pred, title: str, out: Path):
    """Σχήμα 10: πίνακας σύγχυσης της πολυκλασικής ταξινόμησης."""
    labels = [c for c in CLASSES_MC if c in set(y_true)]
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    plot_confusion(ax, confusion_matrix(y_true, y_pred, labels=labels), labels, title)
    savefig(fig, out, "10_multiclass_confusion")
