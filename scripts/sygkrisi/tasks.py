"""Οι εργασίες σύγκρισης στα δύο datasets και οι ρυθμίσεις δέντρου για την καθεμία."""
from ai4i.config import CLASSES_MC, FEATURE_SETS
from ai4i.data import load_data, multiclass_label, prepare
from hydraulic.analysis import COMPONENTS, runs
from hydraulic.data import TARGET_SHORT, feature_columns, load_features

# Ρυθμίσεις δέντρου ανά εργασία, από τα GridSearch των βημάτων 02 και 12
TREE_PARAMS = {
    ("AI4I", "δυαδική, raw"): {"max_depth": 8, "min_samples_leaf": 5},
    ("AI4I", "δυαδική, engineered"): {"max_depth": 5},
    ("AI4I", "τύπος βλάβης"): {"max_depth": 10},
    ("Hydraulic", "*"): {"max_depth": 10, "min_samples_leaf": 5},
}


def tasks():
    """Όλες οι εργασίες σύγκρισης: (dataset, task, X, y, average, groups)."""
    df = prepare(load_data(None)[0])
    y_bin = df["failure"].astype(int)
    yield "AI4I", "δυαδική, raw", df[FEATURE_SETS["raw"]], y_bin, "binary", None
    yield "AI4I", "δυαδική, engineered", df[FEATURE_SETS["engineered"]], y_bin, "binary", None
    y_mc = multiclass_label(df, "priority")
    keep = y_mc.isin(CLASSES_MC)
    yield ("AI4I", "τύπος βλάβης", df.loc[keep, FEATURE_SETS["engineered"]].reset_index(drop=True),
           y_mc[keep].reset_index(drop=True), "macro", None)
    h = load_features()
    Xh, gh = h[feature_columns(h)], runs(h)
    for t in COMPONENTS:
        yield "Hydraulic", TARGET_SHORT[t], Xh, h[t], "macro", gh


def tree_params(dataset: str, task: str) -> dict:
    """Ρυθμίσεις δέντρου για την εργασία, ή οι γενικές του dataset αν δεν έχει δικές της."""
    return TREE_PARAMS.get((dataset, task), TREE_PARAMS.get((dataset, "*"), {}))
