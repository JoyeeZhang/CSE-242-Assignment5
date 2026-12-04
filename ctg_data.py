from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_URL = "https://archive.ics.uci.edu/static/public/193/data.csv"
FEATURES = (
    "LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV",
    "MLTV", "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean",
    "Median", "Variance", "Tendency",
)
LABELS = ("Normal", "Suspect", "Pathologic")


def load_ctg(path=None):
    """Return the official 21 features and the NSP labels encoded as 1–3."""
    if path is None:
        with urlopen(DATA_URL, timeout=30) as response:
            lines = response.read().decode("utf-8-sig").splitlines()
    else:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()

    # An explicit feature list excludes the expert-assigned CLASS label.
    header = lines[0].split(",")
    columns = [header.index(name) for name in (*FEATURES, "NSP")]
    data = np.loadtxt(lines[1:], delimiter=",", usecols=columns, ndmin=2)
    features, labels = data[:, :-1], data[:, -1]
    if not np.isfinite(features).all() or not np.isin(labels, [1, 2, 3]).all():
        raise ValueError("The CTG file must contain finite features and NSP codes 1–3.")
    return features, labels.astype(int)


def split_ctg(features, labels, seed=42):
    """Return (X, y) pairs for train, validation, and test."""
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_holdout, y_holdout, test_size=0.50, random_state=seed, stratify=y_holdout
    )
    scaler = StandardScaler().fit(x_train)
    return tuple(
        (scaler.transform(x), y)
        for x, y in ((x_train, y_train), (x_val, y_val), (x_test, y_test))
    )
