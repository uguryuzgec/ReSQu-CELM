"""Retrieve and audit the original UCI Dry Bean ARFF for external validation."""
from pathlib import Path
from io import BytesIO
import hashlib
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.io import arff


os.environ.pop("SSLKEYLOGFILE", None)
ROOT = Path(__file__).resolve().parent / "external_data" / "dry_bean"
URL = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    archive_path = ROOT / "dry_bean_uci.zip"
    if not archive_path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive_path.write_bytes(response.read())
    with zipfile.ZipFile(BytesIO(archive_path.read_bytes())) as z:
        name = "DryBeanDataset/Dry_Bean_Dataset.arff"
        payload = z.read(name)
    arff_path = ROOT / "Dry_Bean_Dataset.arff"
    arff_path.write_bytes(payload)
    raw, _ = arff.loadarff(arff_path)
    frame = pd.DataFrame(raw)
    frame["Class"] = frame["Class"].str.decode("utf-8")
    print("URL", URL)
    print("ZIP SHA256", hashlib.sha256(archive_path.read_bytes()).hexdigest())
    print("ARFF SHA256", hashlib.sha256(payload).hexdigest())
    print("SHAPE", frame.shape)
    print("CLASS COUNTS", frame["Class"].value_counts().to_dict())
    print("MISSING CELLS", int(frame.isna().sum().sum()))
    print("EXACT DUPLICATE ROWS", int(frame.duplicated().sum()))
    print("DUPLICATE FEATURES", int(frame.drop(columns="Class").duplicated().sum()))
    if frame.drop(columns="Class").duplicated().any():
        print("CONFLICTING DUPLICATE LABELS", int((frame.groupby(list(frame.columns[:-1]))["Class"].nunique() > 1).sum()))
    print("FINITE FEATURES", bool(np.isfinite(frame.drop(columns="Class").to_numpy(float)).all()))


if __name__ == "__main__":
    main()
