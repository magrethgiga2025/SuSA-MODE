"""Download the high-dimensional (scikit-feature) and pilot datasets into code/data_fs/.
Tries several known locations of the scikit-feature .mat files and checks every file."""
import urllib.request
from pathlib import Path
import numpy as np
from fs2_data import HIGHDIM, PILOT, OPENML, DATA_DIRS, load_raw

OUT = DATA_DIRS[0]; OUT.mkdir(exist_ok=True)
URLS = ["https://jundongl.github.io/scikit-feature/files/datasets/{}.mat",
        "http://featureselection.asu.edu/files/datasets/{}.mat",
        "https://github.com/jundongl/scikit-feature/raw/master/skfeature/data/{}.mat"]

for name in HIGHDIM + [p for p in PILOT if p not in OPENML]:
    f = OUT / f"{name}.mat"
    if not f.exists():
        for u in URLS:
            try:
                urllib.request.urlretrieve(u.format(name), f)
                from scipy.io import loadmat
                m = loadmat(f); assert "X" in m and "Y" in m
                print(f"downloaded {name:12s} from {u.format(name)}"); break
            except Exception as e:
                f.unlink(missing_ok=True)
        else:
            print(f"FAILED     {name:12s}: download it by hand from the scikit-feature datasets page into {OUT}")
            continue
for name in HIGHDIM + PILOT:
    try:
        X, y = load_raw(name)
        print(f"{name:12s} samples {X.shape[0]:5d}  features {X.shape[1]:6d}  classes {len(np.unique(y)):3d}"
              f"  missing {int(np.isnan(X).sum())}  smallest class {np.bincount(y).min()}")
    except Exception as e:
        print(f"{name:12s} NOT AVAILABLE: {type(e).__name__}: {e}")
