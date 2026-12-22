"""Stage the original authors' released per-fold CV weights for step_counting/inference.py.

    python scripts/prepare_released_weights.py            # -> runs/released/{clemson,oxwalk}/fold_XX/

Source: runs/temporal-step-supervision-main-weights.zip (extracted next to it if the folder is missing).
  clemson/clemson_wrist_hybrid_scheduled/fold_01..15/  model.pt, bin_ranges.csv, metrics_fold.csv
  oxwalk/oxwalk_wrist_hybrid_scheduled/fold_01..10/    model.pt, metrics_fold.csv   (NO bin_ranges.csv)
The OxWalk raster ranges were not saved. They are recomputed EXACTLY (float32) from the OxWalk wrist data with the
authors' own code: training subjects = all - test (metrics_fold.csv) - validation (split_train_val_subjects, seed 42+fold),
then compute_fold_bin_minmax_from_xyz (p0.5/p99.5). Each is checked against the 6-decimal values printed in
training.log ("Fold per-axis BIN ranges"). The log values alone are NOT good enough: AX3 samples are quantised and
many sit exactly on raster bin edges, so a <1e-6 range change moved fold-1 subject P21 by 20 %
(tests/check_released_parity.py). Without that data the script now stops rather than silently using the log values (--allow_log_ranges overrides).
The source folder is never modified. These are held-out CV models (each fold model never saw its own
test subjects); there is no released model trained on all participants.
"""
import argparse
import re
import sys
import shutil
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SUB = {"clemson": ("clemson/clemson_wrist_hybrid_scheduled", 15), "oxwalk": ("oxwalk/oxwalk_wrist_hybrid_scheduled", 10)}


def parse_oxwalk_ranges(log_path):
    """{fold: (vmins[3], vmaxs[3])} from the OxWalk training.log."""
    out, fold, lines = {}, None, Path(log_path).read_text().splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^Fold (\d+) \| device", line)
        if m:
            fold = int(m.group(1))
        if line.startswith("Fold per-axis BIN ranges"):
            if fold is None or fold in out:
                raise RuntimeError(f"unexpected BIN ranges block at line {i + 1} (fold={fold})")
            vals = {}
            for l2 in lines[i + 1:i + 4]:
                a = re.match(r"^\s*axis(\d): \[(-?[\d.]+), (-?[\d.]+)\]", l2)
                if not a:
                    raise RuntimeError(f"cannot parse range line {l2!r}")
                vals[int(a.group(1))] = (float(a.group(2)), float(a.group(3)))
            out[fold] = ([vals[c][0] for c in range(3)], [vals[c][1] for c in range(3)])
    return out


def exact_oxwalk_ranges(oxwalk_root, fold_dirs, log_ranges, tol=2e-6):
    """{fold: (vmins, vmaxs)} recomputed from the data exactly as train_one_fold did; checked against the log."""
    import numpy as np
    from step_counting.oxwalk.code.train_utils import compute_fold_bin_minmax_from_xyz, split_train_val_subjects
    files = sorted(Path(oxwalk_root).glob("P*_wrist25.csv"))
    if len(files) != 39:
        raise RuntimeError(f"expected 39 OxWalk wrist files in {oxwalk_root}, found {len(files)}")
    xyz = {f.name.split("_")[0]: pd.read_csv(f)[["x", "y", "z"]].to_numpy(np.float32) for f in files}
    out = {}
    for k, d in fold_dirs.items():
        test = set(pd.read_csv(d / "metrics_fold.csv").Subject)
        train, _ = split_train_val_subjects(sorted(set(xyz) - test), val_ratio=0.2, seed=42 + k)
        vmins, vmaxs = compute_fold_bin_minmax_from_xyz([xyz[s] for s in train], low_p=0.5, high_p=99.5, fallback=1.7)
        err = max(np.abs(vmins - log_ranges[k][0]).max(), np.abs(vmaxs - log_ranges[k][1]).max())
        if err > tol:
            raise RuntimeError(f"fold {k}: recomputed ranges differ from training.log by {err:.2e} - wrong data or split")
        out[k] = (vmins.tolist(), vmaxs.tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ROOT / "runs/temporal-step-supervision-main-weights.zip"))
    ap.add_argument("--src", default=str(ROOT / "runs/temporal-step-supervision-main-weights"))
    ap.add_argument("--out", default=str(ROOT / "runs/released"))
    ap.add_argument("--allow_log_ranges", action="store_true",
                    help="proceed with the 6-decimal training.log OxWalk ranges when the wrist data is absent "
                         "(degraded: breaks released-model parity on some subjects)")
    ap.add_argument("--oxwalk_root", default=str(ROOT / "data/oxwalk/OxWalk_Dec2022/Wrist_25Hz"),
                    help="original OxWalk Wrist_25Hz CSVs (x,y,z identical to the realigned-label copy)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if not src.exists():
        print(f"extracting {a.zip} -> {src}")
        with zipfile.ZipFile(a.zip) as z:
            z.extractall(src)

    ranges = parse_oxwalk_ranges(src / SUB["oxwalk"][0] / "training.log")
    if sorted(ranges) != list(range(1, 11)):
        raise RuntimeError(f"expected OxWalk ranges for folds 1-10, got {sorted(ranges)}")
    ox_dirs = {k: src / SUB["oxwalk"][0] / f"fold_{k:02d}" for k in range(1, 11)}
    if Path(a.oxwalk_root).exists():
        ranges = exact_oxwalk_ranges(a.oxwalk_root, ox_dirs, ranges)
        print("OxWalk ranges: recomputed exactly from the data (all 10 folds agree with training.log)")
    elif a.allow_log_ranges:
        print(f"WARNING: {a.oxwalk_root} not found - using the 6-decimal training.log ranges because "
              "--allow_log_ranges was passed; held-out predictions can then differ by up to ~20 % for some "
              "subjects (bin-edge sensitivity), and tests/check_released_parity.py will fail on OxWalk")
    else:
        raise SystemExit(
            f"ERROR: {a.oxwalk_root} not found, so the OxWalk raster ranges cannot be recomputed from the data.\n"
            "Falling back to the 6-decimal training.log ranges silently produces weights that miss the authors'\n"
            "held-out predictions by up to ~20 % on some subjects (fold 1 / P21), which is why this is now an error\n"
            "rather than a warning: it went unnoticed once because the fold folders look complete either way.\n"
            "Copy the OxWalk wrist data to that path, or pass --oxwalk_root, or pass --allow_log_ranges if you\n"
            "really want the degraded ranges.")

    for ds, (sub, n) in SUB.items():
        for k in range(1, n + 1):
            s, d = src / sub / f"fold_{k:02d}", out / ds / f"fold_{k:02d}"
            d.mkdir(parents=True, exist_ok=True)
            for f in ("model.pt", "metrics_fold.csv", "bin_ranges.csv"):
                if (s / f).exists():
                    shutil.copy2(s / f, d / f)
            if ds == "oxwalk":
                vmins, vmaxs = ranges[k]
                pd.DataFrame({"channel": range(3), "vmin": vmins, "vmax": vmaxs}).to_csv(d / "bin_ranges.csv", index=False)
            if not all((d / f).exists() for f in ("model.pt", "bin_ranges.csv", "metrics_fold.csv")):
                raise RuntimeError(f"incomplete fold folder {d}")
        for f in ("config.txt", "metrics_all_folds.csv", "summary_all_folds.csv", "summary_by_condition_all_folds.csv"):
            if (src / sub / f).exists():
                shutil.copy2(src / sub / f, out / ds / f)
        print(f"{ds}: {n} folds -> {out / ds}")


if __name__ == "__main__":
    main()
