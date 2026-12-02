"""Run an evaluation config one method at a time, saving each result as it ends.

Useful on Colab, where sessions can drop: every finished method is copied to
--save-dir (e.g. Google Drive) and skipped when the command is run again.

Usage:
    python -m src.run_methods --config configs/e3_cdlD.yaml \
        --save-dir /content/drive/MyDrive/neural-ofdm/e3
Writes results/<name>_<method>.csv (+ a copy in --save-dir).
"""
import argparse
import copy
import os
import shutil
import subprocess
import sys

import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--save-dir", required=True)
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs("configs/generated", exist_ok=True)

    for m in cfg["methods"]:
        name = f"{cfg['name']}_{m}"
        saved = os.path.join(args.save_dir, name + ".csv")
        if os.path.exists(saved):
            print(f"[skip] {name}: already in {args.save_dir}")
            os.makedirs("results", exist_ok=True)
            shutil.copy(saved, os.path.join("results", name + ".csv"))
            continue
        sub = copy.deepcopy(cfg)
        sub.update(name=name, methods=[m])
        sub_path = os.path.join("configs/generated", name + ".yaml")
        with open(sub_path, "w") as f:
            yaml.safe_dump(sub, f, sort_keys=False)
        print(f"\n######## {name} ########", flush=True)
        subprocess.run([sys.executable, "-m", "src.evaluate", "--config", sub_path],
                       check=True)
        shutil.copy(os.path.join("results", name + ".csv"), saved)
        print(f"[saved] {saved}", flush=True)


if __name__ == "__main__":
    main()
