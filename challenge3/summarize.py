"""Reads every results/*.json and prints/saves one comparison table (same folds, same metric for all models)."""
import json
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parent / "results"
rows = []
for f in sorted(RES.glob("*.json")):
    r = json.loads(f.read_text())
    rows.append({"model": r["model"], "default_val_rmse": r["baseline"]["val_rmse_mean"],
                 "tuned_val_rmse": r["tuned"]["val_rmse_mean"], "val_std": r["tuned"]["val_rmse_std"],
                 "train_rmse": r["tuned"]["train_rmse_mean"], "gap": r["tuned"]["val_rmse_mean"] - r["tuned"]["train_rmse_mean"],
                 "settings_tried": r["n_settings"], "seconds": r["seconds"], "best_params": r["best_params"]})
df = pd.DataFrame(rows).sort_values("tuned_val_rmse").reset_index(drop=True)
df.to_csv(RES / "summary.csv", index=False)
pd.set_option("display.width", 200, "display.max_colwidth", 70)
print(df.round(4).to_string(index=False))
