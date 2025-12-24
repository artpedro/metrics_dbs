import os
import json
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# --- match these to your training script ---
DATA_PATH = "mer_features_all_46.csv"
GROUP_COL = "patient_folder"
FEATURE_COLS = ["avg_diag_line_len","shannon_entropy","sample_entropy","katz_fd","epsilon",
                "RR","DET","L_rqa","ENT_rqa","lyapunov","hurst","dfa","higuchi",
                "perm_entropy","lzc","apen","tsallis_ent"]

N_SPLITS = 5
TEST_GROUP_FRACTION = 0.2
SEED = 0

OUT_DIR = "outputs"   # same as in training
BEST_META_JSON = None  # if you know the exact file, put it here, else we find it

def find_best_meta_json(out_dir: str) -> str:
    # crude search: pick the first file that ends with "_meta.json"
    for fname in os.listdir(out_dir):
        if fname.startswith("best_") and fname.endswith("_meta.json"):
            return os.path.join(out_dir, fname)
    raise FileNotFoundError("Could not find a best_*_meta.json in OUT_DIR")

def main():
    df = pd.read_csv(DATA_PATH)

    meta_path = BEST_META_JSON or find_best_meta_json(OUT_DIR)
    with open(meta_path, "r") as f:
        best_meta = json.load(f)

    best_model_name = best_meta["model"]
    best_split_id = int(best_meta["split_id"])

    print(f"Best model: {best_model_name}")
    print(f"Best split_id: {best_split_id}")

    # Recreate outer splits
    outer = GroupShuffleSplit(
        n_splits=N_SPLITS,
        test_size=TEST_GROUP_FRACTION,
        random_state=SEED,
    )

    best_test_idx = None
    for sid, (_, test_idx) in enumerate(
        outer.split(df[FEATURE_COLS], df["class"], groups=df[GROUP_COL])
    ):
        if sid == best_split_id:
            best_test_idx = test_idx
            break

    if best_test_idx is None:
        raise RuntimeError(f"Could not reconstruct outer split {best_split_id}.")

    test_df = df.iloc[best_test_idx]
    test_patients = sorted(test_df[GROUP_COL].unique())

    print("\nPatients used as TEST for this best model:")
    for p in test_patients:
        print("  -", p)

if __name__ == "__main__":
    main()
