import pandas as pd
import os
import argparse

# For mapping the threshold rule/source
RULE_MAP = {
    "f1_max": "F1 Max",
    "cer_le_0.00%": "CER=0",
    "cer_le_1.00%": "CER<1",
    "cer_le_3.00%": "CER<3"
}

def process_file(input_path):
    base, ext = os.path.splitext(input_path)
    output_path = f"{base}_clean.csv"

    df = pd.read_csv(input_path)

    def fmt_threshold(x):
        return f"{x:.4f}"

    def fmt_percent(x):
        return f"{x*100:.1f}"

    def fmt_distance(dist, adj):
        return f"{dist*100:.1f} ({adj:.4f})"

    def rule_map(x):
        return RULE_MAP.get(x, x)

    out = pd.DataFrame({
        "threshold rule": df["source"].apply(rule_map),
        "threshold": df["threshold"].apply(fmt_threshold),
        "F1=0 [count]": df["mistakes"],
        "Critical Errors [count]": df["catastrophic_errors"],
        "Critical Errors [%]": (df["catastrophic_errors"] / df["total_samples"] * 100).round(1),
        "Flat F1 [%]": df["macro_fbeta"].apply(fmt_percent),
        "Overlap F1 [%]": df["macro_fbeta_overlap"].apply(fmt_percent),
        "Distance F1 [%] (adj.)": [
            fmt_distance(d, a) for d, a in zip(df["macro_fbeta_distance"], df["macro_fbeta_distance_adj"])
        ]
    })

    out.to_csv(output_path, index=False)
    print(f"Saved cleaned table to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Find and clean all metrics tables in a folder tree.")
    parser.add_argument("--search-dir", required=True, help="Folder to search in recursively")
    parser.add_argument("--filename", default="metrics.csv", help="Filename to look for (default: metrics.csv)")
    args = parser.parse_args()

    found = 0
    for root, dirs, files in os.walk(args.search_dir):
        if args.filename in files:
            file_path = os.path.join(root, args.filename)
            print(f"Processing: {file_path}")
            process_file(file_path)
            found += 1

    if found == 0:
        print(f"No files named '{args.filename}' found in {args.search_dir}")

if __name__ == "__main__":
    main()
