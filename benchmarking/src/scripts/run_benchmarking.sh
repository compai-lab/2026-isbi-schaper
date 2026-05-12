#!/bin/bash

# Usage: ./run_all.sh <config_path> <run_dir> [--siglip]

set -e

CONFIG="$1"
RUN_DIR="$2"
SIGLIP=0
CER_FILENAME="catastrophic_error_comparison.csv"
CER_CLEAN_FILENAME="catastrophic_error_comparison_clean.csv"
INTERMEDIATE_RESULTS="intermediate_results.pkl.gz"
POSET_EDGES="/home/iml/ben.schaper/masters-thesis/medical-vlm/thesis/data/padchest/poset/edges.csv"
POSET_LABELS="/home/iml/ben.schaper/masters-thesis/medical-vlm/thesis/data/padchest/poset/labels.csv"

if [[ "$3" == "--siglip" ]]; then
    SIGLIP=1
fi

if [[ -z "$CONFIG" || -z "$RUN_DIR" ]]; then
    echo "Usage: $0 <config_path> <run_dir> [--siglip]"
    exit 1
fi

if [[ "$SIGLIP" -eq 1 ]]; then
    python run_inference_siglip.py "$CONFIG"
else
    python run_inference.py "$CONFIG"
fi

python select_threshold.py "$CONFIG"
python evaluate_quantitative.py "$CONFIG"
python compute_cer.py "$CONFIG"

python utils/convert_cer_table.py --search-dir "$RUN_DIR" --filename "$CER_FILENAME"

python utils/add_ci_to_threshold_table.py \
    --csv "$RUN_DIR/$CER_CLEAN_FILENAME" \
    --results "$RUN_DIR/$INTERMEDIATE_RESULTS" \
    --poset_edges "$POSET_EDGES" \
    --poset_labels "$POSET_LABELS"

python utils/folder_tables_to_pdf.py "$RUN_DIR"