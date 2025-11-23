#!/bin/bash
# Run dense model importance analysis on representative layers
# This analyzes temporal dynamics WITHOUT pruning

set -e

MODEL="state-spaces/mamba-370m"
DATASET="wikitext2"
SPARSITY=0.5
NSAMPLES=128
EXPERIMENT_NAME="importance_analysis_$(date +%Y-%m-%d_%H-%M-%S)"

echo "========================================="
echo "Dense Model Importance Analysis"
echo "========================================="
echo "Model: $MODEL"
echo "Dataset: $DATASET"
echo "Sparsity: $SPARSITY (for hypothetical pruning)"
echo "Samples: $NSAMPLES"
echo "Experiment: $EXPERIMENT_NAME"
echo "Layers: 0, 15, 31 (representative early/mid/late)"
echo "========================================="
echo ""
echo "This analysis runs on the DENSE (unpruned) model"
echo "to understand pure temporal dynamics without"
echo "the confounding effects of cascading pruning."
echo ""
echo "========================================="
echo ""

# Run importance analysis on representative layers
echo "Running importance analysis..."
python main.py $MODEL $DATASET \
  --method sparsessm_importance_analysis \
  --sparsity $SPARSITY \
  --nsamples $NSAMPLES \
  --experiment_name $EXPERIMENT_NAME \
  --minlayer 0 \
  --maxlayer 1 \
  --prune_A True

python main.py $MODEL $DATASET \
  --method sparsessm_importance_analysis \
  --sparsity $SPARSITY \
  --nsamples $NSAMPLES \
  --experiment_name $EXPERIMENT_NAME \
  --minlayer 15 \
  --maxlayer 16 \
  --prune_A True

python main.py $MODEL $DATASET \
  --method sparsessm_importance_analysis \
  --sparsity $SPARSITY \
  --nsamples $NSAMPLES \
  --experiment_name $EXPERIMENT_NAME \
  --minlayer 31 \
  --maxlayer 32 \
  --prune_A True

echo ""
echo "========================================="
echo "Analysis complete!"
echo "========================================="
echo ""

# Find the output directory
EXP_DIR="experiments/$EXPERIMENT_NAME"

if [ ! -d "$EXP_DIR" ]; then
    echo "ERROR: Could not find experiment output directory"
    exit 1
fi

echo "Results saved in: $EXP_DIR"
echo ""
echo "Key findings in:"
find "$EXP_DIR" -name "importance_analysis.json" -exec echo "  {}" \;
echo ""
echo "========================================="
echo "Next Steps:"
echo "========================================="
echo "1. Review importance_analysis.json for each layer"
echo "2. Check if stability actually occurs (Jaccard >= 0.85)"
echo "3. Compare stability timesteps across layers"
echo "4. Analyze parameter consistency (always/never/sometimes pruned)"
echo "5. Compare with dual-mask results (when fixed)"
echo ""
