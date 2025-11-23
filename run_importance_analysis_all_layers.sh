#!/bin/bash
# Run dense model importance analysis on ALL 48 layers
# This analyzes temporal dynamics WITHOUT pruning

set -e

MODEL="state-spaces/mamba-370m"
DATASET="wikitext2"
SPARSITY=0.5
NSAMPLES=128
EXPERIMENT_NAME="importance_all_layers_$(date +%Y-%m-%d_%H-%M-%S)"

echo "========================================="
echo "Dense Model Importance Analysis - ALL 48 LAYERS"
echo "========================================="
echo "Model: $MODEL"
echo "Dataset: $DATASET"
echo "Sparsity: $SPARSITY (for hypothetical pruning)"
echo "Samples: $NSAMPLES"
echo "Experiment: $EXPERIMENT_NAME"
echo "Layers: 0-47 (ALL layers)"
echo "========================================="
echo ""
echo "This analysis runs on the DENSE (unpruned) model"
echo "to understand pure temporal dynamics without"
echo "the confounding effects of cascading pruning."
echo ""
echo "NO EVALUATION WILL BE RUN - analysis only!"
echo "========================================="
echo ""

# Run importance analysis on ALL layers (0-47)
echo "Running importance analysis for ALL 48 layers..."
echo "Note: Script will error during evaluation phase, but analysis data will be saved."
echo ""

# Run and ignore evaluation error (analysis completes before evaluation)
python main.py $MODEL $DATASET \
  --method sparsessm_importance_analysis \
  --sparsity $SPARSITY \
  --nsamples $NSAMPLES \
  --experiment_name $EXPERIMENT_NAME \
  --minlayer 0 \
  --maxlayer 48 \
  --prune_A True 2>&1 | tee analysis.log || true

echo ""
echo "Analysis phase completed (evaluation phase skipped/failed as expected)"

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
echo "Checking saved analysis files:"
ANALYSIS_FILES=$(find "$EXP_DIR" -name "importance_analysis.json" 2>/dev/null | wc -l)
echo "Found $ANALYSIS_FILES analysis files"
echo ""

if [ $ANALYSIS_FILES -gt 0 ]; then
    echo "Analysis files location:"
    find "$EXP_DIR" -name "importance_analysis.json" | head -10
    echo ""
fi

echo "========================================="
echo "Summary:"
echo "========================================="
echo "Total layers analyzed: $ANALYSIS_FILES / 48"
echo "Experiment directory: $EXP_DIR"
echo ""
