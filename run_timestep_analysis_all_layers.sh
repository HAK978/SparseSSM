#!/bin/bash
# Run timestep analysis for all 48 layers and generate GIFs

set -e

MODEL="state-spaces/mamba-370m"
DATASET="wikitext2"
SPARSITY=0.5
NSAMPLES=128
EXPERIMENT_NAME="timestep_all_layers_$(date +%Y-%m-%d_%H-%M-%S)"

echo "========================================="
echo "Timestep Analysis for All Layers"
echo "========================================="
echo "Model: $MODEL"
echo "Dataset: $DATASET"
echo "Sparsity: $SPARSITY"
echo "Samples: $NSAMPLES"
echo "Experiment: $EXPERIMENT_NAME"
echo "========================================="
echo ""

# Run the experiment for all layers
echo "Running timestep analysis experiment..."
echo "Note: Script may error during evaluation phase, but analysis data will be saved."
echo ""

# Run and ignore evaluation error
python main.py $MODEL $DATASET \
  --method sparsessm_timestep_analysis \
  --sparsity $SPARSITY \
  --nsamples $NSAMPLES \
  --experiment_name $EXPERIMENT_NAME \
  --minlayer 0 \
  --maxlayer 48 \
  --prune_A True || echo "Analysis completed (evaluation skipped)"

echo ""
echo "========================================="
echo "Experiment complete!"
echo "========================================="
echo ""

# Find the output directory
EXP_DIR=$(find experiments/$EXPERIMENT_NAME -type d -name "timestep_analysis" | head -1)

if [ -z "$EXP_DIR" ]; then
    echo "ERROR: Could not find experiment output directory"
    exit 1
fi

echo "Output directory: $EXP_DIR"
echo ""
echo "========================================="
echo "Generating GIFs for all layers..."
echo "========================================="
echo ""

# Generate GIFs for each layer
LAYER_DIRS=$(find $EXP_DIR -type d -name "timestep_masks" | sort)
TOTAL_LAYERS=$(echo "$LAYER_DIRS" | wc -l)
CURRENT=0

for MASK_DIR in $LAYER_DIRS; do
    CURRENT=$((CURRENT + 1))
    LAYER_NAME=$(basename $(dirname $MASK_DIR))

    echo "[$CURRENT/$TOTAL_LAYERS] Generating GIF for $LAYER_NAME..."

    # Check if GIF already exists
    if [ -f "$MASK_DIR/mask_evolution_animation.gif" ]; then
        echo "  ✓ GIF already exists, skipping..."
    else
        # Generate GIF
        python visualize_all_timestep_masks.py "$MASK_DIR" --fps 20
        echo "  ✓ Complete"
    fi
    echo ""
done

echo ""
echo "========================================="
echo "ALL DONE!"
echo "========================================="
echo ""
echo "Results saved in: experiments/$EXPERIMENT_NAME"
echo ""
echo "GIF locations:"
for MASK_DIR in $LAYER_DIRS; do
    LAYER_NAME=$(basename $(dirname $MASK_DIR))
    echo "  $LAYER_NAME: $MASK_DIR/mask_evolution_animation.gif"
done
