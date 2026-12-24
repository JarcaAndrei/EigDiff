#!/bin/bash

MODEL_NAME="runwayml/stable-diffusion-v1-5"
DATASET_NAME="rapidata"          # pickapic-anonymous/pickapic_v1 | rapidata | hpdv2
TRAIN_DATA_DIR="."               # dir holding the local datasets built by create_*.py, this hyperparam needs to be omitted if using cache_dir for pick-a-pic
CACHE_DIR="path/to/cache"

SEEDS=(42 43 44)
STRATEGY="eigdiff"               # eigdiff | kcenter | facility_location | kmeans++ | semdedup (same budget)
# rapidata DPO settings
BUDGET=7168
THRESHOLD=0.2
MAX_STEPS=3584                   # kcenter, kmeans++ and semdedup on rapidata keep 4,888 rows, 2444 for the same epochs
WARMUP=150
BATCH_SIZE=6
BETA_DPO=2000
LR=1e-5

for seed in "${SEEDS[@]}"; do
    # runs resume from --output_dir, so use a separate OUTPUT per variant
    OUTPUT="${seed}_${BUDGET}_${STRATEGY}_sd15_${DATASET_NAME//\//_}"
    accelerate launch --mixed_precision="fp16" train.py \
        --output_dir "$OUTPUT" \
        --seed "$seed" \
        --pretrained_model_name_or_path="$MODEL_NAME" \
        --dataset_name="$DATASET_NAME" \
        --train_data_dir="$TRAIN_DATA_DIR" \
        --cache_dir="$CACHE_DIR" \
        --train_batch_size="$BATCH_SIZE" \
        --dataloader_num_workers=1 \
        --gradient_accumulation_steps=1 \
        --max_train_steps="$MAX_STEPS" \
        --lr_scheduler="constant_with_warmup" \
        --lr_warmup_steps="$WARMUP" \
        --learning_rate="$LR" \
        --checkpointing_steps "$MAX_STEPS" \
        --beta_dpo "$BETA_DPO" \
        --budget="$BUDGET" \
        --threshold="$THRESHOLD" \
        --strategy="$STRATEGY"
        # --random         # random-selection ablation
        # --full           # full-scale baseline (no selection)

    sleep 30
done