#!/bin/bash
\
DATASET_ROOT="/Users/adebnath/Documents/Machine_Learning_bioe245/coding_hw/BIOE245_2026_CodingHW/dataset/PathMNIST"
OUTPUT_ROOT="/Users/adebnath/Documents/Machine_Learning_bioe245/coding_hw/BIOE245_2026_CodingHW/dataset/PathMNIST_ResNet18"

python ./train_and_eval.py \
    --download \
    --output_root ${OUTPUT_ROOT} \
    --gpu_ids 0 \
    --dataset_root ${DATASET_ROOT}