#!/bin/bash
set -e

echo "Starting CUDA Image Processing..."

make

./image_processor --input data/images --output results --operation all

echo "Image processing completed!"
