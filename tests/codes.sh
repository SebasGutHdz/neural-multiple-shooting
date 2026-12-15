#################### Evaluate numerical ablation study ############
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 \
python \
-m NMS.cli.evaluate_numerical_ablation \
outputs/cuda3_numerical_ablation/<study-directory>
