# CS540 A1: 3D shape classifier

A fully connected network (1024, 64, 32, 3) in PyTorch that classifies 32 x 32 greyscale images of spheres, cubes and tetrahedra.

## About this version

This is an earlier version (v4) of the training script. The team is set to sphere (0) and file paths resolve relative to the script. This copy has not been run end to end, and the submitted weights and final results are not included.

Known limits of this version: `q6_trained_predictions.txt` is an ensemble average, so it will not match a single forward pass of the saved weights. The score function also subtracts a network size penalty.

## Running it

1. `pip install torch numpy tqdm`
2. Beside `train.py`, add a `Training files` folder (file names containing sphere, cube or tetrahedron) and `simple_test_set_fixed.txt`. Course data is not included.
3. `python train.py`
