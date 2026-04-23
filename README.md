# Self-Pruning-Neural-Network
Implementation of a self-pruning neural network in PyTorch where each weight is associated with a learnable sigmoid gate. The model learns to dynamically prune its own connections during training using L1 sparsity regularization. Includes full training pipeline on CIFAR-10, lambda trade-off analysis, and gate distribution visualization.
