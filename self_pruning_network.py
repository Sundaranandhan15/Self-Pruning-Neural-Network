"""
Self-Pruning Neural Network for CIFAR-10 Classification
========================================================
Tredence AI Engineering Intern – Case Study Solution

This script implements a feed-forward neural network that learns to prune
itself during training via learnable gate parameters and L1 sparsity regularization.

Author  : [Your Name]
Dataset : CIFAR-10 (via torchvision)
Framework: PyTorch
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")          # headless-safe backend


# ─────────────────────────────────────────────────────────────────────────────
# PART 1 ── PrunableLinear Layer
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that associates every weight with a
    learnable gate scalar (via a sigmoid-activated 'gate_score').

    Forward pass:
        gates        = sigmoid(gate_scores)          # ∈ (0, 1) per weight
        pruned_w     = weight * gates                # element-wise mask
        output       = pruned_w @ x.T + bias

    Because both `weight` and `gate_scores` are nn.Parameters, gradients flow
    through both automatically via PyTorch autograd.  The sigmoid is
    differentiable everywhere, so no custom backward is required.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard linear weight and bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores – same shape as weight; initialised near 0 so that
        # sigmoid(gate_scores) ≈ 0.5 at the start (no bias toward pruning).
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming-uniform init for the weight (same as nn.Linear default)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1 – convert raw scores to gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2 – apply gates element-wise to the weight matrix
        pruned_weights = self.weight * gates

        # Step 3 – standard linear operation with pruned weights
        return F.linear(x, pruned_weights, self.bias)

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of current gate values (used as the sparsity penalty)."""
        gates = torch.sigmoid(self.gate_scores)
        return gates.abs().sum()          # gates ≥ 0 so abs is redundant, but explicit

    def compute_sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of weights whose gate < threshold (i.e. effectively pruned)."""
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores)
            pruned = (gates < threshold).float().mean().item()
        return pruned

    def get_gate_values(self) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores).cpu().numpy().flatten()


# ─────────────────────────────────────────────────────────────────────────────
# Network Architecture
# ─────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward network built entirely from PrunableLinear layers.
    Input  : 32×32×3 CIFAR-10 images  → flattened to 3072
    Output : 10-class logits
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            PrunableLinear(3072, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            PrunableLinear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            PrunableLinear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten spatial dims
        return self.layers(x)

    def prunable_layers(self):
        """Yield all PrunableLinear modules in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def total_sparsity_loss(self) -> torch.Tensor:
        """Sum the L1 gate penalty across all prunable layers."""
        return sum(layer.sparsity_loss() for layer in self.prunable_layers())

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Average gate sparsity across all prunable layers."""
        values = [layer.compute_sparsity(threshold) for layer in self.prunable_layers()]
        return float(np.mean(values))

    def all_gate_values(self) -> np.ndarray:
        """Concatenate gate values from every prunable layer."""
        return np.concatenate([layer.get_gate_values() for layer in self.prunable_layers()])


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(batch_size: int = 128):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True,  download=True, transform=transform_train)
    test_set  = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=256,
                              shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# PART 3 ── Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, lam: float):
    model.train()
    total_loss = total_correct = total_samples = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)

        # Classification loss
        clf_loss = F.cross_entropy(logits, labels)

        # Sparsity regularisation  (L1 on all sigmoid gates)
        sp_loss  = model.total_sparsity_loss()

        # Total loss
        loss = clf_loss + lam * sp_loss
        loss.backward()
        optimizer.step()

        total_loss    += loss.item() * images.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += images.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_correct = total_samples = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += images.size(0)

    return total_correct / total_samples


def train_and_evaluate(lam: float, epochs: int, device, train_loader, test_loader):
    """Full training run for a given lambda; returns (test_acc, sparsity, gate_values)."""
    print(f"\n{'='*55}")
    print(f"  Training  λ = {lam}")
    print(f"{'='*55}")

    model     = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, lam)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            sp = model.overall_sparsity()
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Loss {train_loss:.4f} | "
                  f"TrainAcc {train_acc*100:.1f}% | "
                  f"Sparsity {sp*100:.1f}%")

    test_acc = evaluate(model, test_loader, device)
    sparsity = model.overall_sparsity()
    gate_vals = model.all_gate_values()

    print(f"\n  ▶ Test Accuracy : {test_acc*100:.2f}%")
    print(f"  ▶ Sparsity Level: {sparsity*100:.2f}%")
    return test_acc, sparsity, gate_vals


# ─────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_distribution(gate_values: np.ndarray, lam: float, save_path: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gate_values, bins=100, color="steelblue", edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Gate Value  (sigmoid output)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Distribution of Final Gate Values  (λ = {lam})", fontsize=13)
    ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2,
               label="Pruning threshold (0.01)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Gate distribution plot saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS       = 30
    LAMBDAS      = [1e-5, 1e-4, 1e-3]   # low / medium / high sparsity penalty
    BEST_LAM_IDX = 1                     # medium lambda treated as "best"

    print(f"Device : {device}")
    print(f"Epochs : {EPOCHS}")
    print(f"Lambdas: {LAMBDAS}\n")

    train_loader, test_loader = get_dataloaders()

    results = {}
    for lam in LAMBDAS:
        test_acc, sparsity, gate_vals = train_and_evaluate(
            lam, EPOCHS, device, train_loader, test_loader)
        results[lam] = {"test_acc": test_acc,
                        "sparsity": sparsity,
                        "gate_vals": gate_vals}

    # ── Summary table ────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"{'Lambda':<12} {'Test Accuracy':>15} {'Sparsity Level':>16}")
    print("-"*55)
    for lam, r in results.items():
        print(f"{lam:<12.0e} {r['test_acc']*100:>14.2f}%  {r['sparsity']*100:>14.2f}%")
    print("="*55)

    # ── Plot gate distribution for best model ────────────────────────────────
    best_lam = LAMBDAS[BEST_LAM_IDX]
    plot_gate_distribution(
        results[best_lam]["gate_vals"],
        lam=best_lam,
        save_path="gate_distribution.png"
    )

    print("\n[Done] All experiments complete.")


if __name__ == "__main__":
    main()
