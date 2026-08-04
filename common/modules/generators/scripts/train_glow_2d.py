"""Train and visualize Glow (normalizing flow) on simple 2D distributions.

Verifies the Glow implementation by learning Swiss roll, Gaussian mixture,
or circle distributions and visualizing training convergence and generated
samples.  Unlike diffusion / flow matching, Glow generates samples in a
single forward pass — no multi-step trajectory, so animation is omitted.
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common.modules.generators import Glow
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    "distribution": "swiss_roll",
    "num_samples": 10000,
    "batch_size": 256,
    "num_epochs": 300,
    "learning_rate": 1e-3,
    "log_interval": 20,
    # Glow 架构参数
    "hidden_features": 64,
    "num_layers": 6,
    "num_blocks_per_layer": 2,
    "coupling_type": "affine",
    "dropout_probability": 0.0,
    "batch_norm_within_layers": False,
    "output_dir": str(PATH_MNG.cache_root / "generators_output" / "glow_2d"),
}


# =============================================================================
# Data Generation
# =============================================================================


def generate_swiss_roll(num_samples: int) -> np.ndarray:
    """Generate standardized Swiss roll data (first 2 dimensions)."""
    from sklearn.datasets import make_swiss_roll

    data, _ = make_swiss_roll(n_samples=num_samples, noise=0.5, random_state=42)
    data = data[:, [0, 2]].astype(np.float32)
    data = (data - data.mean(axis=0)) / data.std(axis=0)
    return data


def generate_gaussian_mixture(num_samples: int) -> np.ndarray:
    """Generate 2D Gaussian mixture with 4 clusters."""
    rng = np.random.RandomState(42)
    centers = np.array([[-2, -2], [-2, 2], [2, -2], [2, 2]], dtype=np.float32)
    samples_per_center = num_samples // len(centers)
    data = np.concatenate(
        [
            rng.randn(samples_per_center, 2).astype(np.float32) * 0.3 + c
            for c in centers
        ],
        axis=0,
    )
    return data


def generate_circle(num_samples: int) -> np.ndarray:
    """Generate 2D circle (ring) data with noise."""
    rng = np.random.RandomState(42)
    angles = rng.uniform(0, 2 * np.pi, num_samples).astype(np.float32)
    radius = 2.0 + rng.randn(num_samples).astype(np.float32) * 0.2
    data = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    return data


def generate_data(config):
    """Generate 2D distribution data as a PyTorch tensor."""
    generators = {
        "swiss_roll": generate_swiss_roll,
        "gaussian_mixture": generate_gaussian_mixture,
        "circle": generate_circle,
    }
    name = config["distribution"]
    if name not in generators:
        raise ValueError(
            f"Unknown distribution: '{name}'. Choose from {list(generators.keys())}"
        )
    data = generators[name](config["num_samples"])
    return torch.from_numpy(data)


# =============================================================================
# Training
# =============================================================================


def train(config):
    """Train the Glow model. Returns (model, losses, data)."""
    device = torch.device("cuda:1")

    data = generate_data(config)
    dataset = TensorDataset(data)
    dataloader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=True, drop_last=True
    )

    model = Glow(
        features=2,
        hidden_features=config["hidden_features"],
        context_features=None,
        num_layers=config["num_layers"],
        num_blocks_per_layer=config["num_blocks_per_layer"],
        activation=F.leaky_relu,
        dropout_probability=config["dropout_probability"],
        batch_norm_within_layers=config["batch_norm_within_layers"],
        coupling_type=config["coupling_type"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    losses = []

    model.train()
    for epoch in range(config["num_epochs"]):
        epoch_losses = []
        for (batch,) in dataloader:
            batch = batch.to(device)
            loss = -model.log_prob(batch).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        losses.append(avg_loss)

        if (epoch + 1) % config["log_interval"] == 0:
            print(f"Epoch {epoch + 1}/{config['num_epochs']}  loss={avg_loss:.6f}")

    return model, losses, data


# =============================================================================
# Visualization
# =============================================================================


def visualize_static(model, losses, data, config):
    """Generate static PNG: ground truth, loss curve, generated samples."""
    model.eval()

    with torch.no_grad():
        generated = model.sample(num_samples=config["num_samples"])

    data_np = data.cpu().numpy()
    gen_np = generated.cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].scatter(data_np[:, 0], data_np[:, 1], s=1, alpha=0.3, c="steelblue")
    axes[0].set_title("Ground Truth")
    axes[0].set_aspect("equal")

    axes[1].plot(losses, linewidth=0.8)
    axes[1].set_title("Training Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")

    axes[2].scatter(gen_np[:, 0], gen_np[:, 1], s=1, alpha=0.3, c="orangered")
    axes[2].set_title("Generated Samples")
    axes[2].set_aspect("equal")

    plt.tight_layout()
    path = os.path.join(config["output_dir"], f"{config['distribution']}_static.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    print(f"=== Glow 2D: {CONFIG['distribution']} ===")
    model, losses, data = train(CONFIG)
    visualize_static(model, losses, data, CONFIG)
    print("Done.")
