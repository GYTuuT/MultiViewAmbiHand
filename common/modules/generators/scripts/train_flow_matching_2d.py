"""Train and visualize Flow Matching on simple 2D distributions.

Verifies the FlowMatching implementation by learning Swiss roll, Gaussian
mixture, or circle distributions and visualizing training convergence,
generated samples, and ODE trajectories.
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common.modules.generators import (
    MLPVelocityPredictorConfig,
    create_flow_matching_model,
)
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    "distribution": "swiss_roll",
    "num_samples": 10000,
    "batch_size": 256,
    "num_epochs": 300,
    "learning_rate": 3e-4,
    "log_interval": 20,
    "predictor_type": "mlp",
    "predictor_config": {
        "hidden_dimension": 128,
        "embedding_dimension": 128,
        "num_layers": 4,
        "time_embed_dim": 64,
    },
    "path_type": "ot",
    "num_steps_sample": 3,  # NOTE
    "sample_method": "rk4",  # NOTE
    "num_trajectory_particles": 500,
    "num_trajectory_steps": 100,
    "output_dir": str(
        PATH_MNG.cache_root / "generators_output" / "flow_matching_2d"
    ),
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
    """Train the Flow Matching model. Returns (model, losses, data)."""
    device = torch.device("cuda:1")

    data = generate_data(config)
    dataset = TensorDataset(data)
    dataloader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=True, drop_last=True
    )

    predictor_cfg = MLPVelocityPredictorConfig(**config["predictor_config"])
    model = create_flow_matching_model(
        data_dimension=2,
        predictor_type=config["predictor_type"],
        predictor_config=predictor_cfg,
        path_type=config["path_type"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    losses = []

    model.train()
    for epoch in range(config["num_epochs"]):
        epoch_losses = []
        for (batch,) in dataloader:
            batch = batch.to(device)
            loss = model.compute_training_loss(batch).mean()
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
        generated = model.generate_samples(
            num_samples=config["num_samples"],
            num_steps=config["num_steps_sample"],
            method=config["sample_method"],
        )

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


def visualize_trajectory(model, data, config):
    """Generate animated GIF of ODE trajectory from prior to target."""
    model.eval()

    with torch.no_grad():
        trajectory = model.generate_samples_with_trajectory(
            num_samples=config["num_trajectory_particles"],
            num_steps=config["num_trajectory_steps"],
            method=config["sample_method"],
        )

    data_np = data.cpu().numpy()

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(
        data_np[:, 0], data_np[:, 1], s=1, alpha=0.1, c="lightgray", label="Target"
    )
    particles = ax.scatter([], [], s=8, alpha=0.6, c="orangered", label="Particles")
    time_text = ax.text(
        0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=11
    )
    ax.set_title(f"ODE Trajectory — {config['distribution']}")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", markerscale=3)

    all_x = np.concatenate([t.cpu().numpy() for t in trajectory])
    pad = 0.5
    ax.set_xlim(all_x[:, 0].min() - pad, all_x[:, 0].max() + pad)
    ax.set_ylim(all_x[:, 1].min() - pad, all_x[:, 1].max() + pad)

    def update(frame):
        particles.set_offsets(trajectory[frame].cpu().numpy())
        time_text.set_text(f"t = {frame / max(len(trajectory) - 1, 1):.2f}")
        return particles, time_text

    ani = animation.FuncAnimation(
        fig, update, frames=len(trajectory), interval=50, blit=True
    )
    path = os.path.join(
        config["output_dir"], f"{config['distribution']}_trajectory.gif"
    )
    ani.save(path, writer="pillow", fps=20)
    plt.close()
    print(f"Saved: {path}")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    print(f"=== Flow Matching 2D: {CONFIG['distribution']} ===")
    model, losses, data = train(CONFIG)
    visualize_static(model, losses, data, CONFIG)
    visualize_trajectory(model, data, CONFIG)
    print("Done.")
