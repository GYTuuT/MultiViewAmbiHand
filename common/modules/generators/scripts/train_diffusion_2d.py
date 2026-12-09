"""Train and visualize Diffusion (DDPM/DDIM) on simple 2D distributions.

Verifies the DiffusionProcess implementation by learning Swiss roll, Gaussian
mixture, or circle distributions and visualizing training convergence,
generated samples (DDPM vs DDIM comparison), and denoising trajectories.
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

from common.modules.generators import MLPNoisePredictorConfig, create_diffusion_model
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
        "hidden_dimension": 384,
        "embedding_dimension": 256,
        "num_layers": 4,
        "num_timesteps": 1000,
        "time_embed_dim": 192,
    },
    "num_timesteps": 1000,
    "beta_schedule": "cosine",
    "clamp_x0_range": 5.0,
    "ddim_step_size": 50,
    "num_trajectory_particles": 500,
    "output_dir": str(PATH_MNG.cache_root / "generators_output" / "diffusion_2d"),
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
    """Train the Diffusion model. Returns (model, losses, data)."""
    device = torch.device("cuda", 1)

    data = generate_data(config)
    dataset = TensorDataset(data)
    dataloader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=True, drop_last=True
    )

    predictor_cfg = MLPNoisePredictorConfig(**config["predictor_config"])
    model = create_diffusion_model(
        data_dimension=2,
        predictor_type=config["predictor_type"],
        predictor_config=predictor_cfg,
        num_timesteps=config["num_timesteps"],
        beta_schedule=config["beta_schedule"],
        clamp_x0_range=config["clamp_x0_range"],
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
    """Generate static PNG: ground truth, loss curve, DDPM/DDIM generated samples."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    num_samples = config["num_samples"]

    # Shared initial noise for fair comparison
    initial_noise = torch.randn(num_samples, 2, device=device, dtype=dtype)

    with torch.no_grad():
        ddpm_samples = model.generate_samples_ddpm(initial_noise.clone())
        ddim_samples = model.generate_samples_ddim(
            initial_noise.clone(), step_size=config["ddim_step_size"]
        )

    data_np = data.cpu().numpy()
    ddpm_np = ddpm_samples.cpu().numpy()
    ddim_np = ddim_samples.cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    axes[0, 0].scatter(data_np[:, 0], data_np[:, 1], s=1, alpha=0.3, c="steelblue")
    axes[0, 0].set_title("Ground Truth")
    axes[0, 0].set_aspect("equal")

    axes[0, 1].plot(losses, linewidth=0.8)
    axes[0, 1].set_title("Training Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")

    axes[1, 0].scatter(ddpm_np[:, 0], ddpm_np[:, 1], s=1, alpha=0.3, c="orangered")
    axes[1, 0].set_title(f"DDPM Samples ({config['num_timesteps']} steps)")
    axes[1, 0].set_aspect("equal")

    step_count = config["num_timesteps"] // config["ddim_step_size"]
    axes[1, 1].scatter(ddim_np[:, 0], ddim_np[:, 1], s=1, alpha=0.3, c="forestgreen")
    axes[1, 1].set_title(f"DDIM Samples ({step_count} steps)")
    axes[1, 1].set_aspect("equal")

    plt.tight_layout()
    path = os.path.join(config["output_dir"], f"{config['distribution']}_static.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def visualize_trajectory(model, data, config):
    """Generate animated GIFs of DDPM and DDIM denoising trajectories."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    num_particles = config["num_trajectory_particles"]

    # Shared initial noise for fair comparison
    initial_noise = torch.randn(num_particles, 2, device=device, dtype=dtype)

    with torch.no_grad():
        ddpm_trajectory = model.generate_samples_ddpm_with_trajectory(
            initial_noise.clone()
        )
        ddim_trajectory = model.generate_samples_ddim_with_trajectory(
            initial_noise.clone(), step_size=config["ddim_step_size"]
        )

    data_np = data.cpu().numpy()

    # --- DDPM trajectory GIF ---
    _save_trajectory_gif(
        ddpm_trajectory,
        data_np,
        title=f"DDPM Trajectory — {config['distribution']}",
        path=os.path.join(
            config["output_dir"], f"{config['distribution']}_ddpm_trajectory.gif"
        ),
    )

    # --- DDIM trajectory GIF ---
    _save_trajectory_gif(
        ddim_trajectory,
        data_np,
        title=f"DDIM Trajectory — {config['distribution']}",
        path=os.path.join(
            config["output_dir"], f"{config['distribution']}_ddim_trajectory.gif"
        ),
    )


def _save_trajectory_gif(trajectory, data_np, title, path):
    """Render a single trajectory animation and save as GIF."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(
        data_np[:, 0], data_np[:, 1], s=1, alpha=0.1, c="lightgray", label="Target"
    )
    particles = ax.scatter([], [], s=8, alpha=0.6, c="orangered", label="Particles")
    time_text = ax.text(
        0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=11
    )
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", markerscale=3)

    all_x = np.concatenate([t.cpu().numpy() for t in trajectory])
    pad = 0.5
    ax.set_xlim(all_x[:, 0].min() - pad, all_x[:, 0].max() + pad)
    ax.set_ylim(all_x[:, 1].min() - pad, all_x[:, 1].max() + pad)

    num_frames = len(trajectory)

    def update(frame):
        particles.set_offsets(trajectory[frame].cpu().numpy())
        t_val = 1.0 - frame / max(num_frames - 1, 1)
        time_text.set_text(f"t = {t_val:.3f}")
        return particles, time_text

    ani = animation.FuncAnimation(
        fig, update, frames=num_frames, interval=50, blit=True
    )
    ani.save(path, writer="pillow", fps=20)
    plt.close()
    print(f"Saved: {path}")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    print(f"=== Diffusion 2D: {CONFIG['distribution']} ===")
    model, losses, data = train(CONFIG)
    visualize_static(model, losses, data, CONFIG)
    visualize_trajectory(model, data, CONFIG)
    print("Done.")
