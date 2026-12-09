"""Train and visualize conditional Diffusion (DDIM) with CFG on 2D distributions.

Verifies the conditional generation and classifier-free guidance (CFG)
implementation in DiffusionProcess by training on a 4-class Gaussian mixture,
then generating samples at multiple guidance scales to confirm:
  - Per-class conditional generation produces samples near the target cluster.
  - CFG with w > 1 sharpens class-conditional distributions.
  - CFG with w = 0 degrades to unconditional (all clusters mixed).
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common.modules.generators import MLPNoisePredictorConfig, create_diffusion_model
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    "distribution": "gaussian_mixture",
    "num_samples": 10000,
    "num_classes": 4,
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
    # Diffusion-specific
    "num_timesteps": 1000,
    "beta_schedule": "cosine",
    "clamp_x0_range": 5.0,
    "ddim_step_size": 50,
    "ddim_eta": 0.0,
    # CFG
    "cond_dropout_prob": 0.1,
    "guidance_scale": 1.0,
    # Visualization
    "guidance_scales_viz": [0.5, 1.0, 2.0, 3.0, 5.0],
    "num_samples_per_class_viz": 2000,
    "num_trajectory_particles": 500,
    "trajectory_class": 0,
    "trajectory_guidance_scales": [1.0, 3.0],
    "output_dir": str(
        PATH_MNG.cache_root / "generators_output" / "diffusion_2d_conditional"
    ),
}


# =============================================================================
# Data Generation
# =============================================================================


def generate_gaussian_mixture_labeled(
    num_samples: int, num_classes: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Generate labeled 2D Gaussian mixture for conditional generation."""
    rng = np.random.RandomState(42)
    centers = np.array([[-2, -2], [-2, 2], [2, -2], [2, 2]], dtype=np.float32)
    assert num_classes <= len(centers), f"max {len(centers)} classes supported"
    centers = centers[:num_classes]

    samples_per_class = num_samples // num_classes
    data_parts, label_parts = [], []
    for i, c in enumerate(centers):
        samples = rng.randn(samples_per_class, 2).astype(np.float32) * 0.3 + c
        data_parts.append(samples)
        label_parts.append(np.full(samples_per_class, i, dtype=np.int64))

    data = np.concatenate(data_parts, axis=0)
    labels = np.concatenate(label_parts, axis=0)
    return data, labels


def prepare_dataloaders(config: dict):
    """Generate labeled data and return (data, labels, context, dataloader)."""
    data_np, labels_np = generate_gaussian_mixture_labeled(
        config["num_samples"], config["num_classes"]
    )
    data = torch.from_numpy(data_np)
    labels = torch.from_numpy(labels_np)
    context = F.one_hot(labels, config["num_classes"]).float()

    dataset = TensorDataset(data, context)
    dataloader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=True, drop_last=True
    )
    return data, labels, context, dataloader


# =============================================================================
# Sampling Helpers
# =============================================================================


def _sample(
    model,
    num_samples,
    context,
    guidance_scale,
    config,
    device,
    dtype,
    initial_noise=None,
):
    """Generate DDIM samples. Creates initial_noise internally if not provided."""
    if initial_noise is None:
        initial_noise = torch.randn(num_samples, 2, device=device, dtype=dtype)
    return model.generate_samples_ddim(
        initial_noise,
        context,
        step_size=config["ddim_step_size"],
        eta=config["ddim_eta"],
        guidance_scale=guidance_scale,
    )


def _sample_trajectory(
    model,
    num_samples,
    context,
    guidance_scale,
    config,
    device,
    dtype,
    initial_noise=None,
):
    """Generate DDIM trajectory. Creates initial_noise internally if not provided."""
    if initial_noise is None:
        initial_noise = torch.randn(num_samples, 2, device=device, dtype=dtype)
    return model.generate_samples_ddim_with_trajectory(
        initial_noise,
        context,
        step_size=config["ddim_step_size"],
        eta=config["ddim_eta"],
        guidance_scale=guidance_scale,
    )


# =============================================================================
# Training
# =============================================================================


def train(config: dict):
    """Train conditional DiffusionProcess model with CFG context dropout."""
    device = torch.device("cuda:1")

    data, labels, context, dataloader = prepare_dataloaders(config)

    predictor_cfg = MLPNoisePredictorConfig(**config["predictor_config"])
    model = create_diffusion_model(
        data_dimension=2,
        predictor_type=config["predictor_type"],
        predictor_config=predictor_cfg,
        context_dimension=config["num_classes"],
        num_timesteps=config["num_timesteps"],
        beta_schedule=config["beta_schedule"],
        clamp_x0_range=config["clamp_x0_range"],
        cond_dropout_prob=config["cond_dropout_prob"],
        guidance_scale=config["guidance_scale"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    losses: list[float] = []

    model.train()
    for epoch in range(config["num_epochs"]):
        epoch_losses: list[float] = []
        for batch_data, batch_context in dataloader:
            batch_data = batch_data.to(device)
            batch_context = batch_context.to(device)
            loss = model.compute_training_loss(
                batch_data, context=batch_context
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        losses.append(avg_loss)

        if (epoch + 1) % config["log_interval"] == 0:
            print(f"Epoch {epoch + 1}/{config['num_epochs']}  loss={avg_loss:.6f}")

    return model, losses, data, labels, context


# =============================================================================
# Visualization 1: Conditional Generation
# =============================================================================

CLASS_COLORS = ["steelblue", "orangered", "forestgreen", "darkviolet"]


def visualize_conditional(model, losses, data, labels, config):
    """Generate static PNG: ground truth, loss curve, per-class conditional samples."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    num_classes = config["num_classes"]
    num_per_class = config["num_samples_per_class_viz"]

    class_samples = {}
    with torch.no_grad():
        for c in range(num_classes):
            ctx = F.one_hot(
                torch.full((num_per_class,), c, dtype=torch.long, device=device),
                num_classes,
            ).to(dtype=dtype)
            samples = _sample(model, num_per_class, ctx, 1.0, config, device, dtype)
            class_samples[c] = samples.cpu().numpy()

    data_np = data.cpu().numpy()
    labels_np = labels.cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # (0) Ground truth colored by class
    for c in range(num_classes):
        mask = labels_np == c
        axes[0].scatter(
            data_np[mask, 0],
            data_np[mask, 1],
            s=1,
            alpha=0.3,
            c=CLASS_COLORS[c],
            label=f"Class {c}",
        )
    axes[0].set_title("Ground Truth (colored by class)")
    axes[0].set_aspect("equal")
    axes[0].legend(loc="upper right", markerscale=5)

    # (1) Loss curve
    axes[1].plot(losses, linewidth=0.8)
    axes[1].set_title("Training Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")

    # (2) Conditional generation per class (no CFG)
    for c in range(num_classes):
        s = class_samples[c]
        axes[2].scatter(
            s[:, 0], s[:, 1], s=1, alpha=0.3, c=CLASS_COLORS[c], label=f"Class {c}"
        )
    axes[2].set_title("Conditional Generation DDIM (w=1.0)")
    axes[2].set_aspect("equal")
    axes[2].legend(loc="upper right", markerscale=5)

    plt.tight_layout()
    path = os.path.join(config["output_dir"], "conditional_static.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# =============================================================================
# Visualization 2: CFG Guidance Scale Grid
# =============================================================================


def visualize_cfg_grid(model, data, labels, config):
    """Generate grid PNG: rows = guidance scales, columns = classes + unconditional."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    num_classes = config["num_classes"]
    num_per_class = config["num_samples_per_class_viz"]
    scales = config["guidance_scales_viz"]

    data_np = data.cpu().numpy()
    labels_np = labels.cpu().numpy()

    num_cols = num_classes + 1  # classes + unconditional
    num_rows = len(scales)
    fig, axes = plt.subplots(
        num_rows, num_cols, figsize=(3.5 * num_cols, 3.5 * num_rows)
    )
    if num_rows == 1:
        axes = axes[np.newaxis, :]
    if num_cols == 1:
        axes = axes[:, np.newaxis]

    for row_idx, w in enumerate(scales):
        # Unconditional column (last column)
        with torch.no_grad():
            uncond_samples = _sample(
                model, num_per_class, None, None, config, device, dtype
            )
        uncond_np = uncond_samples.cpu().numpy()
        ax = axes[row_idx, -1]
        ax.scatter(uncond_np[:, 0], uncond_np[:, 1], s=1, alpha=0.3, c="gray")
        ax.set_title("Uncond")
        ax.set_aspect("equal")
        ax.set_xlim(-4.5, 4.5)
        ax.set_ylim(-4.5, 4.5)

        # Per-class columns
        for c in range(num_classes):
            ctx = F.one_hot(
                torch.full((num_per_class,), c, dtype=torch.long, device=device),
                num_classes,
            ).to(dtype=dtype)

            with torch.no_grad():
                samples = _sample(
                    model, num_per_class, ctx, w, config, device, dtype
                )
            samples_np = samples.cpu().numpy()

            ax = axes[row_idx, c]
            mask = labels_np == c
            ax.scatter(
                data_np[mask, 0], data_np[mask, 1], s=0.5, alpha=0.08, c="lightgray"
            )
            ax.scatter(
                samples_np[:, 0], samples_np[:, 1], s=1, alpha=0.3, c=CLASS_COLORS[c]
            )
            title = (
                f"Class {c}\nw={w}"
                if row_idx == 0 and c == 0
                else f"Class {c}, w={w}"
            )
            ax.set_title(title, fontsize=9)
            ax.set_aspect("equal")
            ax.set_xlim(-4.5, 4.5)
            ax.set_ylim(-4.5, 4.5)

    for c in range(num_classes):
        axes[0, c].set_xlabel(f"Class {c}", fontsize=10, fontweight="bold")
    axes[0, -1].set_xlabel("Uncond", fontsize=10, fontweight="bold")

    fig.suptitle(
        "CFG Guidance Scale Comparison (DDIM)", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    path = os.path.join(config["output_dir"], "cfg_grid.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# =============================================================================
# Visualization 3: CFG Trajectory Comparison
# =============================================================================


def visualize_cfg_trajectory(model, data, labels, config):
    """Generate animated GIF comparing DDIM trajectories with and without CFG."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    num_classes = config["num_classes"]
    target_class = config["trajectory_class"]
    viz_scales = config["trajectory_guidance_scales"]
    num_particles = config["num_trajectory_particles"]

    data_np = data.cpu().numpy()
    labels_np = labels.cpu().numpy()

    # Shared initial noise for fair comparison
    initial_noise = torch.randn(num_particles, 2, device=device, dtype=dtype)

    ctx = F.one_hot(
        torch.full((num_particles,), target_class, dtype=torch.long, device=device),
        num_classes,
    ).to(dtype=dtype)

    trajectories = {}
    with torch.no_grad():
        for w in viz_scales:
            trajectories[w] = _sample_trajectory(
                model,
                num_particles,
                ctx,
                w,
                config,
                device,
                dtype,
                initial_noise=initial_noise.clone(),
            )

    target_mask = labels_np == target_class

    fig, axes_row = plt.subplots(
        1, len(viz_scales), figsize=(7 * len(viz_scales), 7)
    )
    if len(viz_scales) == 1:
        axes_row = [axes_row]

    scatter_plots = []
    time_texts = []

    all_x = np.concatenate(
        [t.cpu().numpy() for w in viz_scales for t in trajectories[w]]
    )
    pad = 0.5
    x_lo, x_hi = all_x[:, 0].min() - pad, all_x[:, 0].max() + pad
    y_lo, y_hi = all_x[:, 1].min() - pad, all_x[:, 1].max() + pad

    num_frames = len(trajectories[viz_scales[0]])

    for i, w in enumerate(viz_scales):
        ax = axes_row[i]
        ax.scatter(
            data_np[target_mask, 0],
            data_np[target_mask, 1],
            s=1,
            alpha=0.1,
            c="lightgray",
            label="Target",
        )
        other_mask = ~target_mask
        ax.scatter(
            data_np[other_mask, 0],
            data_np[other_mask, 1],
            s=0.5,
            alpha=0.03,
            c="whitesmoke",
        )
        particles = ax.scatter([], [], s=8, alpha=0.6, c=CLASS_COLORS[target_class])
        time_text = ax.text(
            0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=11
        )
        ax.set_title(f"w = {w}")
        ax.set_aspect("equal")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.legend(loc="upper right", markerscale=3)

        scatter_plots.append(particles)
        time_texts.append(time_text)

    fig.suptitle(
        f"DDIM Trajectory — Class {target_class} — CFG Comparison",
        fontsize=13,
        fontweight="bold",
    )

    def update(frame):
        for i, w in enumerate(viz_scales):
            scatter_plots[i].set_offsets(trajectories[w][frame].cpu().numpy())
            t_val = 1.0 - frame / max(num_frames - 1, 1)
            time_texts[i].set_text(f"t = {t_val:.3f}")
        return scatter_plots + time_texts

    ani = animation.FuncAnimation(
        fig, update, frames=num_frames, interval=50, blit=True
    )
    path = os.path.join(config["output_dir"], "cfg_trajectory_comparison.gif")
    ani.save(path, writer="pillow", fps=20)
    plt.close()
    print(f"Saved: {path}")


if __name__ == "__main__":
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    print(f"=== Diffusion 2D Conditional: {CONFIG['distribution']} ===")
    model, losses, data, labels, context = train(CONFIG)
    print(f"Training complete. Final loss: {losses[-1]:.6f}")

    visualize_conditional(model, losses, data, labels, CONFIG)
    visualize_cfg_grid(model, data, labels, CONFIG)
    visualize_cfg_trajectory(model, data, labels, CONFIG)
    print("Done.")
