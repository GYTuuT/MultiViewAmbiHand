"""
Formatting module for hand pose evaluation results.

This module provides functions for:
- Number formatting with significant figures
- Main metrics table printing
- Occlusion metrics table printing
- Sequence-wise occlusion metrics table printing
"""

import math

import numpy as np

from .occlusion import OCCLUSION_RANGES


# =============================================================================
# Helper Functions
# =============================================================================
def format_sig_fig(value: float, decimal: int = 3, width: int = 8) -> str:
    """Format number with specified decimal places, right-aligned."""
    formatted = f"{value:.{decimal}f}"
    return f"{formatted:>{width}}"


def _collect_sequence_occlusion_labels(metrics: dict[str, float]) -> list[str]:
    """Collect sequence-wise occlusion subset labels from metric keys."""
    labels: list[str] = []
    seen = set()

    for key in metrics:
        if key.startswith("RA-MPJPE-Seq-Occlusion-"):
            label = key[len("RA-MPJPE-Seq-Occlusion-") :]
        elif key.startswith("Accel-Seq-Occlusion-"):
            label = key[len("Accel-Seq-Occlusion-") :]
        else:
            continue
        if label not in seen:
            seen.add(label)
            labels.append(label)

    return labels


# =============================================================================
# Table Printing Functions
# =============================================================================
def _print_main_table(metrics: dict[str, float]) -> None:
    """Print main evaluation metrics in a formatted table."""
    # Detect AUC threshold strings separately for joints and vertices
    j_auc_thresh = ""
    v_auc_thresh = ""
    for key in metrics:
        if key.startswith("RA-J-AUC-"):
            rest = key[len("RA-J-AUC-") :]
            j_auc_thresh = rest.split("-")[0]
        elif key.startswith("RA-V-AUC-"):
            rest = key[len("RA-V-AUC-") :]
            v_auc_thresh = rest.split("-")[0]

    j_auc_key = f"J-AUC-{j_auc_thresh}" if j_auc_thresh else "J-AUC"
    v_auc_key = f"V-AUC-{v_auc_thresh}" if v_auc_thresh else "V-AUC"

    # Define metric rows for the main summary table
    metric_rows: list[tuple[str, str]] = [
        ("MPJPE", "MPJPE"),
        ("MPVPE", "MPVPE"),
        (j_auc_key, j_auc_key),
        (v_auc_key, v_auc_key),
        ("Accel", "Accel"),
    ]

    # Define alignment types and their display names
    align_types = ["RA", "PA"]
    sub_columns = ["all", "left", "right"]

    # Build table data structure
    table_data: dict[str, dict[str, dict[str, float | None]]] = {}
    for metric_name, metric_display in metric_rows:
        display_key = metric_display
        table_data[display_key] = {}
        for align_type in align_types:
            table_data[display_key][align_type] = {}
            for sub_col in sub_columns:
                value: float | None
                if metric_name == "Accel":
                    # Accel only has RA alignment
                    if align_type == "RA":
                        if sub_col == "all":
                            key = "Accel"
                        else:
                            key = f"Accel-{sub_col.capitalize()}"
                    else:
                        key = None
                    value = metrics.get(key) if key else None
                else:
                    if sub_col == "all":
                        key = f"{align_type}-{metric_name}"
                    else:
                        key = f"{align_type}-{metric_name}-{sub_col.capitalize()}"
                    value = metrics.get(key)

                table_data[display_key][align_type][sub_col] = value

    # Column widths
    metric_col_width = 10
    data_col_width = 12

    # Build column headers
    column_headers = []
    for align_type in align_types:
        for sub_col in sub_columns:
            column_headers.append(f"{align_type}-{sub_col.capitalize()}")

    # Calculate total table width
    total_width = metric_col_width + 1 + len(column_headers) * (data_col_width + 1)

    # Print header
    print("\n" + "=" * total_width)
    title = "Evaluation Metrics"
    print(" " * ((total_width - len(title)) // 2) + title)
    print("=" * total_width)

    # Print header row
    header_line = f"| {'Metric':<{metric_col_width - 1}}"
    for header in column_headers:
        header_line += f"| {header:>{data_col_width - 1}}"
    header_line += "|"
    print(header_line)

    # Print separator line
    separator = "|" + "-" * metric_col_width
    for _ in column_headers:
        separator += "+" + "-" * data_col_width
    separator += "|"
    print(separator)

    # Print data rows
    for metric_name, metric_display in metric_rows:
        row_line = f"| {metric_display:<{metric_col_width - 1}}"
        for col_header in column_headers:
            parts = col_header.split("-")
            align_type = parts[0]
            sub_col = parts[1].lower()

            if metric_name == "Accel" and align_type == "PA":
                row_line += f"| {'--':>{data_col_width - 1}}"
                continue

            value = table_data[metric_display][align_type][sub_col]
            if value is not None and not math.isnan(value):
                row_line += f"| {format_sig_fig(value, width=data_col_width - 1)}"
            else:
                row_line += f"| {'--':>{data_col_width - 1}}"
        row_line += "|"
        print(row_line)

    # Print footer
    footer = "|" + "-" * metric_col_width
    for _ in column_headers:
        footer += "+" + "-" * data_col_width
    footer += "|"
    print(footer + "\n")


def _print_occlusion_table(metrics: dict[str, float]) -> None:
    """Print sample-wise occlusion metrics in a formatted table."""
    # Extract occlusion metrics
    occlusion_data: dict[str, dict[str, float | None]] = {}
    has_values = False

    for _, _, label in OCCLUSION_RANGES:
        occlusion_data[label] = {}
        for key in ["RA-MPJPE", "PA-MPJPE", "RA-MPVPE", "PA-MPVPE"]:
            metric_key = f"{key}-Occ-{label}"
            value = metrics.get(metric_key)
            occlusion_data[label][key] = value
            if value is not None and not math.isnan(value):
                has_values = True

    if not has_values:
        return

    columns = [
        ("RA-MPJPE", "RA-MPJPE"),
        ("PA-MPJPE", "PA-MPJPE"),
        ("RA-MPVPE", "RA-MPVPE"),
        ("PA-MPVPE", "PA-MPVPE"),
    ]
    range_col_width = 12
    data_col_width = 14

    total_width = range_col_width + 1 + len(columns) * (data_col_width + 1)
    print("=" * total_width)
    subtitle = "Occlusion Metrics (by joint invisibility ratio)"
    print(" " * ((total_width - len(subtitle)) // 2) + subtitle)
    print("=" * total_width)

    header_line = f"| {'Occ. Range':<{range_col_width - 1}}"
    for _, display in columns:
        header_line += f"| {display:>{data_col_width - 1}}"
    header_line += "|"
    print(header_line)

    separator = "|" + "-" * range_col_width
    for _ in columns:
        separator += "+" + "-" * data_col_width
    separator += "|"
    print(separator)

    for _, _, label in OCCLUSION_RANGES:
        row_line = f"| {label:<{range_col_width - 1}}"
        for key, _ in columns:
            value = occlusion_data.get(label, {}).get(key)
            if value is not None and not math.isnan(value):
                row_line += f"| {format_sig_fig(value, width=data_col_width - 1)}"
            else:
                row_line += f"| {'--':>{data_col_width - 1}}"
        row_line += "|"
        print(row_line)

    footer = "|" + "-" * range_col_width
    for _ in columns:
        footer += "+" + "-" * data_col_width
    footer += "|"
    print(footer + "\n")


def _print_sequence_occlusion_table(metrics: dict[str, float]) -> None:
    """Print sequence-wise occlusion metrics in a formatted table."""
    labels = _collect_sequence_occlusion_labels(metrics)
    if len(labels) == 0:
        return

    # Check if there are valid sequence-wise occlusion values
    has_values = False
    for label in labels:
        for key in ["RA-MPJPE", "PA-MPJPE", "RA-MPVPE", "PA-MPVPE", "Accel"]:
            metric_key = f"{key}-Seq-Occlusion-{label}"
            value = metrics.get(metric_key)
            if value is not None and not math.isnan(value):
                has_values = True
                break
        if has_values:
            break

    if not has_values:
        return

    columns = [
        ("RA-MPJPE", "RA-MPJPE-Seq"),
        ("PA-MPJPE", "PA-MPJPE-Seq"),
        ("RA-MPVPE", "RA-MPVPE-Seq"),
        ("PA-MPVPE", "PA-MPVPE-Seq"),
        ("Accel", "Accel-Seq"),
    ]
    subset_header = "Occ. Subset"
    range_col_width = max(
        len(subset_header) + 2, max(len(label) for label in labels) + 2
    )
    data_col_width = 14

    total_width = range_col_width + 1 + len(columns) * (data_col_width + 1)
    print("=" * total_width)
    subtitle = "Sequence-wise Occlusion Metrics (by sequence average occlusion)"
    print(" " * ((total_width - len(subtitle)) // 2) + subtitle)
    print("=" * total_width)

    header_line = f"| {subset_header:<{range_col_width - 1}}"
    for _, display in columns:
        header_line += f"| {display:>{data_col_width - 1}}"
    header_line += "|"
    print(header_line)

    separator = "|" + "-" * range_col_width
    for _ in columns:
        separator += "+" + "-" * data_col_width
    separator += "|"
    print(separator)

    for label in labels:
        row_line = f"| {label:<{range_col_width - 1}}"
        for metric_key, _ in columns:
            key = f"{metric_key}-Seq-Occlusion-{label}"
            value = metrics.get(key)
            if value is None or np.isnan(value):
                row_line += f"| {'N/A':>{data_col_width - 1}}"
            else:
                row_line += f"| {format_sig_fig(value, decimal=2, width=data_col_width - 2):>{data_col_width - 1}}"
        row_line += "|"
        print(row_line)

    footer = "|" + "-" * range_col_width
    for _ in columns:
        footer += "+" + "-" * data_col_width
    footer += "|"
    print(footer + "\n")


# =============================================================================
# Main Entry Point
# =============================================================================
def print_metrics(metrics: dict[str, float]) -> None:
    """
    Print all metrics in formatted tables with clear visual hierarchy.

    This function will print:
    1. Main metrics table (MPJPE, MPVPE, AUC, Accel)
    2. Sample-wise occlusion metrics table (if available)
    3. Sequence-wise occlusion metrics table (if available)

    Args:
        metrics: Dictionary of metric names to float values
    """
    _print_main_table(metrics)
    _print_occlusion_table(metrics)
    _print_sequence_occlusion_table(metrics)
