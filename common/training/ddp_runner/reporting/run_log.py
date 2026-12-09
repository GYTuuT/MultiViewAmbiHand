"""Rank-zero console output, metric history, and run snapshots."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

from ..run_facts import EffectiveConfiguration, RunSettings
from .formatting import MetricFormatter, format_duration, format_numeric_range

__all__ = ["RunLog"]

_DIVIDER_LENGTH = 70


class _ConsoleHandler(logging.StreamHandler):
    """Replace evaluation progress on a TTY; terminate it before ordinary logs."""

    def __init__(self) -> None:
        super().__init__()
        self.interactive = self.stream.isatty()
        self.columns = (
            os.get_terminal_size(self.stream.fileno()).columns or 120
            if self.interactive
            else 120
        )
        self._live_width = 0

    def finish(self) -> None:
        if self._live_width:
            self.stream.write("\n")
            self.flush()
            self._live_width = 0

    def emit(self, record: logging.LogRecord) -> None:
        if self.interactive and getattr(record, "console_live", False):
            columns = (
                os.get_terminal_size(self.stream.fileno()).columns or self.columns
            )
            message = self.format(record)[: columns - 1]
            self.stream.write(
                "\r" + message.ljust(min(self._live_width, columns - 1))
            )
            self.flush()
            self._live_width = len(message)
        else:
            self.finish()
            super().emit(record)

    def close(self) -> None:
        self.finish()
        super().close()


class RunLog:
    """Own the run's log resources with rank-zero exclusive writes.

    Centralizing output here lets every call site report without rank
    branching: the main process owns the console stream,
    ``training.log``, the appended ``metrics.jsonl`` history, and the
    configuration snapshot, while other ranks hold a null logger and
    write nothing. Metric values that became non-finite reach the JSON
    history as the strings ``"nan"``, ``"inf"``, and ``"-inf"`` so every
    line stays standard JSON.

    Parameters
    ----------
    output_directory : Path
        Directory receiving rank-zero artifacts; created when missing.
    is_main_process : bool
        Whether this process owns user-facing logs and artifact writes.
    metric_significant_figures : int | None
        Display digits for fixed-point metrics, counting the leading zero
        below one. Magnitudes in ``[10**(1-n), 10**n)`` render fixed-point;
        other nonzero values use n significant digits in scientific
        notation. None uses three decimals in ``[0.001, 1000)`` and four
        significant digits outside it. Values above 1000 display as ``>1000``
        so one bounded width holds every large magnitude. Never affects
        stored values.
    """

    def __init__(
        self,
        output_directory: Path,
        is_main_process: bool,
        metric_significant_figures: int | None,
    ) -> None:
        self.is_main_process = is_main_process
        self.output_directory = output_directory
        self.metric_formatter = MetricFormatter(metric_significant_figures)
        self._column_widths: list[int] = []
        self._metric_names = ["training_loss"]
        self._legend_shown = False
        self._pending_epoch_header: str | None = None
        self._progress_rows = 0
        self._last_progress_time = time.perf_counter()
        self._last_progress_update_count = 0
        self._progress_intervals: deque[tuple[int, float]] = deque(maxlen=3)
        self._evaluation_started = 0.0
        self.logger = logging.Logger(__name__, level=logging.INFO)
        self.logger.propagate = False
        self.history: TextIO | None = None
        try:
            if is_main_process:
                output_directory.mkdir(parents=True, exist_ok=True)
                formatter = logging.Formatter("%(message)s")
                stream = _ConsoleHandler()
                stream.setFormatter(formatter)
                self.logger.addHandler(stream)
                file = logging.FileHandler(
                    output_directory / "training.log", mode="a", encoding="utf-8"
                )
                file.setFormatter(formatter)
                self.logger.addHandler(file)
                self.history = (output_directory / "metrics.jsonl").open(
                    "a", encoding="utf-8"
                )
            else:
                self.logger.addHandler(logging.NullHandler())
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            self.flush_epoch_header()
            if self.history is not None:
                self.history.close()
        finally:
            for handler in list(self.logger.handlers):
                try:
                    handler.close()
                finally:
                    self.logger.removeHandler(handler)

    def record_run_start(
        self,
        settings: RunSettings,
        experiment_metadata: Mapping[str, Any],
        effective: EffectiveConfiguration,
        next_epoch_index: int,
        update_count: int,
    ) -> None:
        """Write the configuration snapshot and the run_start record."""
        if not self.is_main_process:
            return
        payload = {
            "run_settings": settings.to_json(),
            "experiment_metadata": dict(experiment_metadata),
            "effective_configuration": effective.to_json(),
        }
        serialized = json.dumps(
            payload, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True
        )
        _atomic_write_text(
            self.output_directory / "training_run_config.json", serialized + "\n"
        )
        for line in self._banner_lines(settings, effective):
            self.logger.info(line)
        if settings.resume_from_checkpoint is not None:
            self.logger.info(
                "Training resumed: checkpoint=%s | next_epoch_index: %d | "
                "update_count: %d",
                settings.resume_from_checkpoint.name,
                next_epoch_index,
                update_count,
            )
        self.logger.info("Starting training loop")
        self._write_record(
            {
                "event": "run_start",
                "resume_from_checkpoint": (
                    str(settings.resume_from_checkpoint)
                    if settings.resume_from_checkpoint is not None
                    else None
                ),
                "next_epoch_index": next_epoch_index,
                "update_count": update_count,
            }
        )

    def _banner_lines(
        self, settings: RunSettings, effective: EffectiveConfiguration
    ) -> list[str]:
        training_loader = effective.training_loader
        evaluation_loader = effective.evaluation_loader
        parameter_groups = effective.optimizer_parameter_groups
        current_rates = [float(group["lr"]) for group in parameter_groups]
        rows: list[tuple[str, str] | str] = [
            "=" * _DIVIDER_LENGTH,
            "Run",
            ("Run directory", str(settings.output_directory)),
            ("Rank/World size", f"{effective.rank}/{effective.world_size}"),
            ("Device", effective.device),
            *(
                (
                    f"Training process rank {process['rank']}",
                    f"host={process['host']} device={process['device']} "
                    f"PID={process['pid']} PPID={process['ppid']} "
                    f"PGID={process['pgid']}",
                )
                for process in effective.training_processes
            ),
            ("Epochs", str(settings.num_epochs)),
            "Data",
            (
                "Batch size (per process)",
                str(training_loader.batch_size_per_process),
            ),
            (
                "Global batch size per update (full batches)",
                str(effective.global_batch_size_per_update),
            ),
            (
                "Evaluation samples",
                f"{evaluation_loader.samples:,}"
                if evaluation_loader is not None
                and evaluation_loader.samples is not None
                else "disabled",
            ),
            (
                "Minimum training batches per rank",
                f"{effective.minimum_training_batches_per_rank:,}",
            ),
            (
                "Required training batches per rank",
                f"{effective.required_training_batches_per_rank:,}",
            ),
            (
                "Evaluation batches per epoch",
                f"{evaluation_loader.batches_per_rank:,}"
                if evaluation_loader is not None
                else "disabled",
            ),
            ("Updates per epoch", f"{effective.updates_per_epoch:,}"),
            "Optimization",
            ("Optimizer", f"{effective.optimizer} ({effective.optimizer_source})"),
            ("Scheduler", f"{effective.scheduler} ({effective.scheduler_source})"),
            ("Learning rate (current)", format_numeric_range(current_rates)),
        ]
        if effective.warmup_epochs is not None:
            initial_rates = [
                float(group.get("initial_lr", group["lr"]))
                for group in parameter_groups
            ]
            minimum_rates = [
                rate * (effective.minimum_learning_rate_factor or 0.0)
                for rate in initial_rates
            ]
            rows.append(
                (
                    "Learning rate (peak -> minimum)",
                    f"{format_numeric_range(initial_rates)} -> "
                    f"{format_numeric_range(minimum_rates)}",
                )
            )
            rows.append(("Warmup epochs", str(effective.warmup_epochs)))
        rows.extend(
            [
                ("Gradient accumulation", str(settings.gradient_accumulation_steps)),
                (
                    "Precision",
                    f"{settings.precision} "
                    f"(AMP: {'enabled' if settings.precision != 'float32' else 'disabled'}, "
                    f"scaler: "
                    f"{'enabled' if effective.gradient_scaler_enabled else 'disabled'})",
                ),
                (
                    "EMA decay",
                    str(settings.exponential_moving_average_decay)
                    if settings.exponential_moving_average_decay is not None
                    else "disabled",
                ),
                ("Seed", str(settings.random_seed)),
                (
                    "Resume path",
                    str(settings.resume_from_checkpoint)
                    if settings.resume_from_checkpoint is not None
                    else "none",
                ),
                ("Trainable parameters", f"{effective.trainable_parameters:,}"),
                "=" * _DIVIDER_LENGTH,
            ]
        )
        label_width = max(
            (len(row[0]) for row in rows if isinstance(row, tuple)), default=0
        )
        lines: list[str] = []
        for row in rows:
            if isinstance(row, tuple):
                label, value = row
                lines.append(f"  {label:<{label_width}} : {value}")
            else:
                lines.append(row)
        return lines

    def begin_epoch(
        self, epoch_number: int, num_epochs: int, learning_rates: list[float]
    ) -> None:
        """Start one training epoch and defer its header until progress."""
        self._progress_rows = 0
        self._last_progress_time = time.perf_counter()
        self._last_progress_update_count = 0
        self._progress_intervals.clear()
        self._pending_epoch_header = (
            f"[Epoch {epoch_number}/{num_epochs}] Training started - LR: "
            f"{format_numeric_range(learning_rates)}"
        )
        if self._legend_shown:
            self.flush_epoch_header()

    def flush_epoch_header(self) -> None:
        """Emit a deferred epoch opening, including before early failures."""
        if self._pending_epoch_header is not None:
            self.logger.info("")
            self.logger.info("-" * _DIVIDER_LENGTH)
            self.logger.info(self._pending_epoch_header)
            self._pending_epoch_header = None

    def record_phase_end(
        self,
        phase: str,
        epoch_number: int,
        num_epochs: int,
        update_count: int,
        weight_source: str,
        metrics: Mapping[str, float],
    ) -> None:
        """Log a completed phase and append its global phase_end record."""
        self.flush_epoch_header()
        self.logger.info(
            "[Epoch %d/%d] %s completed | global metrics ready",
            epoch_number,
            num_epochs,
            "TRAIN" if phase == "train" else "EVAL",
        )
        self._write_record(
            {
                "event": "phase_end",
                "phase": phase,
                "epoch_number": epoch_number,
                "update_count": update_count,
                "weight_source": weight_source,
                "metrics": {
                    name: value if math.isfinite(value) else str(value)
                    for name, value in metrics.items()
                },
            }
        )

    def log_update_progress(
        self,
        updates_this_epoch: int,
        updates_per_epoch: int,
        metrics: Mapping[str, float],
    ) -> None:
        """Log rank-zero local progress over recently committed windows."""
        if not self.is_main_process:
            return
        if not self._legend_shown:
            self._metric_names.extend(sorted(set(metrics) - {"training_loss"}))
            self.logger.info("")
            self.logger.info("TRAIN metrics | rank 0 interval")
            for index, name in enumerate(self._metric_names):
                self.logger.info(
                    "  %-4s : %s", "Loss" if index == 0 else f"M{index:02d}", name
                )
            self._legend_shown = True
        self.flush_epoch_header()
        now = time.perf_counter()
        self._progress_intervals.append(
            (
                updates_this_epoch - self._last_progress_update_count,
                now - self._last_progress_time,
            )
        )
        rate = sum(count for count, _ in self._progress_intervals) / sum(
            seconds for _, seconds in self._progress_intervals
        )
        headings = [
            "Time",
            "Updates",
            "Updates/s",
            "ETA",
            *(
                "Loss" if index == 0 else f"M{index:02d}"
                for index in range(len(self._metric_names))
            ),
        ]
        values = [
            time.strftime("%H:%M:%S", time.localtime()),
            f"{updates_this_epoch}/{updates_per_epoch} "
            f"({100.0 * updates_this_epoch / updates_per_epoch:.1f}%)",
            self.metric_formatter.format_value(rate),
            format_duration((updates_per_epoch - updates_this_epoch) / rate),
            *(
                self.metric_formatter.format_value(metrics[name])
                if name in metrics
                else "-"
                for name in self._metric_names
            ),
        ]
        if self._progress_rows == 0:
            self._column_widths = [len(heading) for heading in headings]
            self._column_widths[1] = len(
                f"{updates_per_epoch}/{updates_per_epoch} (100.0%)"
            )
        self._column_widths = [
            max(width, len(value))
            for width, value in zip(self._column_widths, values, strict=True)
        ]
        if self._progress_rows == 0:
            self.logger.info("")
            self.logger.info(
                " | ".join(
                    heading.center(width)
                    for heading, width in zip(
                        headings, self._column_widths, strict=True
                    )
                )
            )
        self.logger.info(
            " | ".join(
                value.rjust(width) if heading == "Updates" else value.center(width)
                for heading, value, width in zip(
                    headings, values, self._column_widths, strict=True
                )
            )
        )
        self._last_progress_time, self._last_progress_update_count = (
            now,
            updates_this_epoch,
        )
        self._progress_rows += 1

    def begin_evaluation(
        self,
        epoch_number: int,
        num_epochs: int,
        weight_source: str,
        total_batches: int,
    ) -> None:
        self._evaluation_started = time.perf_counter()
        self.logger.info("")
        self.logger.info(
            "[Epoch %d/%d] EVAL started | weight_source: %s | rank 0 batches: %d",
            epoch_number,
            num_epochs,
            weight_source,
            total_batches,
        )
        if total_batches:
            self.log_evaluation_progress(0, total_batches)

    def log_evaluation_progress(
        self, completed_batches: int, total_batches: int
    ) -> None:
        if self.is_main_process:
            width = len(str(total_batches))
            self.logger.info(
                "[EVAL rank 0] %*d/%d batches | %5.1f%% | elapsed %s",
                width,
                completed_batches,
                total_batches,
                100.0 * completed_batches / total_batches,
                format_duration(time.perf_counter() - self._evaluation_started),
                extra={"console_live": True},
            )

    def log_evaluation_reduction(self) -> None:
        self.logger.info(
            "[EVAL rank 0] local batches complete | reducing global metrics",
            extra={"console_live": True},
        )

    def log_epoch_summary(
        self,
        epoch_number: int,
        num_epochs: int,
        duration_seconds: float,
        checkpoint_path: Path | None,
        training_seconds: float,
        evaluation_seconds: float | None,
        saving_seconds: float,
        updates_this_epoch: int,
        skipped_windows_this_epoch: int,
        consumed_batches: int,
        training_metrics: Mapping[str, float],
        evaluation_metrics: Mapping[str, float],
        weight_source: str,
    ) -> None:
        """Log epoch durations, metrics, and the checkpoint publication."""
        self.logger.info("")
        self.logger.info("Epoch %d/%d | SUMMARY", epoch_number, num_epochs)
        for label, metrics in (
            ("TRAIN global (raw)", training_metrics),
            (f"EVAL global ({weight_source})", evaluation_metrics),
        ):
            self.logger.info("  %s", label)
            if metrics:
                self.logger.info(self.metric_formatter.format_metric_lines(metrics))
            else:
                self.logger.info("    -")
        for label, value in (
            ("Train time", format_duration(training_seconds)),
            (
                "Eval time",
                "-"
                if evaluation_seconds is None
                else format_duration(evaluation_seconds),
            ),
            ("Save time", format_duration(saving_seconds)),
            ("Total time", format_duration(duration_seconds)),
            ("Updates this epoch", str(updates_this_epoch)),
            ("Skipped windows", str(skipped_windows_this_epoch)),
            ("Batches per rank", str(consumed_batches)),
            ("Checkpoint", "-" if checkpoint_path is None else checkpoint_path.name),
        ):
            self.logger.info("  %-17s : %s", label, value)

    def log_run_completed(self, completed_epochs: int, update_count: int) -> None:
        """Log the final successful-run banner and progress counters."""
        self.logger.info("=" * _DIVIDER_LENGTH)
        self.logger.info("Training completed successfully!")
        self.logger.info(
            "Completed epochs: %d | Updates: %d", completed_epochs, update_count
        )
        self.logger.info("=" * _DIVIDER_LENGTH)

    def warn_skipped_window(
        self,
        consecutive_skipped_windows: int,
        maximum_consecutive_skipped_windows: int,
        reason: str,
    ) -> None:
        self.logger.warning(
            "Warning: consecutive skipped windows %d/%d: %s",
            consecutive_skipped_windows,
            maximum_consecutive_skipped_windows,
            reason,
        )

    def format_metric_lines(self, metrics: Mapping[str, float]) -> str:
        """Render metric names and values through the configured formatter."""
        return self.metric_formatter.format_metric_lines(metrics)

    def _write_record(self, record: Mapping[str, Any]) -> None:
        if self.history is not None:
            self.history.write(
                json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            )
            self.history.flush()


def _atomic_write_text(path: Path, text: str) -> None:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
