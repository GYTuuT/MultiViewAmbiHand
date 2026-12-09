"""Check metric formatting and toy-run logs from the repository root."""

import fcntl
import json
import math
import os
import pty
import re
import select
import struct
import subprocess
import sys
import termios
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import TensorDataset

sys.path.insert(0, os.getcwd())

from common.training.ddp_runner import (
    DataLoaderConfig,
    EvaluationPhase,
    EvaluationBatchOutput,
    MetricContribution,
    run_training,
)
from common.training.ddp_runner.execution.evaluation import run_evaluation_epoch
from common.training.ddp_runner.examples.train_toy import build_recipe
from common.training.ddp_runner.reporting.formatting import format_duration
from common.training.ddp_runner.reporting.run_log import RunLog
from common.training.ddp_runner.process import ProcessContext
from common.training.ddp_runner.execution.data import create_evaluation_data_loader
from ProjectPathManager import PROJECT_PATH_MANAGER


def check_values(directory: Path) -> None:
    cases = {
        4: {
            0.0: "0.000",
            6.25: "6.250",
            89.04: "89.04",
            0.521: "0.521",
            9.9995: "10.00",
            99.995: "100.0",
            999.95: "1000",
            0.001: "0.001",
            0.000521: "5.210e-04",
            0.00099995: "1.000e-03",
            1e-100: "1.000e-100",
            math.nextafter(0.0, 1.0): "5.000e-324",
        },
        3: {9.999: "10.0", 99.99: "100", 0.521: "0.52", 0.00521: "5.21e-03"},
        1: {0.0: "0", 9.5: "1e+01", 0.521: "5e-01", 1.0: "1"},
        None: {
            0.0: "0.000",
            0.001: "0.001",
            6.25: "6.250",
            9.9995: "10.000",
            999.9994: "999.999",
            999.9995: "1.000e+03",
            1000.0: "1.000e+03",
            0.000521: "5.210e-04",
        },
        30: {1.25: "1.25" + "0" * 27},
    }
    for digits, values in cases.items():
        run_log = RunLog(directory, False, digits)
        try:
            for value, expected in values.items():
                for sign in (1, -1):
                    signed_expected = (
                        "-" + expected if sign < 0 and value else expected
                    )
                    actual = run_log.format_metric_lines({"value": sign * value})
                    assert actual.split()[-1] == signed_expected, actual
            for value in (math.nan, math.inf, -math.inf):
                assert run_log.format_metric_lines({"value": value}).endswith(
                    str(value)
                )
        finally:
            run_log.close()


def check_value_cap(directory: Path) -> None:
    cases = {
        4: {
            1000.0: "1000",
            1000.5: ">1000",
            9999.0: ">1000",
            10000.0: ">1000",
            1e100: ">1000",
            sys.float_info.max: ">1000",
        },
        3: {1001.0: ">1000"},
        30: {1e6: ">1000"},
        None: {1000.0: "1.000e+03", 1000.5: ">1000"},
    }
    for digits, values in cases.items():
        run_log = RunLog(directory, False, digits)
        try:
            for value, expected in values.items():
                actual = run_log.format_metric_lines({"value": value}).split()[-1]
                assert actual == expected, (digits, value, actual)
            for value in (-1001.0, -1e100):
                assert (
                    run_log.format_metric_lines({"value": value}).split()[-1]
                    != ">1000"
                )
        finally:
            run_log.close()


def check_columns(directory: Path) -> None:
    console = StringIO()
    with (
        redirect_stderr(console),
        patch(
            "common.training.ddp_runner.reporting.run_log.time.perf_counter",
            side_effect=[0, 0, *range(1, 25)],
        ),
    ):
        run_log = RunLog(directory, True, 4)
        try:
            run_log.begin_epoch(1, 2, [1e-4])
            assert "Training started" not in console.getvalue()
            values = {
                "training_loss": 21.9,
                "a": 6.25,
                "b": 89.04,
                "c": 0.521,
                "delta_sample0_ra_mpjpe_mm": 121.4,
            }
            for index in range(1, 22):
                current = dict(values)
                if index == 2:
                    current["a"] = -1e100
                    del current["b"]
                run_log.log_update_progress(index * 100, 36369, current)
            late_metrics = {**values, "new_metric": 0.000521}
            run_log.log_update_progress(2200, 36369, late_metrics)
            run_log.record_phase_end("train", 1, 2, 22, "raw", late_metrics)
            run_log.log_epoch_summary(
                1, 2, 22.0, None, 22.0, None, 0.0, 22, 0, 22, late_metrics, {}, "raw"
            )
            run_log.begin_epoch(2, 2, [1e-5])
            assert "[Epoch 2/2] Training started" in console.getvalue()
            run_log.log_update_progress(
                100, 36369, {**late_metrics, "training_loss": 5e4}
            )
        finally:
            run_log.close()
    log = (directory / "training.log").read_text()
    assert console.getvalue() == log
    assert "G01" not in log and "G02" not in log and "  TRAIN |" not in log
    lines = log.splitlines()
    headers = [line for line in lines if line.strip().startswith("Time ")]
    rows = [line for line in lines if re.match(r"\d{2}:\d{2}:\d{2} ", line)]
    assert len(rows) == 23
    assert len(headers) == 2
    expected_headings = [
        "Time",
        "Updates",
        "Updates/s",
        "ETA",
        "Loss",
        "M01",
        "M02",
        "M03",
        "M04",
    ]
    first_widths = [8, 20, 9, 8, 5, 5, 5, 5, 5]
    assert [len(cell) for cell in headers[0].split(" | ")] == first_widths
    assert headers[0] == headers[1]
    for header in headers:
        cells = header.split(" | ")
        assert [cell.strip() for cell in cells] == expected_headings
        for cell in cells:
            left = len(cell) - len(cell.lstrip())
            right = len(cell) - len(cell.rstrip())
            assert abs(left - right) <= 1, cell
    for index, row in enumerate(rows):
        widths = list(first_widths)
        if 1 <= index < 22:
            widths[5] = 11
        row_cells = row.split(" | ")
        assert [len(cell) for cell in row_cells] == widths
        for column, cell in enumerate(row_cells):
            if column == 1:
                assert cell == cell.rstrip(), cell
            else:
                left = len(cell) - len(cell.lstrip())
                right = len(cell) - len(cell.rstrip())
                assert abs(left - right) <= 1, cell
    cells = [[cell.strip() for cell in row.split(" | ")] for row in rows]
    assert cells[0][1] == "100/36369 (0.3%)"
    assert cells[1][5:7] == ["-1.000e+100", "-"]
    assert cells[2][5] == "6.250"
    assert all(row[2] == "100.0" for row in cells)
    assert cells[22][4] == ">1000"
    assert log.count("TRAIN metrics | rank 0 interval") == 1
    assert log.index("M04  : delta_sample0_ra_mpjpe_mm") < log.index("[Epoch 1/2]")
    assert "delta_sample0_ra_mpjpe_mm" not in "\n".join(rows + headers)
    assert "M05" not in log
    assert "new_metric" not in "\n".join(rows + headers)
    assert "new_metric" in log.split("SUMMARY", 1)[1]
    record = json.loads((directory / "metrics.jsonl").read_text())
    assert record["metrics"]["new_metric"] == 0.000521
    for index, line in enumerate(lines):
        if line.strip().startswith("Time "):
            assert lines[index - 1] == ""
        if "Training started" in line:
            assert lines[index - 1] == "-" * 70
            assert lines[index - 2] == ""
    summary = run_log.format_metric_lines(
        {"short": 6.25, "long_metric_name": -1e100}
    )
    assert summary.splitlines() == [
        "    long_metric_name  -1.000e+100",
        "    short             6.250",
    ]


def check_timing(directory: Path) -> None:
    assert format_duration(3661.9) == "01:01:01"
    console = StringIO()
    with (
        redirect_stderr(console),
        patch(
            "common.training.ddp_runner.reporting.run_log.time.perf_counter",
            side_effect=[0, 0, 10, 20, 30, 40],
        ),
    ):
        run_log = RunLog(directory, True, 4)
        try:
            run_log.begin_epoch(1, 1, [1e-4])
            for completed in (100, 300, 600, 1000):
                run_log.log_update_progress(completed, 1000, {"training_loss": 1.0})
        finally:
            run_log.close()
    rows = [
        [cell.strip() for cell in line.split(" | ")]
        for line in console.getvalue().splitlines()
        if re.match(r"\d{2}:\d{2}:\d{2} ", line)
    ]
    assert len(rows) == 4
    assert [len(row) for row in rows] == [5] * 4
    assert [row[2] for row in rows] == ["10.00", "15.00", "20.00", "30.00"]
    assert [row[3] for row in rows] == [
        "00:01:30",
        "00:00:46",
        "00:00:20",
        "00:00:00",
    ]


def check_terminal(directory: Path) -> None:
    master, slave = pty.openpty()
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        with (
            os.fdopen(slave, "w", encoding="utf-8", closefd=False) as terminal,
            redirect_stderr(terminal),
        ):
            run_log = RunLog(directory, True, 4)
            try:
                run_log.begin_evaluation(1, 1, "ema", 3418)
                run_log.log_evaluation_progress(1000, 3418)
                run_log.log_evaluation_progress(2000, 3418)
                run_log.logger.warning("visible warning")
                run_log.log_evaluation_progress(3418, 3418)
                run_log.log_evaluation_reduction()
                run_log.logger.info("x", extra={"console_live": True})
                run_log.record_phase_end(
                    "evaluation", 1, 1, 0, "ema", {"metric": 1.23456789}
                )
                run_log.log_evaluation_progress(3418, 3418)
                try:
                    raise RuntimeError("expected failure")
                except RuntimeError:
                    run_log.logger.exception("evaluation failed")
                run_log.log_evaluation_progress(3418, 3418)
            finally:
                run_log.close()
        os.set_blocking(master, False)
        chunks = []
        while select.select([master], [], [], 0)[0]:
            chunks.append(os.read(master, 65536))
        output = b"".join(chunks).decode().replace("\r\n", "\n")
        assert "\r[EVAL rank 0] 1000/3418" in output
        assert "\r[EVAL rank 0] 2000/3418" in output
        assert "\nvisible warning\n" in output
        assert "\nevaluation failed\nTraceback" in output
        assert "\rx " in output
        assert output.endswith("\n")
        rendered_lines = []
        line = []
        cursor = 0
        for character in output:
            if character == "\r":
                cursor = 0
            elif character == "\n":
                rendered_lines.append("".join(line).rstrip())
                line, cursor = [], 0
            else:
                if cursor == len(line):
                    line.append(character)
                else:
                    line[cursor] = character
                cursor += 1
        assert "x" in rendered_lines
        assert "visible warning" in rendered_lines
        for segment in output.split("\r")[1:]:
            assert len(segment.split("\n")[0]) < 80
        log_bytes = (directory / "training.log").read_bytes()
        assert b"\r" not in log_bytes and b"\x1b" not in log_bytes
        log = log_bytes.decode()
        assert "1000/3418" in log and "2000/3418" in log
        assert "EVAL completed | global metrics ready" in log
        assert "expected failure" in log
        record = json.loads((directory / "metrics.jsonl").read_text())
        assert record["metrics"] == {"metric": 1.23456789}
    finally:
        os.close(master)
        os.close(slave)


def check_toy_run(directory: Path) -> None:
    with TemporaryFile(mode="w+", encoding="utf-8") as console:
        with redirect_stderr(console):
            result = run_training(
                build_recipe,
                output_directory=directory,
                num_epochs=2,
                learning_rate=1e-3,
                gradient_accumulation_steps=2,
                log_every_n_updates=3,
            )
        assert result is not None
        console.seek(0)
        console_text = console.read()
    log = (directory / "training.log").read_text()
    assert console_text == log and "\r" not in log
    assert "[Epoch 2/2] TRAIN completed" in log
    assert "EVAL global (raw)" in log and "mean_squared_error" in log
    assert log.count("Updates this epoch : 4") == 2
    assert log.count("[EVAL rank 0] 3/3 batches | 100.0%") == 2
    assert "local batches complete | reducing global metrics" in log
    assert "Training completed successfully!" in log
    rows = [
        line for line in log.splitlines() if re.match(r"\d{2}:\d{2}:\d{2} ", line)
    ]
    assert [line.split(" | ")[1].strip() for line in rows] == [
        "3/4 (75.0%)",
        "4/4 (100.0%)",
        "2/4 (50.0%)",
        "4/4 (100.0%)",
    ]
    assert log.count("TRAIN metrics | rank 0 interval") == 1
    assert log.index("Starting training loop") < log.index("TRAIN metrics")
    assert log.index("M01  : mean_squared_error") < log.index("[Epoch 1/2]")
    assert sum(line.strip().startswith("Time ") for line in log.splitlines()) == 2
    for epoch in (1, 2):
        assert f"global metrics ready\n\n[Epoch {epoch}/2] EVAL started" in log
        assert f"global metrics ready\n[Epoch {epoch}/2] SAVE started" in log
        assert re.search(rf"SAVE completed[^\n]+\n\nEpoch {epoch}/2 \| SUMMARY", log)
    assert "\n\n" + "-" * 70 + "\n[Epoch 2/2]" in log
    assert "\n\n\n" not in log
    assert result.update_count == 8
    records = [
        json.loads(line)
        for line in (directory / "metrics.jsonl").read_text().splitlines()
    ]
    assert records[0]["event"] == "run_start"
    assert [
        (record["phase"], record["epoch_number"], record["update_count"])
        for record in records[1:]
    ] == [
        ("train", 1, 4),
        ("evaluation", 1, 4),
        ("train", 2, 8),
        ("evaluation", 2, 8),
    ]
    assert sorted(path.name for path in (directory / "checkpoints").iterdir()) == [
        "after_epoch_0001.pt",
        "after_epoch_0002.pt",
    ]
    assert records[-1]["metrics"] == result.last_evaluation_metrics
    assert records[-2]["metrics"] == result.last_training_metrics
    settings = json.loads((directory / "training_run_config.json").read_text())
    assert settings["run_settings"]["metric_significant_figures"] == 4


def check_save_only_and_early_failure(directory: Path) -> None:
    recipe = build_recipe()
    recipe.evaluation_phase = None
    console = StringIO()
    with redirect_stderr(console):
        run_training(
            lambda: recipe,
            output_directory=directory / "save-only",
            num_epochs=1,
            log_every_n_updates=3,
        )
    log = console.getvalue()
    assert "global metrics ready\n\n[Epoch 1/1] SAVE started" in log
    assert "EVAL started" not in log
    assert "Eval time         : -" in log
    assert re.search(r"SAVE completed[^\n]+\n\nEpoch 1/1 \| SUMMARY", log)
    assert "\n\n\n" not in log

    console = StringIO()
    with (
        redirect_stderr(console),
        patch(
            "common.training.ddp_runner.execution.epoch._fetch_training_batch",
            side_effect=RuntimeError("expected early failure"),
        ),
    ):
        try:
            run_training(
                build_recipe, output_directory=directory / "failure", num_epochs=1
            )
        except RuntimeError as error:
            assert str(error) == "expected early failure"
        else:
            raise AssertionError("expected early failure was not propagated")
    log = console.getvalue()
    assert log.count("[Epoch 1/1] Training started") == 1
    assert log.index("[Epoch 1/1] Training started") < log.index("Training failed:")
    assert "TRAIN metrics" not in log
    assert (directory / "failure" / "training.log").read_text() == log


def evaluation_batch_fn(
    model: torch.nn.Module, batch: tuple[torch.Tensor]
) -> EvaluationBatchOutput:
    values = model(batch[0])
    return EvaluationBatchOutput(
        {"value": MetricContribution(values.sum(), values.numel())}
    )


def distributed_worker(rank: int, directory: str) -> None:
    root = Path(directory)
    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2
    )
    process = ProcessContext(rank, rank, 2, torch.device("cpu"), True, rank == 0)
    run_log = RunLog(root / "output", rank == 0, 4)
    try:
        for size in (203, 1):
            phase = EvaluationPhase(
                TensorDataset(torch.arange(size, dtype=torch.float32).unsqueeze(1)),
                DataLoaderConfig(1),
                evaluation_batch_fn,
            )
            loader = create_evaluation_data_loader(phase, process, 0)
            assert len(loader) == ((size + 1) // 2 if rank == 0 else size // 2)
            run_log.begin_evaluation(1, 1, "raw", len(loader))
            result = run_evaluation_epoch(
                torch.nn.Identity(), phase, loader, process, "float32", run_log
            )
            assert result == {"value": (size - 1) / 2}
            run_log.record_phase_end("evaluation", 1, 1, 0, "raw", result)
    finally:
        run_log.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        mp.spawn(distributed_worker, args=(sys.argv[1],), nprocs=2)
    else:
        PROJECT_PATH_MANAGER.run_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix="ddp-run_log-check-", dir=PROJECT_PATH_MANAGER.run_root
        ) as temporary:
            directory = Path(temporary)
            check_values(directory)
            check_value_cap(directory / "cap")
            check_columns(directory / "columns")
            check_timing(directory / "timing")
            check_terminal(directory / "terminal")
            check_toy_run(directory / "toy")
            check_save_only_and_early_failure(directory / "boundaries")
            subprocess.run(
                [sys.executable, __file__, str(directory)],
                check=True,
                capture_output=True,
                text=True,
                timeout=45,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            records = [
                json.loads(line)
                for line in (directory / "output" / "metrics.jsonl")
                .read_text()
                .splitlines()
            ]
            assert [record["metrics"] for record in records] == [
                {"value": 101.0},
                {"value": 0.0},
            ]
            log = (directory / "output" / "training.log").read_text()
            assert re.findall(r"\[EVAL rank 0\]\s+(\d+)/102 batches", log) == [
                "0",
                "100",
                "102",
            ]
        print(
            "PASS: values, single-line columns, terminal refresh, files, toy training and distributed evaluation"
        )
