"""Camera bindings and timing evidence for one uncommitted local import."""

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from .backend.capture.calibration import read_calibration
from .backend.capture.media import duration_mismatch
from .text import Translator

__all__ = ["VideoHeader", "ImportDraft"]


@dataclass(frozen=True)
class VideoHeader:
    """Browser evidence for a selected file whose bytes are still local."""

    filename: str
    size: tuple[int, int] | None = None
    timing: tuple[Fraction, Fraction] | None = None
    rate_estimated: bool = False
    duration_uncertainty_s: Fraction = Fraction(0)

    @classmethod
    def from_browser(cls, data: dict[str, Any]) -> "VideoHeader":
        if "rate_num" not in data:
            return cls(data["filename"])
        rate = Fraction(data["rate_num"]) / Fraction(data["rate_den"])
        return cls(
            data["filename"],
            (data["width"], data["height"]),
            (rate, Fraction(data["duration"])),
            rate_estimated=data["rate_estimated"],
            duration_uncertainty_s=Fraction(1, 1000),
        )

    def summary(self, t: Translator) -> str:
        if self.timing is None:
            return t("import_preflight_unknown")
        rate, duration = self.timing
        label = f"{float(rate):.6g} fps"
        if self.rate_estimated:
            label = "≈ " + label
        elif rate.denominator != 1:
            label += f" ({rate})"
        return f"{label} · {float(duration):.3f} s"


@dataclass
class ImportDraft:
    """Keep slot assignments and calibration separate from the active capture until confirmation."""

    headers: list[VideoHeader | None] = field(default_factory=lambda: [None, None])
    names: list[str] = field(default_factory=lambda: ["", ""])
    calibration_bytes: bytes | None = None
    no_overlap: bool = False

    def select(self, index: int | None, videos: list[dict | None]) -> None:
        self.no_overlap = False
        if index is None:
            self.headers = [
                VideoHeader.from_browser(data) if data else None for data in videos
            ]
            self.names = [
                Path(header.filename).stem if header else ""
                for header in self.headers
            ]
        else:
            header = VideoHeader.from_browser(cast(dict, videos[index]))
            self.headers[index] = header
            self.names[index] = Path(header.filename).stem

    def timing_feedback(self, t: Translator) -> tuple[list[str], bool]:
        errors = []
        measured_rates = set()
        lower, upper = [], []
        needs_scan = False
        for header in self.headers:
            if header is None:
                continue
            if header.timing is None:
                errors.append(t("import_unknown_file", name=header.filename))
                continue
            rate, duration = header.timing
            if header.rate_estimated:
                needs_scan = True
            else:
                measured_rates.add(rate)
            lower.append(duration - header.duration_uncertainty_s)
            upper.append(duration + header.duration_uncertainty_s)
        if len(measured_rates) > 1:
            errors.append(t("import_fps_mismatch"))
        if len(lower) >= 2:
            # The browser reports track duration in milliseconds. Only reject a
            # group when even the closest possible durations exceed the limit.
            if duration_mismatch(min(upper), max(lower)):
                errors.append(t("import_duration_mismatch"))
            elif duration_mismatch(min(lower), max(upper)):
                needs_scan = True
        if self.no_overlap:
            errors.append(t("import_no_overlap"))
        return errors, needs_scan

    def readiness(self, t: Translator) -> tuple[bool, str]:
        errors, needs_scan = self.timing_feedback(t)
        if errors:
            return False, t("import_input_invalid")
        if None in self.headers:
            return False, t("missing_video", number=self.headers.index(None) + 1)
        if not all(self.names) or len(set(self.names)) != len(self.names):
            return False, t("import_invalid_names")
        if self.calibration_bytes is None:
            return False, t("missing_calibration")
        sizes = [
            header.size
            for header in self.headers
            if header is not None and header.size is not None
        ]
        try:
            read_calibration(self.calibration_bytes, self.names, sizes)
        except (ValueError, KeyError, TypeError) as exc:
            return False, f"{t('calibration_failed')} · {exc}"
        return True, t(
            "import_preflight_verify" if needs_scan else "import_preflight_ready"
        )
