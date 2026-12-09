"""Text formatting for metric values, durations, and numeric ranges."""

import math
from collections.abc import Mapping
from decimal import ROUND_HALF_UP, Decimal, localcontext

__all__ = ["MetricFormatter", "format_duration", "format_numeric_range"]

_VALUE_DISPLAY_LIMIT = 1000.0


class MetricFormatter:
    """Render metric values with a fixed display precision.

    Parameters
    ----------
    significant_figures : int | None
        Display digits counting the leading zero below one. Magnitudes in
        ``[10**(1-n), 10**n)`` render fixed-point; other nonzero values use
        n significant digits in scientific notation. None uses three
        decimals in ``[0.001, 1000)`` and four significant digits outside
        it. Values above 1000 display as ``>1000`` so one bounded width
        holds every large magnitude.
    """

    def __init__(self, significant_figures: int | None) -> None:
        self.significant_figures = (
            4 if significant_figures is None else significant_figures
        )
        self._configured_figures = significant_figures

    def format_value(self, value: float) -> str:
        """Render one metric value without changing the stored number."""
        if not math.isfinite(value):
            return str(value)
        if value > _VALUE_DISPLAY_LIMIT:
            return f">{_VALUE_DISPLAY_LIMIT:.0f}"
        if value == 0.0:
            return f"{0.0:.{self.significant_figures - 1}f}"
        decimal_value = Decimal(str(value))
        exponent = decimal_value.adjusted()
        digits = self.significant_figures
        upper_exponent = 3 if self._configured_figures is None else digits
        with localcontext(rounding=ROUND_HALF_UP):
            if 1 - digits <= exponent < upper_exponent:
                decimals = (
                    3
                    if self._configured_figures is None
                    else digits - max(exponent + 1, 1)
                )
                rounded = Decimal(f"{decimal_value:.{decimals}f}")
                if rounded.adjusted() < upper_exponent:
                    if self._configured_figures is not None:
                        decimals = digits - max(rounded.adjusted() + 1, 1)
                    return f"{rounded:.{decimals}f}"
            mantissa, scientific_exponent = f"{decimal_value:.{digits - 1}e}".split(
                "e"
            )
            return f"{mantissa}e{int(scientific_exponent):+03d}"

    def format_metric_lines(self, metrics: Mapping[str, float]) -> str:
        """Render sorted metric names and values on aligned lines."""
        name_width = max(map(len, metrics), default=0)
        return "\n".join(
            f"    {name:<{name_width}}  {self.format_value(metrics[name])}"
            for name in sorted(metrics)
        )


def format_duration(seconds: float) -> str:
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_numeric_range(values: list[float]) -> str:
    minimum_value = min(values)
    maximum_value = max(values)
    if minimum_value == maximum_value:
        return f"{minimum_value:.2e}"
    return f"{minimum_value:.2e} - {maximum_value:.2e}"
