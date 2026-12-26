"""The only place that turns measured values and days into text, in the current language and
rounded for display only."""

from collections.abc import Callable
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from sprintsplit.core.language import decimal_mark, tr
from sprintsplit.core.metrics import Unit

MISSING = "–"
_UNIT_SPACE = "\u202f"  # narrow and non-breaking
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
"""Not from `strftime`, whose names follow the system."""


def day_text(day: date, year: bool = True) -> str:
    """ "24.12.2026" or "24 Dec 2026": with the month as a word nobody takes it for the day."""
    german = f"{day:%d.%m.%Y}" if year else f"{day:%d.%m.}"
    english = f"{day.day} {MONTHS[day.month - 1]}"
    return tr(german, f"{english} {day.year}" if year else english)


class MeasurementFormatting:
    """Rounds half away from zero; `None` (not measured) becomes a dash."""

    @staticmethod
    def number(value: float | None, decimals: int, unit: str = "") -> str:
        """`unit` follows after a narrow space."""
        if value is None:
            return MISSING
        rounded = Decimal(str(float(value))).quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP)
        text = f"{abs(rounded) if rounded == 0 else rounded:f}".replace(".", decimal_mark())  # never "-0"
        return f"{text}{_UNIT_SPACE}{unit}" if unit else text

    @staticmethod
    def compact(value: float, decimals: int) -> str:
        """Like `number`, without trailing zeros: factors and values the user typed."""
        text = MeasurementFormatting.number(value, decimals)
        return text.rstrip("0").rstrip(decimal_mark()) if decimal_mark() in text else text

    @staticmethod
    def angle(degrees: float | None) -> str:
        text = MeasurementFormatting.number(degrees, 0)
        return text if degrees is None else f"{text}°"

    @staticmethod
    def time(seconds: float | None) -> str:
        return MeasurementFormatting.number(seconds, 3, "s")

    @staticmethod
    def distance(meters: float | None) -> str:
        return MeasurementFormatting.number(meters, 2, "m")

    @staticmethod
    def speed(meters_per_second: float | None) -> str:
        return MeasurementFormatting.number(meters_per_second, 2, "m/s")

    @staticmethod
    def live_speed(meters_per_second: float | None, kilometers_per_hour: bool = False) -> str:
        """The speed shown with every frame."""
        if kilometers_per_hour:
            return MeasurementFormatting.number(
                None if meters_per_second is None else meters_per_second * 3.6, 1, "km/h"
            )
        return MeasurementFormatting.speed(meters_per_second)

    @staticmethod
    def frame_rate(frames_per_second: float | None) -> str:
        return MeasurementFormatting.number(frames_per_second, 0, "fps")

    @staticmethod
    def percent(fraction: float | None) -> str:
        # Scaled as decimal digits: the float product 100 * 0.145 is just below 14.5.
        percent = None if fraction is None else float(Decimal(str(float(fraction))) * 100)
        return MeasurementFormatting.number(percent, 0, "%")


UNIT_FORMATS: dict[Unit, Callable[[float], str]] = {
    Unit.DEGREES: MeasurementFormatting.angle,
    Unit.SECONDS: MeasurementFormatting.time,
    Unit.STEPS_PER_SECOND: lambda v: MeasurementFormatting.number(v, 2, "Hz"),
    Unit.RATIO: MeasurementFormatting.percent,
    Unit.METERS: MeasurementFormatting.distance,
    Unit.METERS_PER_SECOND: MeasurementFormatting.speed,
}
"""How a value of the catalogue (`core.metrics`) is shown."""
