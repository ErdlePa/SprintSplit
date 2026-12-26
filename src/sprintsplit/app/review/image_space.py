"""The one place that converts between image pixels (origin bottom-left, y up) and widget coordinates
(origin top-left, y down) for an image shown with its aspect ratio, zoomed and panned."""

from __future__ import annotations

from dataclasses import dataclass, replace

from sprintsplit.core.geometry import Vector2

MAXIMUM_ZOOM = 8.0


@dataclass(frozen=True, slots=True)
class ImageSpace:
    image_width: float
    image_height: float
    view_width: float
    view_height: float
    zoom: float = 1.0
    """1 = the whole image fits into the view."""
    pan: tuple[float, float] = (0.0, 0.0)
    """Shift of the image centre from the view centre, view pixels."""

    @property
    def scale(self) -> float:
        """View pixels per image pixel."""
        fit = min(self.view_width / self.image_width, self.view_height / self.image_height)
        return fit * self.zoom

    @property
    def origin(self) -> tuple[float, float]:
        """View position of the image's top-left corner."""
        return (
            (self.view_width - self.image_width * self.scale) / 2 + self.pan[0],
            (self.view_height - self.image_height * self.scale) / 2 + self.pan[1],
        )

    def to_view(self, point: Vector2) -> tuple[float, float]:
        x, y = self.origin
        return x + point.x * self.scale, y + (self.image_height - point.y) * self.scale

    def to_image(self, x: float, y: float) -> Vector2:
        left, top = self.origin
        return Vector2((x - left) / self.scale, self.image_height - (y - top) / self.scale)

    def zoomed(self, factor: float, x: float, y: float) -> ImageSpace:
        """Zoomed by `factor` so that the image point under the view position `(x, y)` stays there.

        At zoom 1 the image is centred again.
        """
        zoom = min(MAXIMUM_ZOOM, max(1.0, self.zoom * factor))
        if zoom == 1.0:
            return replace(self, zoom=1.0, pan=(0.0, 0.0))
        anchor = self.to_image(x, y)
        moved = replace(self, zoom=zoom)
        new_x, new_y = moved.to_view(anchor)
        return replace(moved, pan=(moved.pan[0] + x - new_x, moved.pan[1] + y - new_y))
