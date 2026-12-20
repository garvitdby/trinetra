"""Polygon zones and geometry helpers. Pure Python/numpy, no model needed."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

Box = tuple[float, float, float, float]  # x1, y1, x2, y2
Point = tuple[float, float]


@dataclass(frozen=True)
class Zone:
    name: str
    points: tuple[Point, ...]
    restricted: bool = False  # any person inside raises `intrusion`
    guard: tuple[str, ...] = ()  # object classes guarded here (COCO names)
    mode: str = "object"  # "object" (detector) or "change" (pixel diff, for small/unknown items)

    def __post_init__(self):
        if len(self.points) < 3:
            raise ValueError(f"Zone '{self.name}' needs at least 3 points")
        if polygon_area(self.points) <= 0:
            raise ValueError(f"Zone '{self.name}' has zero area: check its coordinates")
        if self.mode not in ("object", "change"):
            raise ValueError(f"Zone '{self.name}': mode must be 'object' or 'change'")

    @property
    def normalised(self) -> bool:
        return all(0 <= v <= 1 for p in self.points for v in p)

    def to_pixels(self, width: int, height: int) -> "Zone":
        if not self.normalised:
            return self
        return replace(self, points=tuple((x * width, y * height) for x, y in self.points))

    def bbox(self) -> tuple[int, int, int, int]:
        xs, ys = zip(*self.points, strict=True)
        return int(min(xs)), int(min(ys)), int(np.ceil(max(xs))), int(np.ceil(max(ys)))

    def contains(self, point: Point) -> bool:
        return point_in_polygon(point, self.points)

    def overlap(self, box: Box) -> float:
        """Fraction of the box's area that lies inside the zone (0..1)."""
        return box_overlap_ratio(box, self.points)


def box_zone(name: str, box: Box, **kw) -> Zone:
    x1, y1, x2, y2 = box
    return Zone(name, ((x1, y1), (x2, y1), (x2, y2), (x1, y2)), **kw)


def _on_segment(p: Point, a: Point, b: Point, eps: float = 1e-9) -> bool:
    (px, py), (ax, ay), (bx, by) = p, a, b
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    if abs(cross) > eps * max(1.0, abs(bx - ax) + abs(by - ay)):
        return False
    return (
        min(ax, bx) - eps <= px <= max(ax, bx) + eps
        and min(ay, by) - eps <= py <= max(ay, by) + eps
    )


def point_in_polygon(point: Point, poly) -> bool:
    """Ray casting. Points on an edge or vertex count as inside."""
    x, y = point
    n = len(poly)
    inside = False
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if _on_segment(point, a, b):
            return True
        (ax, ay), (bx, by) = a, b
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def polygon_area(poly) -> float:
    if len(poly) < 3:
        return 0.0
    pts = np.asarray(poly, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def clip_to_box(poly, box: Box) -> list[Point]:
    """Sutherland-Hodgman: clip any polygon against an axis-aligned box."""
    x1, y1, x2, y2 = box
    edges = (
        (lambda p: p[0] >= x1, lambda a, b: _cut_x(a, b, x1)),
        (lambda p: p[0] <= x2, lambda a, b: _cut_x(a, b, x2)),
        (lambda p: p[1] >= y1, lambda a, b: _cut_y(a, b, y1)),
        (lambda p: p[1] <= y2, lambda a, b: _cut_y(a, b, y2)),
    )
    out = list(poly)
    for inside, cut in edges:
        if not out:
            break
        src, out = out, []
        for i, cur in enumerate(src):
            prev = src[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(cut(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(cut(prev, cur))
    return out


def _cut_x(a: Point, b: Point, x: float) -> Point:
    t = (x - a[0]) / (b[0] - a[0])
    return x, a[1] + t * (b[1] - a[1])


def _cut_y(a: Point, b: Point, y: float) -> Point:
    t = (y - a[1]) / (b[1] - a[1])
    return a[0] + t * (b[0] - a[0]), y


def box_overlap_ratio(box: Box, poly) -> float:
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    if area == 0:
        return 0.0
    return min(1.0, polygon_area(clip_to_box(poly, box)) / area)


def box_intersection_ratio(a: Box, b: Box) -> float:
    """Fraction of box a's area covered by box b."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return max(0.0, iw) * max(0.0, ih) / area if iw > 0 and ih > 0 and area > 0 else 0.0


def center(box: Box) -> Point:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def parse_zone(d: dict) -> Zone:
    if "box" in d:
        x1, y1, x2, y2 = d["box"]
        points = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    else:
        points = tuple(tuple(p) for p in d["points"])
    guard = d.get("guard") or ()
    return Zone(
        name=str(d["name"]),
        points=points,
        restricted=bool(d.get("restricted", False)),
        guard=(guard,) if isinstance(guard, str) else tuple(guard),
        mode=d.get("mode", "object"),
    )


def load_zones(path: str | Path) -> list[Zone]:
    """Load zones from YAML (`zones: [...]`). Coordinates in pixels or normalised to 0..1."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    zones = [parse_zone(d) for d in data.get("zones", [])]
    names = [z.name for z in zones]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate zone names in {path}")
    return zones
