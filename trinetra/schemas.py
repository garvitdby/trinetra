from dataclasses import asdict, dataclass, field


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in image pixels
    track_id: int | None = None
    experimental: bool = False  # weak class: reported, never alerts


@dataclass
class Prediction:
    module: str
    alert: bool
    label: str | None = None  # top class for classifiers
    scores: dict[str, float] = field(default_factory=dict)
    detections: list[Detection] = field(default_factory=list)
    latency_ms: float = 0.0
    experimental: bool = False  # module not validated for real-world use

    def to_dict(self) -> dict:
        return asdict(self)
