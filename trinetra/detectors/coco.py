import numpy as np

from trinetra import yolo
from trinetra.detectors.base import Detector
from trinetra.onnx_runtime import get_session, run
from trinetra.schemas import Detection, Prediction

# The 80 COCO class names, in YOLO export order.
COCO_CLASSES = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant "
    "stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe "
    "backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat "
    "baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl "
    "banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch "
    "potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave "
    "oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush"
).split()


def canonical(name: str) -> str:
    """'cell phone' / 'Cell-Phone' -> 'cell_phone'."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


class CocoDetector(Detector):
    """COCO-pretrained YOLO11n, filtered to people plus guardable objects. Local CLI only."""

    name = "coco"
    config_key = "coco"

    def __init__(self, extra_classes: tuple[str, ...] = ()):
        super().__init__()
        wanted = {canonical(c) for c in (*self.cfg["keep"], *extra_classes)}
        unknown = wanted - set(COCO_CLASSES)
        if unknown:
            raise ValueError(
                f"Not COCO classes: {', '.join(sorted(unknown))}. "
                f"Use one of: {', '.join(COCO_CLASSES)}"
            )
        self.keep_ids = {i for i, c in enumerate(COCO_CLASSES) if c in wanted}

    def _predict(self, bgr: np.ndarray) -> Prediction:
        x, scale, pad = yolo.preprocess(bgr, self.cfg["input_size"])
        out = run(get_session(self.model_path()), x)[0]
        detections = [
            Detection(COCO_CLASSES[c], s, box)
            for c, s, box in yolo.decode(
                out,
                len(COCO_CLASSES),
                self.cfg["confidence"],
                self.cfg["iou"],
                scale,
                pad,
                bgr.shape,
                self.keep_ids,
            )
        ]
        return Prediction(module=self.name, detections=detections, alert=False)
