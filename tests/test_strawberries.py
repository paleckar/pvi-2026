import functools
import json
import tempfile
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from tests import PVITestCase

CLASSES = ("strawberry",)
NUM_IMAGES = {"train": 32, "valid": 8}
NUM_BOXES = {"train": 376, "valid": 99}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@functools.cache
def reference_boxes() -> dict[str, dict]:
    """Annotated boxes (x1, y1, x2, y2) in pixels and the shape (height, width) of the validation images."""
    with open(PVITestCase.rpath("tests/data/strawberries-valid_boxes.json"), encoding="utf-8") as f:
        return json.load(f)


@functools.cache
def load_valid() -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """RGB validation images read directly from the zip file and their annotated boxes in pixels."""
    images, boxes = [], []
    with zipfile.ZipFile(PVITestCase.rpath("data/strawberries.zip")) as z:
        for name, ref in reference_boxes().items():
            bgr = cv.imdecode(np.frombuffer(z.read(f"strawberries/{name}"), dtype=np.uint8), cv.IMREAD_COLOR)
            images.append(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
            boxes.append(np.array(ref["boxes"], dtype=np.float64).reshape(-1, 4))
    return tuple(images), tuple(boxes)


CVAT_XML = """<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta>
    <task>
      <labels>
        <label>
          <name>strawberry</name>
          <type>rectangle</type>
        </label>
      </labels>
    </task>
  </meta>
  <image id="0" name="images/train/a.jpg" width="200" height="100">
    <box label="strawberry" source="manual" occluded="0" xtl="10.00" ytl="20.00" xbr="50.00" ybr="60.00" z_order="0">
    </box>
    <box label="strawberry" source="manual" occluded="1" xtl="100.00" ytl="0.00" xbr="200.00" ybr="100.00" z_order="0">
    </box>
  </image>
  <image id="1" name="images/valid/b.jpg" width="50" height="80">
  </image>
  <image id="2" name="images/valid/c.jpg" width="400" height="300">
    <box label="strawberry" source="manual" occluded="0" xtl="30.50" ytl="45.00" xbr="70.50" ybr="105.00" z_order="0">
    </box>
  </image>
</annotations>
"""

# rows (class, cx, cy, w, h) normalized by the image size
CVAT_EXPECTED = {
    "images/train/a.jpg": [[0, 0.15, 0.4, 0.2, 0.4], [0, 0.75, 0.5, 0.5, 1.0]],
    "images/valid/b.jpg": [],
    "images/valid/c.jpg": [[0, 0.12625, 0.25, 0.1, 0.2]],
}


class TestCvatToYolo(PVITestCase):
    """Conversion of a made-up CVAT XML file to the YOLO format."""

    def convert(self) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annotations.xml"
            path.write_text(CVAT_XML, encoding="utf-8")
            labels = self.params["cvat_to_yolo_fn"](path)
        self.assertIsInstance(labels, dict, msg="cvat_to_yolo must return a dict {image name: labels}")
        return labels

    def test_names(self):
        labels = self.convert()
        self.assertEqual(
            sorted(labels),
            sorted(CVAT_EXPECTED),
            msg="The keys must be the image names from the XML file (attribute name of <image>), including the "
            "images without boxes",
        )

    def test_values(self):
        labels = self.convert()
        for name, expected in CVAT_EXPECTED.items():
            actual = np.asarray(labels[name], dtype=np.float64)
            expected = np.array(expected, dtype=np.float64).reshape(-1, 5)
            self.assertEqual(
                actual.shape, expected.shape, msg=f"{name}: expected an array of shape {expected.shape} (class cx cy w h)"
            )
            self.assertArraysClose(
                actual,
                expected,
                atol=1e-6,
                msg=f"{name}: wrong labels. The rows must be (class, cx, cy, w, h), where (cx, cy) is the center and "
                "(w, h) the size of the box, normalized by the width and height of the image.",
            )


class TestLabels(PVITestCase):
    """The label files and the dataset configuration of the notebook."""

    def test_label_files(self):
        data_root = Path(self.params["data_root"])
        for split in ("train", "valid"):
            images = sorted(p for p in (data_root / "images" / split).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            self.assertEqual(len(images), NUM_IMAGES[split], msg=f"Expected {NUM_IMAGES[split]} images in {split}")
            num_boxes = 0
            for image in images:
                path = data_root / "labels" / split / f"{image.stem}.txt"
                self.assertTrue(path.exists(), msg=f"Missing label file {path}")
                rows = np.loadtxt(path, ndmin=2).reshape(-1, 5)
                self.assertTrue(np.all(rows[:, 0] == 0), msg=f"{path}: the class index of strawberry must be 0")
                self.assertTrue(
                    np.all((rows[:, 1:] >= 0) & (rows[:, 1:] <= 1)),
                    msg=f"{path}: coordinates must be normalized to the range 0 to 1",
                )
                num_boxes += len(rows)
            self.assertEqual(
                num_boxes, NUM_BOXES[split], msg=f"Expected {NUM_BOXES[split]} boxes in the {split} label files"
            )

    def test_valid_boxes(self):
        data_root = Path(self.params["data_root"])
        for name, ref in reference_boxes().items():
            height, width = ref["shape"]
            path = data_root / "labels" / "valid" / f"{Path(name).stem}.txt"
            rows = np.loadtxt(path, ndmin=2).reshape(-1, 5)
            cx, cy, w, h = rows[:, 1] * width, rows[:, 2] * height, rows[:, 3] * width, rows[:, 4] * height
            actual = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
            expected = np.array(ref["boxes"])
            self.assertEqual(len(actual), len(expected), msg=f"{path}: expected {len(expected)} boxes")
            # the order of the boxes does not matter
            actual = actual[np.lexsort(actual.T[::-1])]
            expected = expected[np.lexsort(expected.T[::-1])]
            self.assertArraysClose(
                actual,
                expected,
                rtol=0,
                atol=0.5,
                msg=f"{path}: the boxes do not match the annotations. Are the rows (class, cx, cy, w, h) normalized by "
                "the width and height of the image?",
            )

    def test_yaml(self):
        path = Path(self.params["dataset_yaml"])
        self.assertTrue(path.exists(), msg=f"Dataset configuration {path} does not exist")
        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        names = config.get("names")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        self.assertEqual(list(names or []), list(CLASSES), msg="names must contain the single class strawberry")
        root = Path(config.get("path", ""))
        self.assertTrue(
            root.is_absolute(),
            msg="Use an absolute path (key path), relative paths are resolved by ultralytics against its datasets "
            "directory, not against the notebook",
        )
        for key, split in (("train", "train"), ("val", "valid")):
            self.assertIn(key, config, msg=f"Missing key {key}")
            directory = (root / config[key]).resolve()
            self.assertTrue(directory.is_dir(), msg=f"{key}: directory {directory} does not exist")
            self.assertEqual(
                directory, (root / "images" / split).resolve(), msg=f"{key} must point to the {split} images"
            )


def iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """IoU of all pairs of boxes (x1, y1, x2, y2), shape (len(boxes1), len(boxes2))."""
    tl = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    br = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection = np.prod(np.clip(br - tl, 0, None), axis=2)
    area1 = np.prod(boxes1[:, 2:] - boxes1[:, :2], axis=1)
    area2 = np.prod(boxes2[:, 2:] - boxes2[:, :2], axis=1)
    return intersection / (area1[:, None] + area2[None, :] - intersection)


def average_precision(detections: list[np.ndarray], boxes_true: list[np.ndarray], iou_threshold: float = 0.5) -> float:
    """
    Reference average precision (as in the lecture): the detections of all images are sorted by the score, each is
    matched to the not yet matched annotated box of the same image with the highest IoU, AP is the area under the
    precision-recall curve with the precision replaced by the maximum precision at the same or higher recall.
    """
    scores, correct = [], []
    for dets, boxes in zip(detections, boxes_true):
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        dets = dets[np.argsort(-dets[:, 4], kind="stable")]
        matched = np.zeros(len(boxes), dtype=bool)
        for det, det_iou in zip(dets, iou_matrix(dets[:, :4], boxes)):
            det_iou = np.where(matched, -1.0, det_iou)
            best = int(det_iou.argmax()) if len(boxes) else -1
            is_tp = best >= 0 and det_iou[best] >= iou_threshold
            if is_tp:
                matched[best] = True
            scores.append(det[4])
            correct.append(is_tp)
    tp = np.cumsum(np.array(correct, dtype=np.float64)[np.argsort(-np.array(scores), kind="stable")])
    recall = tp / sum(len(np.asarray(boxes).reshape(-1, 4)) for boxes in boxes_true)
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0.0) * envelope))


class TestDetect(PVITestCase):
    """Detection function with the trained model."""

    def detect(self, image: np.ndarray, conf: float) -> np.ndarray:
        detections = self.params["detect_fn"](self.params["model"], image.copy(), conf=conf)
        if hasattr(detections, "cpu"):
            detections = detections.cpu().numpy()
        detections = np.asarray(detections, dtype=np.float64)
        self.assertEqual(
            detections.ndim == 2 and detections.shape[1], 5, msg="detect must return an array of shape (N, 5)"
        )
        return detections

    def test_model(self):
        names = getattr(self.params["model"], "names", None)
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        self.assertEqual(
            list(names or []), list(CLASSES), msg="The model must be trained to detect the single class strawberry"
        )

    def test_format(self):
        images, _ = load_valid()
        for image in (images[0], images[1][100:500, 300:1000]):
            height, width = image.shape[:2]
            detections = self.detect(image, conf=0.25)
            self.assertGreater(len(detections), 0, msg="No strawberries detected in a validation image")
            x1, y1, x2, y2, scores = detections.T
            self.assertTrue(
                np.all((x1 < x2) & (y1 < y2)), msg="Boxes must be (x1, y1, x2, y2) with x1 < x2 and y1 < y2"
            )
            self.assertTrue(
                np.all((x1 >= -1) & (y1 >= -1) & (x2 <= width + 1) & (y2 <= height + 1)) and x2.max() > 1,
                msg="Boxes must be in pixel coordinates of the input image",
            )
            self.assertTrue(np.all((scores >= 0.25) & (scores <= 1)), msg="Scores must be in the range conf to 1")

    def test_conf(self):
        images, _ = load_valid()
        low, high = self.detect(images[0], conf=0.05), self.detect(images[0], conf=0.6)
        self.assertGreater(len(low), len(high), msg="A lower conf threshold must return more detections")
        self.assertTrue(np.all(high[:, 4] >= 0.6), msg="Detections with a score lower than conf must be omitted")


class TestAccuracy(PVITestCase):
    """Accuracy of the trained model on the validation images."""

    min_ap = 0.80
    hint = "Is the image converted from RGB to BGR before model.predict?"

    def test_detect(self):
        images, boxes_true = load_valid()
        detections = [
            np.asarray(self.params["detect_fn"](self.params["model"], image.copy(), conf=0.01), dtype=np.float64)
            for image in images
        ]
        ap = average_precision(detections, list(boxes_true), iou_threshold=0.5)
        print(f"Validation AP50 of detect: {ap:.3f}")
        self.assertGreaterEqual(
            ap,
            self.min_ap,
            msg=f"Low validation AP50 {ap:.3f} of the detections returned by detect, at least {self.min_ap} is required. "
            f"{self.hint}",
        )

    def test_metrics(self):
        metrics = self.params["metrics"]
        num_boxes = int(np.sum(getattr(metrics, "nt_per_class", [0])))
        self.assertEqual(
            num_boxes,
            NUM_BOXES["valid"],
            msg=f"metrics must be the result of model.val() on the validation images ({NUM_BOXES['valid']} "
            f"strawberries), got {num_boxes}",
        )
        map50 = float(metrics.box.map50)
        print(f"Validation mAP50 of model.val(): {map50:.3f}")
        self.assertGreaterEqual(
            map50, self.min_ap, msg=f"Low validation mAP50 {map50:.3f}, at least {self.min_ap} is required"
        )


def curves(conf_max_f1: float, p_max: float, r_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Made-up precision and recall at thresholds 0, 0.001, ..., 1: precision grows and recall falls with the threshold,
    the highest F1 is at the threshold conf_max_f1.
    """
    confs = np.linspace(0, 1, 1001)
    shift = np.abs(confs - conf_max_f1)
    precision = np.clip(np.where(confs < conf_max_f1, p_max - shift, p_max + 0.2 * shift), 0, 1)
    recall = np.clip(np.where(confs < conf_max_f1, r_max + 0.2 * shift, r_max - shift), 0, 1)
    return confs, precision, recall


# Made-up cases: (thresholds, precision, recall, threshold conf, F1 at the threshold)
THRESHOLD_CASES = {
    "highest F1 at 0.4": curves(0.4, 0.9, 0.8) + (0.4, 2 * 0.9 * 0.8 / 1.7),
    "highest F1 at 0.75": curves(0.75, 0.95, 0.6) + (0.75, 2 * 0.95 * 0.6 / 1.55),
    "precision and recall 0 at some thresholds": (
        np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
        np.array([0.5, 0.8, 0.0, 0.0, 1.0]),
        np.array([1.0, 0.6, 0.0, 0.0, 0.0]),
        0.25,
        2 * 0.8 * 0.6 / 1.4,
    ),
}


class TestBestThreshold(PVITestCase):
    """Bonus: the threshold conf with the highest F1 score."""

    def best_threshold(self, confs: np.ndarray, precision: np.ndarray, recall: np.ndarray) -> tuple[float, float]:
        result = self.params["threshold_fn"](confs.copy(), precision.copy(), recall.copy())
        self.assertEqual(len(result), 2, msg="best_threshold must return a pair (conf, f1)")
        return tuple(float(v) for v in result)

    def test_threshold(self):
        for name, (confs, precision, recall, expected_conf, expected_f1) in THRESHOLD_CASES.items():
            conf, f1 = self.best_threshold(confs, precision, recall)
            self.assertAlmostEqual(
                f1, expected_f1, delta=1e-6, msg=f"Case '{name}': expected the highest F1 {expected_f1:.4f}, got {f1:.4f}"
            )
            self.assertAlmostEqual(
                conf, expected_conf, delta=1e-6, msg=f"Case '{name}': expected conf {expected_conf}, got {conf}"
            )

    def test_validation(self):
        box = self.params["metrics"].box
        conf, f1 = self.best_threshold(np.asarray(box.px), np.asarray(box.p_curve[0]), np.asarray(box.r_curve[0]))
        print(f"Validation: conf {conf:.3f}, F1 {f1:.3f}")
        best = int(np.argmax(box.f1_curve[0]))
        self.assertAlmostEqual(
            f1, float(box.f1_curve[0][best]), delta=1e-6, msg="F1 does not match the highest F1 of model.val()"
        )
        self.assertAlmostEqual(conf, float(box.px[best]), delta=1e-6, msg="conf does not match the F1 curve of model.val()")


SUNFLOWERS_NUM_BOXES = 69  # annotated sunflowers in data/sunflowers{1-4}.txt


class TestSunflowers(PVITestCase):
    """Bonus: the sunflower detector evaluated on the images of the assignment sunflowers."""

    min_ap = 0.80

    def test_model(self):
        names = getattr(self.params["sunflower_model"], "names", {})
        self.assertEqual(
            len(names),
            1,
            msg=f"The sunflower model must detect a single class, got {names}. Train it with single_cls=True.",
        )

    def test_metrics(self):
        metrics = self.params["sunflower_metrics"]
        num_boxes = int(np.sum(getattr(metrics, "nt_per_class", [0])))
        self.assertEqual(
            num_boxes,
            SUNFLOWERS_NUM_BOXES,
            msg=f"sunflower_metrics must be the result of model.val() on the images data/sunflowers{{1-4}}.jpg "
            f"({SUNFLOWERS_NUM_BOXES} sunflowers), got {num_boxes}",
        )
        map50 = float(metrics.box.map50)
        print(f"mAP50 on the sunflowers images: {map50:.3f}")
        self.assertGreaterEqual(
            map50, self.min_ap, msg=f"Low mAP50 {map50:.3f} on the sunflowers images, at least {self.min_ap} is required"
        )
