import copy
import functools
import sys
import zipfile

import cv2 as cv
import numpy as np
import torch

from tests import PVITestCase

CLASSES = ("adults", "children")
NUM_SAMPLES = {"train": 340, "valid": 60}


@functools.cache
def load_split(split: str) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """RGB images and labels of a split of the dataset, read directly from the zip file."""
    images, labels = [], []
    with zipfile.ZipFile(PVITestCase.rpath("data/children_vs_adults.zip")) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if len(parts) != 4 or parts[1] != split or not parts[3].lower().endswith(".jpg"):
                continue
            bgr = cv.imdecode(np.frombuffer(z.read(name), dtype=np.uint8), cv.IMREAD_COLOR)
            images.append(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
            labels.append(CLASSES.index(parts[2]))
    return tuple(images), np.array(labels)


class ProbeModel(torch.nn.Module):
    """Linear model recording the mode and the gradient mode of its forward passes."""

    def __init__(self, num_features: int = 4, num_classes: int = 2):
        super().__init__()
        self.linear = torch.nn.Linear(num_features, num_classes)
        with torch.no_grad():
            generator = torch.Generator().manual_seed(0)
            self.linear.weight.copy_(torch.randn(num_classes, num_features, generator=generator))
            self.linear.bias.copy_(torch.randn(num_classes, generator=generator))
        self.calls = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.append({"training": self.training, "grad": torch.is_grad_enabled(), "batch": len(x)})
        return self.linear(x)


class ChildrenTestCase(PVITestCase):
    # The batches of the dummy loader have 4, 4 and 2 samples, the mean of the batch means is not the mean over samples
    num_dummy_samples = 10
    dummy_batch_size = 4

    def check_no_libraries(self) -> None:
        imported = sorted(m for m in ("tensorflow", "keras", "jax", "sklearn") if m in sys.modules)
        self.assertEqual(imported, [], msg=f"Libraries {imported} are not allowed, use PyTorch only")

    def dummy_loader(self) -> torch.utils.data.DataLoader:
        generator = torch.Generator().manual_seed(1)
        inputs = torch.randn(self.num_dummy_samples, 4, generator=generator)
        labels = torch.tensor([0, 1, 1, 0, 1, 0, 0, 1, 1, 0])
        dataset = torch.utils.data.TensorDataset(inputs, labels)
        return torch.utils.data.DataLoader(dataset, batch_size=self.dummy_batch_size, shuffle=False)

    def model(self) -> torch.nn.Module:
        model = self.params["model"]
        self.assertIsInstance(model, torch.nn.Module, msg="model must be a torch.nn.Module")
        return model

    def predict(self, images: list[np.ndarray]) -> np.ndarray:
        model = self.model()
        device = next(model.parameters()).device
        with torch.no_grad():
            probs = self.params["predict_fn"](model, [image.copy() for image in images], device)
        if isinstance(probs, torch.Tensor):
            probs = probs.detach().cpu().numpy()
        probs = np.asarray(probs, dtype=np.float64)
        self.assertEqual(
            probs.shape, (len(images), len(CLASSES)), msg="predict must return probabilities of shape (N, 2)"
        )
        self.assertTrue(
            np.isfinite(probs).all() and (probs >= 0).all() and np.allclose(probs.sum(axis=1), 1, atol=1e-4),
            msg="predict must return probabilities (non-negative, summing to 1 in each row). Did you apply softmax?",
        )
        return probs


class TestDataset(ChildrenTestCase):
    """The training and validation datasets of the notebook."""

    def test_dataset(self):
        for split in ("train", "valid"):
            dataset = self.params[f"{split}_dataset"]
            num = len(CLASSES) * NUM_SAMPLES[split]
            self.assertEqual(
                len(dataset), num, msg=f"{split}_dataset must contain all {num} images of the {split} split"
            )
            image, label = dataset[0]
            self.assertIsInstance(image, torch.Tensor, msg=f"Images of {split}_dataset must be tensors")
            self.assertTrue(
                image.ndim == 3 and image.shape[0] == 3 and image.is_floating_point(),
                msg=f"Images of {split}_dataset must be float tensors of shape (3, H, W), got {image.dtype} "
                f"{tuple(image.shape)}",
            )
            labels = getattr(dataset, "targets", None)
            if labels is None:
                labels = [int(dataset[i][1]) for i in range(len(dataset))]
            counts = np.bincount(np.asarray(labels), minlength=len(CLASSES))
            self.assertEqual(
                counts.tolist(),
                [NUM_SAMPLES[split]] * len(CLASSES),
                msg=f"{split}_dataset must contain {NUM_SAMPLES[split]} images of each class",
            )
            if hasattr(dataset, "classes"):
                self.assertEqual(
                    tuple(dataset.classes), CLASSES, msg=f"Classes must be {CLASSES} (label 0 adults, label 1 children)"
                )

    def test_valid_deterministic(self):
        dataset = self.params["valid_dataset"]
        for i in (0, len(dataset) - 1):
            self.assertTrue(
                torch.equal(dataset[i][0], dataset[i][0]),
                msg="valid_dataset returns different images for the same index. Do not use random augmentation for "
                "validation.",
            )


class TestModel(ChildrenTestCase):
    """The model outputs the scores of the two classes."""

    def test_output(self):
        model = self.model()
        image, _ = self.params["valid_dataset"][0]
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                scores = model(torch.stack([image, image]).to(device))
        finally:
            model.train(was_training)
        self.assertEqual(
            tuple(scores.shape), (2, len(CLASSES)), msg=f"The model must output {len(CLASSES)} scores per image"
        )


class TestEvaluate(ChildrenTestCase):
    """The evaluation function on a dummy model and data."""

    def evaluate(self, model: torch.nn.Module) -> tuple[float, float]:
        result = self.params["evaluate_fn"](
            model, self.dummy_loader(), torch.nn.CrossEntropyLoss(), torch.device("cpu")
        )
        self.assertEqual(len(result), 2, msg="evaluate must return a pair (loss, accuracy)")
        loss, accuracy = result
        self.assertEqual(np.ndim(loss), 0, msg="loss must be a single number")
        self.assertEqual(np.ndim(accuracy), 0, msg="accuracy must be a single number")
        return float(loss), float(accuracy)

    def test_metrics(self):
        model = ProbeModel()
        inputs, labels = self.dummy_loader().dataset.tensors
        with torch.no_grad():
            scores = model.linear(inputs)
        expected_loss = torch.nn.functional.cross_entropy(scores, labels).item()
        expected_accuracy = (scores.argmax(dim=1) == labels).float().mean().item()
        loss, accuracy = self.evaluate(model)
        self.assertAlmostEqual(
            accuracy,
            expected_accuracy,
            places=6,
            msg=f"Expected accuracy {expected_accuracy}, got {accuracy}. Is it the fraction (0 to 1) of correctly "
            "classified samples?",
        )
        self.assertAlmostEqual(
            loss,
            expected_loss,
            places=5,
            msg=f"Expected loss {expected_loss:.6f}, got {loss:.6f}. Is it the mean over all samples? The last batch "
            "may be smaller than the others.",
        )

    def test_mode(self):
        model = ProbeModel()
        model.train()
        parameters = copy.deepcopy(model.state_dict())
        self.evaluate(model)
        self.assertEqual(
            sum(call["batch"] for call in model.calls), self.num_dummy_samples, msg="Evaluate all samples exactly once"
        )
        self.assertFalse(any(call["training"] for call in model.calls), msg="Switch the model to evaluation mode")
        self.assertFalse(
            any(call["grad"] for call in model.calls), msg="Disable gradient computation (torch.no_grad) in evaluate"
        )
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, parameters[name]), msg="evaluate must not change the model parameters")


class TestTrainEpoch(ChildrenTestCase):
    """One training epoch on a dummy model and data."""

    learning_rate = 0.5

    def train_epoch(self, model: torch.nn.Module) -> float:
        optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate)
        loss = self.params["train_fn"](
            model, self.dummy_loader(), torch.nn.CrossEntropyLoss(), optimizer, torch.device("cpu")
        )
        self.assertEqual(np.ndim(loss), 0, msg="train_epoch must return the loss as a single number")
        return float(loss)

    def expected(self) -> tuple[dict[str, torch.Tensor], float]:
        """Parameters after one epoch of gradient descent on the batches and the mean loss over samples."""
        model = ProbeModel()
        total_loss = 0.0
        for inputs, labels in self.dummy_loader():
            loss = torch.nn.functional.cross_entropy(model.linear(inputs), labels)
            model.zero_grad()
            loss.backward()
            with torch.no_grad():
                for param in model.parameters():
                    param -= self.learning_rate * param.grad
            total_loss += loss.item() * len(inputs)
        return model.state_dict(), total_loss / self.num_dummy_samples

    def test_update(self):
        model = ProbeModel()
        initial = copy.deepcopy(model.state_dict())
        self.train_epoch(model)
        expected, _ = self.expected()
        self.assertFalse(
            all(torch.equal(value, initial[name]) for name, value in model.state_dict().items()),
            msg="The parameters did not change. Did you call optimizer.step()?",
        )
        for name, value in model.state_dict().items():
            self.assertTrue(
                torch.allclose(value, expected[name], atol=1e-5),
                msg="The parameters differ from one step of the optimizer per batch. Did you reset the gradients "
                "(optimizer.zero_grad()) before each backward pass? Is the loss the mean over the batch?",
            )

    def test_loss(self):
        loss = self.train_epoch(ProbeModel())
        _, expected_loss = self.expected()
        self.assertAlmostEqual(
            loss,
            expected_loss,
            places=5,
            msg=f"Expected loss {expected_loss:.6f}, got {loss:.6f}. Is it the mean of the losses of the samples during "
            "the epoch? The last batch may be smaller than the others.",
        )

    def test_mode(self):
        model = ProbeModel()
        model.eval()
        self.train_epoch(model)
        self.assertEqual(
            sum(call["batch"] for call in model.calls), self.num_dummy_samples, msg="Train on all samples exactly once"
        )
        self.assertTrue(all(call["training"] for call in model.calls), msg="Switch the model to training mode")


class TestPredict(ChildrenTestCase):
    """The prediction function with the trained model."""

    def test_probabilities(self):
        images, _ = load_split("valid")
        probs = self.predict(list(images[:8]))
        # the prediction of an image must not depend on the other images of the batch (e.g. batch norm in train mode)
        for i in (0, 5):
            single = self.predict([images[i]])
            self.assertTrue(
                np.allclose(single[0], probs[i], atol=1e-3),
                msg="The prediction of an image depends on the other images in the batch. Is the model in evaluation "
                "mode?",
            )

    def test_image_size(self):
        images, _ = load_split("valid")
        resized = [
            cv.resize(images[0], (200, 150), interpolation=cv.INTER_AREA),
            cv.resize(images[1], (480, 640), interpolation=cv.INTER_LINEAR),
        ]
        self.predict(resized)


class TestAccuracy(ChildrenTestCase):
    """Accuracy of the trained model on the validation data."""

    min_accuracy = 0.80
    hint = "Does predict preprocess the images the same way as valid_dataset?"

    def test_accuracy(self):
        self.check_no_libraries()
        images, labels = load_split("valid")
        probs = self.predict(list(images))
        accuracy = float(np.mean(probs.argmax(axis=1) == labels))
        print(f"Validation accuracy {accuracy:.3f}")
        self.assertGreaterEqual(
            accuracy,
            self.min_accuracy,
            msg=f"Low validation accuracy {accuracy:.3f}, at least {self.min_accuracy} is required. {self.hint}",
        )


class TestAccuracyBonus(TestAccuracy):
    """Bonus for a high accuracy of the trained model on the validation data."""

    min_accuracy = 0.90
    hint = "The bonus points are not awarded (this does not affect the points for TestAccuracy)."


class RegionModel(torch.nn.Module):
    """The score of class 1 depends only on the mean of the input in a fixed region, the score of class 0 is zero."""

    region = (slice(24, 48), slice(56, 80))

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(8.0))
        self.bias = torch.nn.Parameter(torch.tensor(-4.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = self.scale * x[:, :, self.region[0], self.region[1]].mean(dim=(1, 2, 3)) + self.bias
        return torch.stack([torch.zeros_like(score), score], dim=1)


class TestOcclusion(ChildrenTestCase):
    """Occlusion sensitivity map on a dummy model, whose prediction depends only on a known region."""

    size = 96
    patch_size = 16
    stride = 8

    def occlusion_map(self, label: int) -> np.ndarray:
        model = RegionModel()
        with torch.no_grad():
            result = self.params["occlusion_fn"](
                model,
                torch.ones(3, self.size, self.size),
                label,
                torch.device("cpu"),
                patch_size=self.patch_size,
                stride=self.stride,
                fill=0.0,
            )
        if isinstance(result, torch.Tensor):
            result = result.detach().cpu().numpy()
        result = np.asarray(result, dtype=np.float64)
        self.assertEqual(result.shape, (self.size, self.size), msg="occlusion_map must return a map of shape (H, W)")
        self.assertTrue(np.isfinite(result).all(), msg="The map contains NaN or inf")
        return result

    def test_region(self):
        heatmap = self.occlusion_map(label=1)
        rows, cols = RegionModel.region
        # occluding the region decreases the probability of class 1
        inside = heatmap[rows, cols].mean()
        self.assertGreater(
            inside,
            0.1,
            msg=f"Mean value {inside:.3f} inside the important region, expected the drop of the probability",
        )
        # patches covering pixels far from the region do not change the prediction
        far = np.ones_like(heatmap, dtype=bool)
        far[
            rows.start - self.patch_size : rows.stop + self.patch_size,
            cols.start - self.patch_size : cols.stop + self.patch_size,
        ] = False
        self.assertLess(
            np.abs(heatmap[far]).max(),
            1e-4,
            msg="Nonzero values far from the important region. Is the map the drop of the probability of the class?",
        )
        y, x = np.unravel_index(heatmap.argmax(), heatmap.shape)
        self.assertTrue(
            rows.start - self.patch_size < y < rows.stop + self.patch_size
            and cols.start - self.patch_size < x < cols.stop + self.patch_size,
            msg="The maximum of the map is not near the important region. Are the rows and columns swapped?",
        )

    def test_label(self):
        heatmap_1 = self.occlusion_map(label=1)
        heatmap_0 = self.occlusion_map(label=0)
        # the probabilities of the two classes sum to one, so their drops are opposite
        self.assertTrue(
            np.allclose(heatmap_0, -heatmap_1, atol=1e-4),
            msg="The map of class 0 must be the opposite of the map of class 1. Is the probability of the given label "
            "used?",
        )
