import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from classifier import build_model, choose_device, load, main, make_optimizer
from images import demo, split_data
from sample_corpus import export


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.run = self.root / "run"
        self.fit = ["train", "--data", str(self.data), "--output", str(self.run)]

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            main([*args, "--device", "cpu"])
        return output.getvalue()

    def test_end_to_end_and_resume(self):
        demo(self.data)
        self.cli(*self.fit, "--epochs", "1", "--mixup", "0.2", "--ema", "0.5")
        best = ["--checkpoint", str(self.run / "best.pt")]
        metrics = json.loads(self.cli("evaluate", "--data", str(self.data), *best))
        self.assertEqual(metrics["samples"], 8)
        self.assertEqual(metrics["accuracy"], 1.0)
        pred = json.loads(self.cli("predict", str(self.data / "blue/0.png"), *best))
        self.assertEqual(pred["prediction"], "blue")
        self.cli(*self.fit, "--resume", "--epochs", "2")
        state = load(self.run / "last.pt")
        self.assertEqual(state["epoch"], 2)
        self.assertEqual(state["ema"]["n_averaged"].item(), 16)
        with (
            self.assertRaisesRegex(SystemExit, "2"),
            patch("sys.stderr", io.StringIO()),
        ):
            self.cli(*self.fit)
        (self.data / "red/0.png").rename(self.data / "red/renamed.png")
        with patch("sys.stderr", io.StringIO()) as err, self.assertRaises(SystemExit):
            self.cli(*self.fit, "--resume", "--epochs", "3")
        self.assertIn("split changed", err.getvalue())

    def test_partial_accumulation_group(self):
        demo(self.data)
        self.cli(*self.fit, "--epochs", "1", "--batch", "3", "--accumulate", "4")
        state = load(self.run / "last.pt")
        self.assertEqual(state["optimizer"]["state"][0]["step"].item(), 3)

    def test_class_order_and_split(self):
        demo(self.data)
        (self.data / "red").rename(self.data / "real")
        (self.data / "blue").rename(self.data / "ai")
        a = split_data(self.data, 42, 0.2)
        self.assertEqual(a[0], ["real", "ai"])
        self.assertTrue(
            all(path.parent.name == a[0][label] for path, label in a[1] + a[2])
        )
        self.assertFalse(set(a[1]) & set(a[2]))
        self.assertEqual(a, split_data(self.data, 42, 0.2))
        self.assertNotEqual(a[3], split_data(self.data, 43, 0.2)[3])

    def test_multiclass_and_external_evaluation(self):
        for split in ("train", "val", "test"):
            for name in ("a", "b", "c"):
                directory = self.data / split / name
                directory.mkdir(parents=True)
                Image.new("L", (37, 52), ord(name)).save(directory / "img.png")
        self.cli(
            *self.fit,
            "--batch",
            "1",
            "--epochs",
            "1",
            "--model",
            "mobile",
            "--size",
            "32",
        )
        result = json.loads(
            self.cli(
                "evaluate",
                "--held-out",
                str(self.data / "test"),
                "--checkpoint",
                str(self.run / "best.pt"),
            )
        )
        self.assertEqual(set(result["recall"]), {"a", "b", "c"})
        (self.data / "val/c").rename(self.data / "val/d")
        with self.assertRaisesRegex(ValueError, "Expected classes"):
            split_data(self.data, 42, 0.2)

    def test_bounded_corpus_sample(self):
        rows = [
            {
                "label": n,
                "label_text": ("real", "ai")[n],
                "image": Image.new("RGB", (32, 32)),
                "source_dataset": "fixture",
                "source_license": "test",
            }
            for n in [0, 0, 0, 1, 1]
        ]
        self.assertEqual(export(rows, self.data, 2, 5), {"real": 2, "ai": 2})
        self.assertEqual(len((self.data / "sources.jsonl").read_text().splitlines()), 4)
        with self.assertRaisesRegex(ValueError, "Partial"):
            export(rows, self.root / "partial", 2, 4)
        with self.assertRaises(FileExistsError):
            export(rows, self.data, 2, 5)

    def test_cpu_fallback_and_invalid_device(self):
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=False),
        ):
            self.assertEqual(choose_device("auto").type, "cpu")
            with self.assertRaisesRegex(ValueError, "unavailable"):
                choose_device("cuda:1")

    def test_freeze_and_learning_rates(self):
        model = build_model("mobile", 2)
        cfg = {"pretrained": True, "freeze": False, "lr": 0.001}
        optimizer = make_optimizer(model, cfg)
        self.assertEqual([g["lr"] for g in optimizer.param_groups], [0.0001, 0.001])
        make_optimizer(model, dict(cfg, freeze=True))
        trainable = {p for p in model.parameters() if p.requires_grad}
        self.assertEqual(trainable, set(model.get_classifier().parameters()))


if __name__ == "__main__":
    unittest.main()
