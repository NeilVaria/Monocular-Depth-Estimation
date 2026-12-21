"""Small CPU checks. No KITTI download or pretrained weights required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from depth_kd.data import eigen, ensemble, kitti
from depth_kd.fusion import FusionNet
from depth_kd.students import STUDENTS, build_student
from scripts.data.build_teacher_h5 import pack_teacher_h5
from scripts.fusion.calibrate import compute_scales_shifts


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for module in (kitti, ensemble, eigen):
            self.enterContext(patch.object(module, "SPLITS_DIR", self.root))
        (self.root / "split").mkdir()
        for name in ("train", "test"):
            (self.root / "split" / f"{name}_files.txt").write_text("date/drive 1 r\n")
        self.frame = Path("date/drive/image_03/data/0000000001.jpg")
        (self.root / self.frame).parent.mkdir(parents=True)
        Image.new("RGB", (16, 8)).save(self.root / self.frame)

    def test_teacher_receives_original_image(self):
        sample = kitti.KittiEigenDataset(self.root, "split", transform=lambda x: x)[0]
        self.assertEqual(sample["image"].size, (16, 8))
        self.assertNotIn("depth", sample)
        self.assertEqual(Path(sample["filename"]), self.frame)

    def test_packed_targets(self):
        for name, data in [
            ("depth", torch.ones(8, 16)),
            ("features", {"layer_0": torch.ones(8, 2, 3)}),
        ]:
            path = self.root / name / self.frame.with_suffix(".pt")
            path.parent.mkdir(parents=True)
            torch.save(data, path)
        archive = self.root / "teacher.h5"
        pack_teacher_h5(self.root, self.root, "split", archive)
        sample = kitti.KittiEigenDataset(self.root, "split", depth_h5=archive, feature_h5=archive)[
            0
        ]
        self.assertEqual(sample["depth"].shape, (1, 8, 16))
        self.assertEqual(sample["features"]["layer_0"].shape, (8, 2, 3))

    def test_fusion_respects_camera_and_teacher_order(self):
        gt = self.root / "ground_truths/image_03/drive/0000000001.png"
        gt.parent.mkdir(parents=True)
        Image.fromarray(np.full((8, 16), 512, dtype=np.uint16)).save(gt)
        dirs = [self.root / name for name in ("zoe", "pro", "anything")]
        for i, directory in enumerate(dirs):
            pt = directory / "depth" / self.frame.with_suffix(".pt")
            pt.parent.mkdir(parents=True)
            torch.save(torch.full((8, 16), float(i + 1)), pt)
        sample = ensemble.KittiEnsembleDataset(self.root, "split", dirs)[0]
        self.assertEqual(sample["gt"][0, 0].item(), 2)
        self.assertEqual(sample["teachers"][:, 0, 0].tolist(), [1, 2, 3])

    def test_benchmark_needs_only_rgb(self):
        sample = eigen.KittiEigenTestDataset(self.root, "split", load_depth=False)[0]
        self.assertEqual(sample["image"].shape, (3, 364, 1242))


class ModelTests(unittest.TestCase):
    def test_calibration_and_fusion(self):
        gt = torch.arange(1.0, 17.0).reshape(4, 4)
        teachers = torch.stack([gt, gt * 2, gt + 1])
        teachers[1, 0, 0] = torch.nan
        sample = {"teachers": teachers, "mask": gt > 0, "gt": gt}
        a, b = compute_scales_shifts([sample], 1, 0)
        torch.testing.assert_close(a, torch.tensor([1.0, 0.5, 1.0]))
        torch.testing.assert_close(b, torch.tensor([0.0, 0.0, -1.0]))
        for count in (2, 3):
            x = torch.rand(1, count, 8, 16)
            self.assertEqual(FusionNet(count)(x, x).shape, (1, 8, 16))

    @torch.no_grad()
    def test_student_output_shapes(self):
        for name in STUDENTS:
            with self.subTest(model=name):
                model = build_student(name).eval()
                prediction, features = model(torch.rand(1, 3, 64, 128), return_feats=True)
                self.assertEqual(prediction.shape, (1, 1, 64, 128))
                for i in range(1, 5):
                    self.assertEqual(features[f"layer{i}"].shape[1], 8)


if __name__ == "__main__":
    unittest.main()
