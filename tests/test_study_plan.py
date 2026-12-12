import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("study_plan", ROOT / "scripts/prepare_comparison_study.py")
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


class StudyPlanTests(unittest.TestCase):
    def test_coverage_deduplication_and_pairing(self):
        manifest = plan.make_manifest(Path("/tmp/prepared-study"))
        runs = manifest["runs"]
        self.assertEqual(len(runs), 92)
        self.assertEqual(len({r["output_dir"] for r in runs}), 92)
        cross = [r for r in runs if "cross_dataset" in r["studies"]]
        low = [r for r in runs if "low_data" in r["studies"]]
        self.assertEqual(len(cross), 20)
        self.assertEqual(len(low), 80)
        self.assertEqual(len([r for r in runs if len(r["studies"]) == 2]), 8)
        self.assertEqual({r["dataset"] for r in cross}, set(plan.DATASETS))
        self.assertEqual({r["dataset"] for r in low}, set(plan.LOW_DATA))
        for dataset in plan.LOW_DATA:
            for fraction in (.1, .25, .5, 1.):
                cell = [r for r in low if r["dataset"] == dataset and r["train_fraction"] == fraction]
                self.assertEqual(len(cell), 4)
                self.assertEqual(len({r["epochs"] for r in cell}), 1)
                self.assertEqual(len({r["image_size"] for r in cell}), 1)
                for run in cell:
                    self.assertIn("--record-training-subset", run["command"])
        for run in runs:
            self.assertEqual(run["seeds"], list(range(5)))
            self.assertEqual(run["model_ckpt"], plan.BACKBONE)
            self.assertEqual(run["selectors"], ["auroc"] if run["dataset"] == "chestmnist" else ["accuracy", "macro_f1"])
            args = plan.avg.parse_args(run["command"][2:])
            worker = plan.avg.parse_args(plan.avg.worker_command(args, 4, 3)[2:])
            self.assertEqual(plan.avg.model_kwargs(worker), run["model_settings"])
            self.assertEqual(worker.train_fraction, run["train_fraction"])
            if worker.lora_rank:
                self.assertEqual(worker.lora_rank, 16)
                self.assertEqual(worker.lora_lr, .001)


if __name__ == "__main__":
    unittest.main()
