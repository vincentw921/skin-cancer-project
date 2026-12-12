from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_backbone_study as plan


class BackboneStudyPlanTests(unittest.TestCase):
    def test_full_matrix_and_explicit_defaults(self):
        manifest = plan.make_manifest(Path("/tmp/backbone-study"), list(plan.DATASETS))
        self.assertEqual(len(manifest["runs"]), 60)
        self.assertEqual(len({r["output_dir"] for r in manifest["runs"]}), 60)
        for run in manifest["runs"]:
            args = plan.avg.parse_args(run["command"][2:])
            self.assertEqual(args.image_size, 256 if args.model == "swinv2" else 224)
            self.assertEqual(args.seeds, [0, 1, 2, 3, 4])
            self.assertEqual(args.adapter_lr, .001)
            self.assertEqual(args.head_lr, .0001)
            self.assertEqual(plan.avg.model_kwargs(args), run["model_settings"])
            self.assertEqual(run["selectors"], ["auroc"] if run["dataset"] == "chestmnist" else ["accuracy", "macro_f1"])
        for dataset in plan.DATASETS:
            self.assertEqual(len([r for r in manifest["runs"] if r["dataset"] == dataset]), 6)

    def test_ham_only_scope(self):
        manifest = plan.make_manifest(Path("/tmp/backbone-study"), ["skin_cancer"])
        self.assertEqual(len(manifest["runs"]), 6)
        self.assertTrue(all(r["label"] == "HAM10000" and r["epochs"] == 100 for r in manifest["runs"]))


if __name__ == "__main__":
    unittest.main()
