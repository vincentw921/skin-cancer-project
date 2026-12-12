import json
import os
from pathlib import Path
import runpy
import shutil
import tempfile
import unittest
from unittest import mock


class StudyQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.job = Path(self.temp.name)
        self.predecessor = self.job / "previous"
        self.predecessor.mkdir()
        (self.job / "launch.json").write_text(json.dumps({"predecessor": str(self.predecessor)}))
        shutil.copy2(Path(__file__).resolve().parents[1] / "scripts/study_queue.py", self.job / "training_queue.py")
        self.functions = runpy.run_path(str(self.job / "training_queue.py"))

    def set_status(self, state, pid=None):
        (self.predecessor / "status.json").write_text(json.dumps({"state": state, "queue_pid": pid}))

    def test_dependency_completion_stop_and_dead_process(self):
        wait = self.functions["wait_for_predecessor"]
        for state in ("completed", "completed_with_failures"):
            self.set_status(state)
            wait()
        for state, pid in (("stopped", None), ("failed", None), ("running", 999999999)):
            self.set_status(state, pid)
            with self.assertRaises(RuntimeError):
                wait()

    def test_waits_for_correct_queue_before_continuing(self):
        self.set_status("running", os.getpid())
        wait = self.functions["wait_for_predecessor"]
        arguments = str(self.predecessor / "training_queue.py").encode() + b"\0"
        with mock.patch.object(Path, "read_bytes", return_value=arguments), \
             mock.patch.object(wait.__globals__["time"], "sleep", side_effect=lambda _: self.set_status("completed")) as sleep:
            wait()
        sleep.assert_called_once_with(60)
        self.assertEqual(json.loads((self.job / "status.json").read_text())["state"], "waiting_for_predecessor")

    def test_cancel_terminates_child_process_group(self):
        stop = self.functions["stop"]
        child = mock.Mock(pid=123, poll=mock.Mock(return_value=None))
        with mock.patch.dict(stop.__globals__, {"child": child}), \
             mock.patch.object(stop.__globals__["os"], "killpg") as kill, \
             self.assertRaises(SystemExit):
            stop(15, None)
        kill.assert_called_once_with(123, 15)
        self.assertTrue((self.job / "CANCELLED.json").exists())
        self.assertEqual(json.loads((self.job / "status.json").read_text())["state"], "stopped")

    def test_report_distinguishes_backbones(self):
        import csv
        runs = [{"model_ckpt": family, "display_method": "ConvPass", "dataset": "brain", "label": "BRISC2025",
                 "output_dir": str(self.job / family), "studies": ["backbone_comparison"],
                 "train_fraction": 1., "selectors": ["accuracy", "macro_f1"], "status": "not_started"}
                for family in ("deit", "swinv2", "ibot")]
        self.functions["report"]({"runs": runs})
        with (self.job / "comparison.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertEqual({row["backbone"] for row in rows}, {"deit", "swinv2", "ibot"})


if __name__ == "__main__":
    unittest.main()
