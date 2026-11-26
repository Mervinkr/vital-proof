import unittest
from types import SimpleNamespace

import numpy as np

from vitalproof import Replay, decide
from vitalproof_benchmark import classify, select_threshold


class ReplayTests(unittest.TestCase):
    def test_sensor_permission_and_no_future_samples(self):
        samples = np.arange(800).reshape(400, 2)
        stream = Replay(SimpleNamespace(fs=10, sig_len=400, sig_name=["II", "PLETH"],
                                        p_signal=samples), 20)
        with self.assertRaises(PermissionError):
            stream.window("ppg")
        self.assertFalse(stream.request("abp"))
        self.assertTrue(stream.request("ppg"))
        np.testing.assert_array_equal(stream.window("ppg"), samples[80:200, 1])

    def test_budget_and_alert_preservation_with_conflict_or_bad_input(self):
        model = SimpleNamespace(probability=lambda channels, selected: 0.80)
        primary = np.array([1, 1, 0, 60, 0, 0, 0, 0, 0])
        for secondary in ([1, 1, 0, 120, 0, 0, 0, 0, 0], [0] * 9):
            with self.subTest(secondary=secondary):
                values = {"ecg": primary, "ppg": np.array(secondary), "abp": primary}
                result = decide(model, {}, values, values.__getitem__, "fixed", 12, 0.5)
                self.assertEqual(result["status"], "abstain")
                self.assertTrue(result["original_alarm_visible"])
                self.assertEqual(result["channel_seconds"], 12)
                self.assertEqual([event["request"] for event in result["trace"]], ["ppg"])

    def test_no_read_when_channel_is_missing(self):
        read_order = []
        model = SimpleNamespace(probability=lambda channels, selected: 0.9)

        def measure(name):
            read_order.append(name)
            return np.array([1, 1, 0, 60, 0, 0, 0, 0, 0])

        result = decide(model, {}, {"ecg"}, measure, "fixed", 12, 0.5)
        self.assertEqual(read_order, ["ecg"])
        self.assertTrue(result["original_alarm_visible"])

    def test_training_threshold_keeps_ties_and_blocks_unusable_evidence(self):
        dev = [{"label": 1, "review_evidence": True, "score": index / 20}
               for index in range(20)]
        threshold = select_threshold(dev)
        self.assertEqual(threshold, 0.05)
        self.assertEqual(sum(classify(row, threshold)["status"] == "review" for row in dev), 1)
        result = classify({"review_evidence": False, "score": 0}, threshold)
        self.assertEqual(result["status"], "keep")
        self.assertTrue(result["original_alarm_visible"])


if __name__ == "__main__":
    unittest.main()
