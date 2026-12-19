import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.motion import can_switch_motion, frame_index


class MotionPlaybackTests(unittest.TestCase):
    def test_continuous_video_does_not_reverse_its_hand_motion(self):
        self.assertEqual([frame_index(3, i, "forward") for i in range(7)], [0, 1, 2, 0, 1, 2, 0])

    def test_legacy_banks_keep_their_existing_playback(self):
        self.assertEqual([frame_index(3, i) for i in range(7)], [0, 1, 2, 2, 1, 0, 0])

    def test_one_shot_holds_rest_pose_instead_of_repeating_the_gesture(self):
        self.assertEqual([frame_index(3, i, "once") for i in range(6)], [0, 1, 2, 2, 2, 2])

    def test_raised_hand_finishes_before_bank_change_even_for_partial_batch(self):
        settings = {"playback": "forward", "complete_before_switch": True}
        self.assertFalse(can_switch_motion(126, 60, 4, settings))
        self.assertFalse(can_switch_motion(126, 124, 4, settings))
        self.assertTrue(can_switch_motion(126, 128, 4, settings))
        self.assertFalse(can_switch_motion(126, 132, 4, settings))

    def test_one_shot_can_switch_at_any_time_after_returning_to_rest(self):
        settings = {"playback": "once", "complete_before_switch": True}
        self.assertFalse(can_switch_motion(126, 124, 4, settings))
        self.assertTrue(can_switch_motion(126, 128, 4, settings))
        self.assertTrue(can_switch_motion(126, 140, 4, settings))


if __name__ == "__main__":
    unittest.main()
