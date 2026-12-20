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

    def test_finished_gesture_resumes_movement_during_a_long_reply(self):
        from queue import Queue
        from threading import Event
        from types import SimpleNamespace
        from avatars.base_avatar import BaseAvatar

        for speaking in (False, True):
            with self.subTest(speaking=speaking):
                avatar = BaseAvatar.__new__(BaseAvatar)
                avatar.batch_size = 4
                avatar.expression_banks = {
                    name: ([None] * 6, [], []) for name in ("neutral", "wave", "talk")
                }
                avatar.motion_settings = {
                    "wave": {"playback": "once", "complete_before_switch": True}
                }
                avatar.current_expression = "wave"
                avatar.expr_expire_at = 0
                avatar._expr_pending = True
                avatar._expr_duration = 60
                avatar.custom_index = {}
                avatar.asr = SimpleNamespace(feat_queue=Queue(), output_queue=Queue())
                avatar.inference_batch = lambda *args, **kwargs: [None] * 4
                for _ in range(4):
                    avatar.asr.feat_queue.put([])
                    for _ in range(8):
                        avatar.asr.output_queue.put(SimpleNamespace(type=0 if speaking else 1))
                quit_event = Event()
                rendered = []

                class Output:
                    def put(self, frame):
                        rendered.append(frame[2][0])
                        if len(rendered) == 16:
                            quit_event.set()

                avatar.res_frame_queue = Output()
                avatar.inference(quit_event)
                self.assertEqual(rendered[:8], ["wave"] * 8)
                self.assertEqual(rendered[8:], ["talk" if speaking else "neutral"] * 8)


if __name__ == "__main__":
    unittest.main()
