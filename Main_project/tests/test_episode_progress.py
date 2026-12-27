"""Bölümün bitişi ve başarısızlık nedeni: gerçek simülasyonda, bilerek bozulmuş scripted bölümlerle."""

import unittest

import numpy as np

from mahut_kol.commands import Command
from mahut_kol.envs.episode_progress import NEAR_OBJECT_M, RETREAT_HOLD_STEPS
from mahut_kol.envs.scripted_policy import FINGER_CLOSE, FINGER_RELEASE, MultiShapeScriptedPolicy
from mahut_kol.recording.session import make_env, run_episode


class TestEpisodeProgress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = make_env(600, obs_mode="state_dict")
        cls.task = cls.env.unwrapped

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def _play(self, change_action=lambda policy, step, action: action, after_plan=lambda: None):
        """Scripted bölümü oynatır; `change_action` eylemi, `after_plan` plan kurulduktan sonra sahneyi bozar."""
        cmd = Command("red_cube", "green_cylinder", "RIGHT")
        obs, _ = self.env.reset(seed=1, options=cmd.to_reset_options(2))
        policy = MultiShapeScriptedPolicy(self.task)
        policy.reset(self.task.agent.robot.get_qpos()[0].cpu().numpy())
        self.assertIsNone(policy.plan_error)
        after_plan()
        res = run_episode(
            self.env, obs,
            act_fn=lambda qpos: change_action(policy, policy.i, policy.act(qpos)),
            frame_fn=lambda _obs, action: {"action": action},
            max_steps=len(policy),
        )
        return policy, res

    def test_recording_continues_until_the_gripper_has_retreated(self):
        policy, res = self._play()
        self.assertTrue(res.success)
        self.assertEqual(res.progress.failure_reason(), "success")
        self.assertTrue(all(res.progress.stages().values()), res.progress.stages())
        self.assertEqual(len(res.frames), res.steps)
        # Başarı bırakma aşamasında görülür; geri çekilmenin tamamı ve kısa bir bekleme de kaydedilir
        self.assertLessEqual(res.success_step, policy.phase_end("release"))
        self.assertGreaterEqual(res.steps, policy.phase_end("retreat"))
        self.assertGreater(res.progress.gripper_distance(), NEAR_OBJECT_M)
        # Kıskaç uzaklaşınca bölüm biter: planın uzun beklemesi kayda girmez
        self.assertLess(res.steps, policy.phase_end("retreat") + RETREAT_HOLD_STEPS)

    def test_object_knocked_over_after_success_is_a_failure(self):
        def knock(policy, step, action):
            if step == policy.phase_end("release") + 5:
                from mani_skill.utils.structs.pose import Pose

                pose = self.task.get_manipulated_object().pose
                self.task.get_manipulated_object().set_pose(Pose.create_from_pq(pose.p + 0.05, pose.q))
            return action

        _, res = self._play(knock)
        self.assertIsNotNone(res.success_step)
        self.assertFalse(res.success)
        self.assertEqual(res.progress.failure_reason(), "disturbed_after_success")
        self.assertTrue(res.progress.stages()["placed"])
        self.assertFalse(res.progress.stages()["success"])

    def test_arm_that_never_moves_did_not_reach(self):
        rest = self.task.agent.robot.get_qpos()  # duruş her bölümde aynı
        _, res = self._play(lambda policy, step, action: np.r_[rest[0, : policy.arm_dof].numpy(), FINGER_RELEASE])
        self.assertEqual(res.progress.failure_reason(), "not_reached")
        self.assertFalse(any(res.progress.stages().values()), res.progress.stages())

    def test_gripper_that_never_closes_failed_to_grasp(self):
        _, res = self._play(lambda policy, step, action: np.r_[action[:-1], FINGER_RELEASE])
        self.assertEqual(res.progress.failure_reason(), "grasp_failed")
        self.assertTrue(res.progress.stages()["reached"])
        self.assertFalse(res.progress.stages()["lifted"])

    def test_gripper_opened_while_carrying_dropped_the_object(self):
        def drop(policy, step, action):
            return action if step < policy.phase_end("lift") else np.r_[action[:-1], FINGER_RELEASE]

        _, res = self._play(drop)
        self.assertEqual(res.progress.failure_reason(), "dropped_in_transport")
        self.assertTrue(res.progress.stages()["lifted"])

    def test_gripper_that_never_opens_did_not_release(self):
        def hold(policy, step, action):
            return action if step < policy.phase_end("close") else np.r_[action[:-1], FINGER_CLOSE]

        _, res = self._play(hold)
        self.assertEqual(res.progress.failure_reason(), "not_released")

    def test_object_put_on_the_wrong_side_is_a_placement_miss(self):
        def ask_for_the_other_side():
            self.task.current_relation = "LEFT"

        _, res = self._play(after_plan=ask_for_the_other_side)
        self.assertEqual(res.progress.failure_reason(), "placement_miss")
        self.assertFalse(res.progress.stages()["at_target"])


if __name__ == "__main__":
    unittest.main()
