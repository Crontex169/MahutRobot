"""
Aşama 4-7 uçtan uca: scripted politika, kayıt betiği (sahte cihazla), üretici, doğrulayıcı,
sabit sahne (object_poses) ve değerlendirmedeki dil varyantları.
"""

import builtins
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from synthetic_arm import write_arm

import mahut_kol.envs  # noqa: F401
from mahut_kol.commands import Command
from mahut_kol.envs.episode_progress import RETREAT_HOLD_STEPS
from mahut_kol.envs.prism_mesh import prism_vertices
from mahut_kol.envs.scripted_policy import PACE_RANGE, PUSH_MAX_M, TILT_ORDER_DEG, MultiShapeScriptedPolicy
from mahut_kol.recording import SIDECAR_NAME, read_sidecar
from mahut_kol.recording.session import EVAL_SEED_BASE, make_env, run_episode
from mahut_kol.robots.kinematics import MahutKinematics, finger_min_z
from mahut_kol.robots.mahut_robot import gripper_to_finger


class ScriptedPolicyActionSource:
    """Kayıt betiğine telefon yerine takılan sahte cihaz: scripted politikayı oynatır."""

    name = "fake"

    def __init__(self, env):
        self.env = env

    def reset(self, qpos):
        self.p = MultiShapeScriptedPolicy(self.env.unwrapped)
        self.p.reset(qpos)

    def act(self, qpos):
        return self.p.act(qpos)

    def poll_events(self):
        return set()

    def status_text(self):
        return "sahte"

    def publish_status(self, **kw):
        pass

    def close(self):
        pass


class TestPrismGrasp(unittest.TestCase):
    """Parmak yönü, prizmanın yaw'ına ve URDF'teki parmak genişliklerine göre seçilir (sahne gerekmez)."""

    def _corners_between_fingers(self, finger_widths, prism_yaw):
        """Kavramada prizma köşelerinin parmakların ortasına göre TCP +y boyunca yeri (m) ve seçilen roll."""
        with tempfile.TemporaryDirectory() as d:
            K = MahutKinematics(write_arm(Path(d) / "arm.urdf", finger_widths=finger_widths))
            policy = MultiShapeScriptedPolicy(SimpleNamespace(control_freq=20), kin=K)
            q, ok, _ = K.ik_multi_start([0.15, 0.05, 0.06], tilt=np.radians(10))
            self.assertTrue(ok)
            roll, side = policy._finger_alignment("triangular_prism", prism_yaw, q)
        _, R = K.fk(np.r_[q[:-1], roll])
        opening = R[:2, 1] / np.linalg.norm(R[:2, 1])
        c, s = np.cos(prism_yaw), np.sin(prism_yaw)
        corners = prism_vertices()[:3, :2] @ np.array([[c, s], [-s, c]])
        return corners @ opening + side, roll

    def test_one_corner_faces_the_wide_finger_and_prism_is_centered(self):
        for widths, corner_sides in (((0.02, 0.01), (1,)), ((0.01, 0.02), (-1,)), ((0.01, 0.01), (1, -1))):
            for yaw in np.radians(np.arange(0, 360, 25)):
                corners, roll = self._corners_between_fingers(widths, yaw)
                self.assertAlmostEqual(corners.max(), -corners.min(), places=5)
                corner_side = 1 if (corners > 0).sum() == 1 else -1
                self.assertIn(corner_side, corner_sides)
                self.assertLess(abs(roll), np.radians(65))


class TestScriptedPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = make_env(600, obs_mode="state_dict")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def _succeeds(self, cmd, seed):
        self.env.reset(seed=seed, options=cmd.to_reset_options(2))
        u = self.env.unwrapped
        pol = MultiShapeScriptedPolicy(u)
        pol.reset(u.agent.robot.get_qpos()[0].numpy())
        self.assertIsNone(pol.plan_error)
        carrying = range(pol.phase_end("close"), pol.phase_end("descend_place"))
        for i in range(len(pol)):
            _, _, _, _, info = self.env.step(torch.as_tensor(pol.act(u.agent.robot.get_qpos()[0].numpy())))
            if i in carrying:
                # Tek servo: nesneyi tutarken de iki parmak birlikte hareket etmeli
                left, right = u.agent.robot.get_qpos()[0, -2:].tolist()
                self.assertLess(abs(left - right), 1e-3, f"{cmd.key}, adım {i}")
                self.assertTrue(info["is_upright"].item(), f"{cmd.key}, adım {i}: nesne elde döndü")
            if info["success"].item():
                return True
        return False

    def test_cube(self):
        self.assertTrue(self._succeeds(Command("red_cube", "green_cylinder", "RIGHT"), 1))

    def test_cylinder(self):
        self.assertTrue(self._succeeds(Command("blue_cylinder", "red_cube", "FRONT"), 2))

    def test_prism(self):
        self.assertTrue(self._succeeds(Command("green_triangular_prism", "blue_cube", "LEFT"), 3))

    def test_tilted_grasp_does_not_let_the_cylinder_swing(self):
        """Uzak nesne eğik kavranır; silindire iki dişten yalnızca biri değerse elde 44° dönüp düşüyordu."""
        self.assertTrue(self._succeeds(Command("blue_cylinder", "red_cube", "TOP"), 1059))

    def test_open_fingers_descend_without_toppling_the_prism(self):
        """Bilek dönük ve kıskaç eğikken parmaklar eğik çizgide inerse nesneyi kapanmadan deviriyordu."""
        self.assertTrue(self._succeeds(Command("blue_triangular_prism", "red_triangular_prism", "RIGHT"), 1024))

    def test_top(self):
        self.assertTrue(self._succeeds(Command("red_cylinder", "blue_cube", "TOP"), 4))

    def _plan(self, rng=None):
        self.env.reset(seed=1, options=Command("red_cube", "green_cylinder", "RIGHT").to_reset_options(2))
        u = self.env.unwrapped
        pol = MultiShapeScriptedPolicy(u, rng=rng)
        pol.reset(u.agent.robot.get_qpos()[0].numpy())
        self.assertIsNone(pol.plan_error)
        return pol

    def test_rng_varies_tilt_and_pace_of_the_same_scene(self):
        plans = [self._plan(np.random.default_rng(k)) for k in range(12)]
        self.assertGreater(len({round(np.degrees(p.tilt)) for p in plans}), 1)
        # Tempo yalnızca taşımayı değil, süresini alt sınırın belirlediği kısa hareketleri de değiştirir
        for phase in ("approach", "descend_pick", "transport", "retreat"):
            durations = {end - start for p in plans for name, start, end in p.phases if name == phase}
            self.assertGreater(len(durations), 3, phase)
        for p in plans:
            self.assertTrue(PACE_RANGE[0] <= p.pace <= PACE_RANGE[1])
            step = np.abs(np.diff(np.array(p.plan)[:, : p.arm_dof], axis=0))
            self.assertTrue((step <= p.max_joint_step + 1e-6).all(), "servo hız sınırı")

    def test_same_rng_seed_gives_the_same_plan(self):
        a, b = (self._plan(np.random.default_rng(5)) for _ in range(2))
        np.testing.assert_array_equal(a.plan, b.plan)

    def test_without_rng_the_first_solvable_tilt_is_used(self):
        pol = self._plan()
        self.assertEqual(pol.pace, 1.0)
        unsolvable_before = [t for t in TILT_ORDER_DEG if t < round(np.degrees(pol.tilt))]
        for tilt in unsolvable_before:
            with mock.patch("mahut_kol.envs.scripted_policy.TILT_ORDER_DEG", (tilt,)):
                other = MultiShapeScriptedPolicy(self.env.unwrapped)
                other.reset(self.env.unwrapped.agent.robot.get_qpos()[0].numpy())
                self.assertIsNotNone(other.plan_error)

    def _pushed(self, command, seed):
        obs, _ = self.env.reset(seed=seed, options=command.to_reset_options(2))
        u = self.env.unwrapped
        pol = MultiShapeScriptedPolicy(u, rng=np.random.default_rng(seed), pushes=True)
        pol.reset(u.agent.robot.get_qpos()[0].numpy())
        self.assertIsNone(pol.plan_error)
        return obs, pol

    def test_pushes_stay_small_and_end_before_the_object_is_touched(self):
        for seed in range(8):
            _, pol = self._pushed(Command("red_cube", "blue_cylinder", "TOP"), seed)
            pushed = pol.pushes.any(axis=1)
            self.assertFalse(pol.pushes[:, -1].any())  # kıskaç itilmez
            deviation = []
            for target, push in zip(pol.plan, pol.pushes):
                q = target[:-1] + push[:-1]
                deviation.append(np.linalg.norm(pol.K.fk(q)[0] - pol.K.fk(target[:-1])[0]))
                self.assertGreaterEqual(finger_min_z(pol.K, q, float(gripper_to_finger(target[-1]))), 0.0)
            self.assertLess(max(deviation), 1.1 * PUSH_MAX_M)
            for before in ("descend_pick", "descend_place"):  # almadan ve bırakmadan önce birer itme
                start, end = next((s, e) for name, s, e in pol.phases if name == before)
                self.assertTrue(pushed[:end].any())
                self.assertFalse(pushed[(start + end) // 2 : end].any())
                self.assertGreater(max(deviation[:end]), 0.004)
            for name, start, end in pol.phases:
                if name in ("close", "lift", "release", "retreat", "hold"):
                    self.assertFalse(pushed[start:end].any(), name)

    def test_pushed_arm_leaves_the_path_but_the_record_keeps_the_correct_target(self):
        for seed, command in ((1, Command("red_cube", "green_cylinder", "RIGHT")),
                              (4, Command("red_cylinder", "blue_cube", "TOP"))):
            obs, pol = self._pushed(command, seed)
            sent = []
            step = self.env.step
            with mock.patch.object(self.env, "step", lambda a: (sent.append(a.numpy()), step(a))[1]):
                res = run_episode(self.env, obs, act_fn=pol.act, frame_fn=lambda _obs, action: {"action": action},
                                  max_steps=len(pol), push_fn=pol.push)
            self.assertTrue(res.success)
            recorded, plan = np.array([f["action"] for f in res.frames]), np.array(pol.plan)[: res.steps]
            np.testing.assert_array_equal(recorded, plan)
            np.testing.assert_allclose(np.array(sent) - recorded, pol.pushes[: res.steps], atol=1e-6)

    def test_pushes_do_not_change_the_plan_of_the_scene(self):
        _, pushed = self._pushed(Command("red_cube", "green_cylinder", "RIGHT"), 1)
        np.testing.assert_array_equal(pushed.plan, self._plan(np.random.default_rng(1)).plan)

    def test_fixed_scene_object_poses(self):
        env = self.env
        env.reset(seed=7, options=Command("red_cube", "green_cylinder", "BACK").to_reset_options(2))
        poses = env.unwrapped.get_active_object_poses()
        others = [k for k in poses if k not in ("red_cube", "green_cylinder")]
        env.reset(seed=99, options={**Command("red_cube", "green_cylinder", "BACK").to_reset_options(),
                                    "object_poses": poses, "distractor_objects": others})
        for k, (x, y, _) in env.unwrapped.get_active_object_poses().items():
            self.assertAlmostEqual(x, poses[k][0], places=4)
            self.assertAlmostEqual(y, poses[k][1], places=4)
        with self.assertRaises(ValueError):
            env.reset(options={**Command("red_cube", "green_cylinder", "BACK").to_reset_options(),
                               "object_poses": {"red_cube": poses["red_cube"]}})


class TestRecordingScripts(unittest.TestCase):
    def test_record_generate_validate(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        from mahut_kol.recording import record_scripted as gen, record_teleop as rec, validate as val
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "ds"
            # 1) Teleop kayıt betiği, sahte cihaz + terminal onayı (Enter = kaydet)
            with mock.patch.object(rec, "make_action_source", lambda args: ScriptedPolicyActionSource(env_holder[0])), \
                 mock.patch.object(builtins, "input", lambda *_a, **_k: ""):
                orig_make_env = rec.make_env
                env_holder = []

                def _make_env(*a, **k):
                    e = orig_make_env(*a, **k)
                    env_holder.append(e)
                    return e

                with mock.patch.object(rec, "make_env", _make_env):
                    rec.main(["--root", str(root), "--num-episodes", "1", "--no-display", "--seed", "1234"])
            rows = read_sidecar(root / SIDECAR_NAME)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["source"], "teleop")
            self.assertTrue((root / "command_queue_state.json").exists())
            # 2) Scripted üretici aynı veri kümesine ekler
            gen.main(["--root", str(root), "--num-episodes", "2", "--seed", "123", "--workers", "2", "--push-share", "1"])
            rows = read_sidecar(root / SIDECAR_NAME)
            self.assertEqual([r["source"] for r in rows], ["teleop", "scripted", "scripted"])
            # Kayıt başarı anında kesilmez: geri çekilme ve bekleme de veri kümesindedir
            for row in rows:
                self.assertGreater(row["num_frames"], row["success_step"] + RETREAT_HOLD_STEPS)
                self.assertLess(row["seed"], EVAL_SEED_BASE)  # büyük --seed değerinde de
            self.assertNotEqual(rows[1]["pace"], rows[2]["pace"])
            self.assertTrue(rows[1]["pushed"] and rows[2]["pushed"])
            # Her bölüm başka görünümde çekilir: ön kameranın sol üst köşesindeki zeminin rengi değişir
            self.assertEqual([r["look_seed"] for r in rows], [r["seed"] for r in rows])
            ds = LeRobotDataset("local/x", root=root, video_backend="pyav")
            starts = np.cumsum([0] + [r["num_frames"] for r in rows[:-1]])
            floors = [ds[int(i)]["observation.images.top"][:, 0, 0].numpy() for i in starts]
            for a, b in itertools.combinations(floors, 2):
                self.assertGreater(np.abs(a - b).max(), 0.03)
            self.assertTrue((root / "scripted_generation_report.jsonl").exists())
            # 3) Doğrulayıcı
            out = Path(d) / "rapor.json"
            self.assertEqual(val.main(["--root", str(root), "--video-check", "all", "--json", str(out)]), 0)
            rep = json.loads(out.read_text())
            self.assertEqual(rep["episodes"], 3)
            self.assertEqual(rep["errors"], [])
            # 4) Held-out sızıntısı yakalanır (sidecar'a sahte satır yazmadan: doğrulayıcı fonksiyonu)
            from mahut_kol.commands import load_heldout

            h = load_heldout()[0]
            lines = (root / SIDECAR_NAME).read_text().splitlines()
            r0 = json.loads(lines[0])
            r0["command"] = h.to_dict()
            bad = Path(d) / "bad"
            import shutil

            shutil.copytree(root, bad)  # kopya üzerinde boz; asıl veri kümesine dokunma
            (bad / SIDECAR_NAME).write_text("\n".join([json.dumps(r0)] + lines[1:]) + "\n")
            rep2 = val.validate(bad, "local/x", "none", 0, allow_heldout=False)
            self.assertTrue(any("held-out" in e for e in rep2.errors), rep2.errors)


class TestEvalLanguageVariants(unittest.TestCase):
    def test_variants_valid_and_free(self):
        from mahut_kol import evaluation as ev
        env = make_env(600, obs_mode="state_dict")
        base = Command("red_cube", "green_cylinder", "LEFT")
        env.reset(seed=11, options=base.to_reset_options(2))
        poses = env.unwrapped.get_active_object_poses()
        vs = ev.language_variants(env, base, poses, 5, np.random.default_rng(0))
        self.assertTrue(vs)
        for v in vs:
            self.assertNotEqual(v.key, base.key)
            self.assertEqual({v.manipulated_object, v.reference_object} <= set(poses), True)
            others = [k for k in poses if k not in (v.manipulated_object, v.reference_object)]
            env.reset(seed=11, options={**v.to_reset_options(), "object_poses": poses, "distractor_objects": others})
        env.close()


if __name__ == "__main__":
    unittest.main()
