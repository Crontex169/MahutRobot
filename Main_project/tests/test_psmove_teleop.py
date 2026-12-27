"""
PS Move + PS Eye teleop, donanımsız testler (görüntü ve sensörler `synthetic_move.py`'den).
Gerçek psmoveapi kitaplığıyla konuşan kısım: `test_psmove_device.py`.
"""

import unittest
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation
from synthetic_move import FPS, FakeCamera, FakeMove, operator_to_camera, render

from mahut_kol.envs.multi_shape_task import ROBOT_REST_QPOS
from mahut_kol.robots.kinematics import get_kinematics
from mahut_kol.teleop.action_source import ARM_DOF, GRIPPER_CLOSED, GRIPPER_OPEN
from mahut_kol.teleop.psmove import LED_COLORS, PSMoveActionSource, PSMoveReader
from mahut_kol.teleop.psmove_device import Button
from mahut_kol.teleop.psmove_tracking import (
    OrientationFilter,
    clutch_rotation,
    find_sphere,
    measure_color,
    sphere_position,
)

MAGENTA, CYAN = LED_COLORS[0], LED_COLORS[1]


def color_of(rgb):
    at = operator_to_camera((0.0, 0.0, 0.6))
    return measure_color(render([]), render([(at, rgb)]))


class TestSphereTracking(unittest.TestCase):
    def test_position_matches_true_geometry(self):
        """Görüş alanının ortasında ve kenarlarında konum hatası: yanal < 3 mm, derinlik < %2."""
        color = color_of(MAGENTA)
        for p in [(0, 0, 0.5), (0.15, 0.1, 0.6), (-0.3, -0.2, 0.7), (0.35, 0.25, 0.8), (0, -0.3, 1.0)]:
            with self.subTest(p=p):
                frame = render([(operator_to_camera(p), MAGENTA)])
                error = sphere_position(find_sphere(frame, color), frame.shape) - np.array(p)
                self.assertLess(np.abs(error[:2]).max(), 0.003 + 0.02 * np.abs(p[:2]).max(), error)
                self.assertLess(abs(error[2]), 0.02 * p[2], error)

    def test_tilted_camera_reports_level_axes(self):
        """Aşağı bakan kamerada da ileri itiş yalnızca ileri görünür."""
        color = color_of(MAGENTA)
        points = []
        for depth in (0.8, 0.7):
            frame = render([(operator_to_camera((0.0, -0.25, depth), tilt_deg=20), MAGENTA)])
            points.append(sphere_position(find_sphere(frame, color), frame.shape, tilt_deg=20))
        np.testing.assert_allclose(points[1] - points[0], [0, 0, -0.1], atol=0.012)

    def test_two_controllers_are_told_apart(self):
        left, right = (-0.2, 0.0, 0.7), (0.2, 0.0, 0.7)
        frame = render([(operator_to_camera(left), MAGENTA), (operator_to_camera(right), CYAN)])
        for rgb, expected in ((MAGENTA, left), (CYAN, right)):
            p = sphere_position(find_sphere(frame, color_of(rgb)), frame.shape)
            np.testing.assert_allclose(p, expected, atol=0.02)

    def test_no_position_when_sphere_is_missing_cut_or_covered(self):
        color = color_of(MAGENTA)
        center = operator_to_camera((0.0, 0.0, 0.6))
        self.assertIsNone(find_sphere(render([]), color), "küre yok")
        edge = render([(operator_to_camera((0.0, 0.262, 0.6)), MAGENTA)])  # beşte biri dışarıda
        self.assertGreater(edge[0].max(), 150, "deneme kurulumu: küre kenara değmeli")
        self.assertIsNone(find_sphere(edge, color), "kadrajın kenarında kesik")
        covered = render([(center, MAGENTA)])
        covered[:, 322:] = 12  # elin yarısını kapatması
        self.assertIsNone(find_sphere(covered, color), "yarısı kapalı")

    def test_color_needs_a_blinking_sphere(self):
        lit = render([(operator_to_camera((0.0, 0.0, 0.6)), MAGENTA)])
        self.assertIsNone(measure_color(lit, lit), "yanıp sönen bir şey yok")


class TestOrientation(unittest.TestCase):
    def _track(self, rotations, gyro_bias=(0.0, 0.0, 0.0)):
        """Kumandayı sırayla bu yönelimlerden geçirir, filtrenin her adımdaki tahminini döner."""
        move, orientation, out = FakeMove(), OrientationFilter(), []
        for r in rotations:
            move.rotation = r
            for gyro, accel in move.poll():
                orientation.update(gyro + np.array(gyro_bias), accel, 0.5 / FPS)
            out.append(orientation.rotation)
        return out

    @staticmethod
    def _sweep(axis, degrees, start=Rotation.identity(), n=60):
        return [Rotation.from_rotvec(np.radians(a) * np.array(axis, float)) * start for a in np.linspace(0, degrees, n)]

    def test_tilt_and_twist_signs(self):
        """Telefon eşleyicisinin beklediği işaretler: burun yukarı -> +[0], +Z etrafında dönüş -> +[2]."""
        track = self._track(self._sweep([1, 0, 0], 30))
        np.testing.assert_allclose(clutch_rotation(track[-1], track[0]), np.radians([30, 0, 0]), atol=0.02)
        track = self._track(self._sweep([0, 0, 1], 40))
        np.testing.assert_allclose(clutch_rotation(track[-1], track[0]), np.radians([0, 0, 40]), atol=0.02)

    def test_heading_does_not_matter(self):
        """Kumanda hangi yöne bakarsa baksın (jiroskop yönü zamanla kayar) burun yukarı yine +[0]."""
        for heading in (-120, 45, 170):
            facing = Rotation.from_euler("y", heading, degrees=True)
            up = facing * Rotation.from_euler("x", 25, degrees=True)
            np.testing.assert_allclose(clutch_rotation(up, facing), np.radians([25, 0, 0]), atol=1e-6)

    def test_pitch_and_twist_do_not_mix(self):
        anchor = Rotation.from_euler("x", -50, degrees=True)
        current = Rotation.from_euler("x", -20, degrees=True) * Rotation.from_euler("z", 80, degrees=True)
        np.testing.assert_allclose(clutch_rotation(current, anchor), np.radians([30, 0, 80]), atol=1e-6)

    def test_pitch_is_felt_with_a_rolled_wrist(self):
        """Bilek 90° yatıkken de burnu kaldırmak eğim sayılır."""
        rolled = Rotation.from_euler("z", 90, degrees=True)
        raised = Rotation.from_euler("x", 20, degrees=True) * rolled
        np.testing.assert_allclose(clutch_rotation(raised, rolled), np.radians([20, 0, 0]), atol=1e-6)

    def test_gravity_removes_gyro_drift(self):
        """2°/s hatalı jiroskopla bir dakika duran kumandada eğim 3°'den az kayar."""
        still = [Rotation.from_euler("x", -40, degrees=True)] * int(60 * FPS)
        estimate = self._track(still, gyro_bias=np.radians([2.0, 0.0, 2.0]))[-1]
        up_error = np.degrees(np.arccos(estimate.inv().apply([0, 1, 0]) @ still[0].inv().apply([0, 1, 0])))
        self.assertLess(up_error, 3.0)


class MoveTestCase(unittest.TestCase):
    def make_source(self, count=1, **config):
        self.moves = [FakeMove(serial=f"m{i}", position=(0.25 * i, 0.0, 0.7)) for i in range(count)]
        self.camera = FakeCamera(self.moves, tilt_deg=config.get("camera_tilt_deg", 0.0))
        source = PSMoveActionSource(config={"control_frame": "world", **config}, controllers=self.moves,
                                    camera=self.camera, clock=self.camera.clock, start_thread=False)
        self.reader: PSMoveReader = source.reader
        self.q = np.r_[ROBOT_REST_QPOS[:ARM_DOF], 0.0, 0.0]
        source.reset(self.q)
        return source

    def frames(self, n=3):
        for _ in range(n):
            self.reader.step()

    def press(self, move, button, n=3):
        move.buttons |= button
        self.frames(n)

    def release(self, move, button, n=3):
        move.buttons &= ~button
        self.frames(n)

    def learn_color(self, move):
        """İlk MOVE basışı renk ölçer, kolu sürmez."""
        self.press(move, Button.MOVE)
        self.release(move, Button.MOVE)


class TestReader(MoveTestCase):
    def test_first_press_measures_color_then_next_press_drives(self):
        source = self.make_source()
        move = self.moves[0]
        self.frames()
        self.assertIn("kameraya", source.start_hint())
        self.press(move, Button.MOVE)
        self.assertFalse(source.ready(), "renk ölçülürken bölüm başlamamalı")
        self.release(move, Button.MOVE)
        self.assertEqual(move.leds, MAGENTA)
        self.assertIn("basılı tutun", source.start_hint())
        self.press(move, Button.MOVE)
        self.assertTrue(source.ready())

    def test_failed_color_measurement_can_be_repeated(self):
        source = self.make_source()
        move = self.moves[0]
        move.visible = False
        self.learn_color(move)
        self.assertIn("kameraya", source.start_hint())
        move.visible = True
        self.learn_color(move)
        self.assertIn("basılı tutun", source.start_hint())

    def test_hand_motion_moves_the_arm(self):
        """Sağa, yukarı ve kullanıcıya doğru el hareketi, telefonla aynı dünya yönlerine gider."""
        K = get_kinematics()
        for hand, axis, sign in [((0.05, 0, 0), 1, 1), ((0, 0.05, 0), 2, 1), ((0, 0, -0.05), 0, -1)]:
            with self.subTest(hand=hand):
                source = self.make_source()
                move = self.moves[0]
                self.learn_color(move)
                self.press(move, Button.MOVE)
                start = K.fk(source.act(self.q)[:ARM_DOF])[0]
                home = move.position.copy()
                for i in range(1, 41):
                    move.position = home + np.array(hand) * min(i / 10, 1.0)
                    self.frames(3)  # 60 Hz kamera, 20 Hz kontrol
                    action = source.act(self.q)
                moved = K.fk(action[:ARM_DOF])[0] - start
                self.assertGreater(sign * moved[axis], 0.035, moved)
                self.assertLess(np.abs(np.delete(moved, axis)).max(), 0.015, moved)

    def test_release_holds_the_arm(self):
        source = self.make_source()
        move = self.moves[0]
        self.learn_color(move)
        self.press(move, Button.MOVE)
        source.act(self.q)
        self.release(move, Button.MOVE)
        held = source.act(self.q)
        move.position = move.position + [0.1, 0.1, 0.0]
        self.frames(6)
        np.testing.assert_allclose(source.act(self.q), held)

    def test_new_episode_ignores_motion_made_before_it(self):
        """MOVE basılıyken yeni bölüme geçilirse kol önceki hareketi yinelemez."""
        source = self.make_source()
        move = self.moves[0]
        self.learn_color(move)
        self.press(move, Button.MOVE)
        source.act(self.q)
        move.position = move.position + [0.06, 0.0, 0.0]
        self.frames(6)
        source.act(self.q)
        source.reset(self.q)
        for _ in range(10):
            self.frames(3)
            action = source.act(self.q)
        np.testing.assert_allclose(action[:ARM_DOF], self.q[:ARM_DOF], atol=0.03)

    def test_trigger_closes_the_gripper(self):
        source = self.make_source()
        move = self.moves[0]
        self.learn_color(move)
        self.press(move, Button.MOVE)
        self.assertAlmostEqual(source.act(self.q)[ARM_DOF], GRIPPER_OPEN, places=5)
        move.trigger = 1.0
        self.release(move, Button.MOVE)  # el yer değiştirirken nesne tutulmaya devam eder
        self.assertAlmostEqual(source.act(self.q)[ARM_DOF], GRIPPER_CLOSED, places=5)

    def test_lost_sphere_freezes_position_and_return_does_not_jump(self):
        source = self.make_source()
        move = self.moves[0]
        self.learn_color(move)
        self.press(move, Button.MOVE)
        before = source.act(self.q)
        move.visible = False
        move.position = move.position + [0.2, 0.0, 0.0]
        self.frames(6)
        self.assertIn("KÜRE GÖRÜNMÜYOR", source.status_text())
        np.testing.assert_allclose(source.act(self.q)[:ARM_DOF], before[:ARM_DOF], atol=0.02)
        move.visible = True
        for _ in range(10):
            self.frames(3)
            action = source.act(self.q)
        np.testing.assert_allclose(action[:ARM_DOF], before[:ARM_DOF], atol=0.05)

    def test_press_without_visible_sphere_warns_instead_of_driving(self):
        source = self.make_source()
        move = self.moves[0]
        self.learn_color(move)
        move.visible = False
        self.frames(3)
        self.press(move, Button.MOVE)
        self.assertFalse(source.ready())
        self.assertGreater(move.rumble, 0)

    def test_disconnected_controller_releases_the_clutch(self):
        source = self.make_source()
        move = self.moves[0]
        self.learn_color(move)
        self.press(move, Button.MOVE)
        self.assertTrue(source.ready())
        move.connected = False
        self.frames(int(FPS))
        self.assertFalse(source.ready())
        self.assertIn("BAĞLANTI YOK", source.status_text())

    def test_either_controller_can_drive(self):
        source = self.make_source(count=2)
        first, second = self.moves
        self.assertNotEqual(LED_COLORS[0], LED_COLORS[1])
        self.learn_color(second)
        self.press(second, Button.MOVE)
        self.assertTrue(source.ready())
        second.trigger = 1.0
        self.frames()
        self.assertAlmostEqual(source.act(self.q)[ARM_DOF], GRIPPER_CLOSED, places=5)
        self.press(first, Button.MOVE)  # sürülürken ikinci basış yok sayılır
        self.assertIs(self.reader.driver.device, second)

    def test_buttons_become_recording_events(self):
        source = self.make_source(count=2)
        self.press(self.moves[1], Button.CROSS)
        self.assertEqual(source.poll_events(), {"save"})
        self.frames()
        self.assertEqual(source.poll_events(), set(), "basılı tutmak tekrar olay üretmemeli")
        self.press(self.moves[0], Button.CIRCLE)
        self.assertEqual(source.poll_events(), {"discard"})

    def test_success_is_felt_once(self):
        source = self.make_source()
        move = self.moves[0]
        source.publish_status(instruction="x", success=False)
        self.frames()
        self.assertEqual(move.rumble, 0)
        source.publish_status(instruction="x", success=True)
        self.frames()
        self.assertGreater(move.rumble, 0)
        self.frames(int(FPS))
        self.assertEqual(move.rumble, 0)


class TestReaderThread(MoveTestCase):
    def test_background_error_is_reported_and_stops_the_arm(self):
        """Kamera çekilirse iş parçacığı sessizce ölmemeli."""
        moves = [FakeMove()]
        camera = FakeCamera(moves)

        def broken_read():
            raise OSError("kamera koptu")

        camera.read = broken_read
        source = PSMoveActionSource(controllers=moves, camera=camera, clock=camera.clock, start_thread=True)
        source.reader.join(timeout=2.0)
        self.assertIn("kamera koptu", source.status_text())
        self.assertFalse(source.ready())
        source.close()


class TestVirtualOperator(unittest.TestCase):
    def test_hand_motion_completes_the_task(self):
        """
        Sanal operatör kola bakarak elini oynatır, simülasyondaki nesne hedefe yerleşir. Kontrol yalnızca
        gürültülü kamera görüntüsü ve IMU üzerinden gider; el dönünce küre de 15 cm'lik kolla savrulur.
        """
        import gymnasium as gym
        import torch

        import mahut_kol.envs  # noqa: F401
        from mahut_kol.commands import Command
        from mahut_kol.envs.episode_progress import EpisodeProgress
        from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy

        env = gym.make("MahutKol-MultiShapeRelational-v1", obs_mode="state_dict", control_mode="pd_joint_pos")
        self.addCleanup(env.close)
        env.reset(seed=22, options=Command("green_cube", "blue_cylinder", "LEFT").to_reset_options(4))
        robot, K = env.unwrapped.agent.robot, get_kinematics()
        qpos = robot.get_qpos()[0].cpu().numpy()
        policy = MultiShapeScriptedPolicy(env.unwrapped)
        policy.reset(qpos)
        path = [policy.act(qpos) for _ in range(len(policy))]

        move = FakeMove()
        camera = FakeCamera([move], tilt_deg=15)
        source = PSMoveActionSource({"camera_tilt_deg": 15}, [move], camera, camera.clock, start_thread=False)
        hand, pitch, twist = np.array([0.0, -0.12, 0.75]), np.radians(-20), 0.0

        def hold(buttons, frames=3):
            move.buttons = buttons
            move.rotation = Rotation.from_euler("YXZ", [0.3, pitch, twist])  # biraz yana bakarak tutuyor
            move.position = hand + move.rotation.apply([0, 0, -0.15])
            for _ in range(frames):
                source.reader.step()

        source.reset(qpos)
        for buttons in (Button.MOVE, 0, Button.MOVE):  # renk ölçümü, bırak, sürmeye başla
            hold(buttons)
        progress, i = EpisodeProgress(env.unwrapped), 0
        for _ in range(500):
            action = source.act(robot.get_qpos()[0].cpu().numpy())
            right, forward, up = source.mapper.basis.T  # bilek kamerasına göre yönler
            goal = path[min(i, len(path) - 1)]
            offset = K.fk(goal[:ARM_DOF])[0] - K.fk(action[:ARM_DOF])[0]
            tilt = K.tilt_of(goal[:ARM_DOF]) - K.tilt_of(action[:ARM_DOF])
            roll = (goal[ARM_DOF - 1] - action[ARM_DOF - 1] + np.pi) % (2 * np.pi) - np.pi
            i += np.linalg.norm(offset) < 0.0085 and max(abs(tilt), abs(roll)) < 0.12
            # Gördüğü hatanın üçte birini her adımda düzeltir
            hand = hand + 0.3 * np.array([offset @ right, offset @ up, -(offset @ forward)])
            pitch, twist = pitch + 0.3 * tilt, twist - 0.3 * roll
            move.trigger = float(goal[ARM_DOF] / GRIPPER_CLOSED)
            hold(Button.MOVE)
            progress.update(env.step(torch.as_tensor(action))[-1])
            if progress.finished:
                break
        self.assertTrue(progress.success, progress.failure_reason() if not progress.success else "")


class TestRecording(unittest.TestCase):
    """`mahut-record` bağlantısı: seçenekler ve kaydın kumandadan onaylanması."""

    def test_record_options_reach_the_source(self):
        from mahut_kol.recording import record_teleop

        args = record_teleop.parse_args(["--device", "psmove", "--camera", "2", "--camera-tilt", "15"])
        with mock.patch("mahut_kol.teleop.psmove.PSMoveActionSource") as source:
            record_teleop.make_action_source(args)
        self.assertEqual(source.call_args.kwargs["config"],
                         {"camera_index": 2, "camera_tilt_deg": 15.0, "control_frame": "wrist"})

    def test_episode_can_be_confirmed_from_the_device(self):
        from mahut_kol.recording.ui import PygameUI

        ui = PygameUI()
        self.addCleanup(ui.close)
        for event, choice in (("save", "save"), ("discard", "discard"), ("reset", "discard")):
            answers = iter([set(), {event}])
            self.assertEqual(ui.confirm("?", lambda: next(answers)), choice)


if __name__ == "__main__":
    unittest.main()
