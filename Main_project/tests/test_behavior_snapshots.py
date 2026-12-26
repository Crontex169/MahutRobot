"""
Davranış anlık görüntüleri: yeniden düzenlemede sonuçların değişmediğini gösterir.

Beklenen değerler `tests/snapshots/behavior.json` içindedir. Davranış BİLEREK değiştirildiyse:
    python tests/test_behavior_snapshots.py
dosyayı yeniden yazar; farkı commit'ten önce gözden geçirin.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

SNAPSHOT_FILE = Path(__file__).parent / "snapshots" / "behavior.json"
FLOAT_TOLERANCE = 1e-6

PARSER_SENTENCES = [
    "Kırmızı küpü al yeşil silindirin sağına koy",
    "MAVİ ÜÇGEN PRİZMAYI kırmızı silindirin önüne bırak!",
    "yeşil prizmayı mavi küpün üstüne yerleştir",
    "kırmızı küpü it",
    "mavi silindiri kaldır",
    "kırmızı küpü al yeşil silindirin üstne koy",
    "marvi kubu kirmizi silindrin sagina koy",
    "kırmzı küpü yeşl silindirin soluna koy",
    "kırmızı küpü yeşil silindirin arksına koy",
    "kırmızı küpü yeşil silindirin yanına koy",
    "kırmızı küpü taşı",
    "yeşil büyük küpü mavi silindirin arkasındaki yere taşı",
    "küpü al",
    "kırmızı küp",
    "merhaba dünya",
    "",
    "kırmızı küpü sola it",
    "yesil ucgen prizmayi mavi kupun soluna yerlestir",
    "kırmızı kırmızı küpü al",
    "köye git",
]

# (manipüle, referans, yön, tohum, denenecek eğimler). Ulaşılamayan her eğim ~20 sn sürdüğünden
# çoğu durumda yalnızca çözülebilen eğim verilir.
PLAN_CASES = [
    ("red_cube", "green_cylinder", "RIGHT", 1, (20,)),
    ("blue_cylinder", "red_cube", "FRONT", 2, (0, 10, 20, 30)),
    ("green_triangular_prism", "blue_cube", "LEFT", 3, (20,)),
    ("red_cylinder", "blue_cube", "TOP", 4, (10,)),
    ("blue_cube", "red_triangular_prism", "BACK", 5, (10,)),
]


def kinematics_snapshot():
    from mahut_kol.envs.multi_shape_task import ROBOT_REST_QPOS
    from mahut_kol.robots.kinematics import finger_min_z, get_kinematics, solve_grasp_ik

    kin = get_kinematics()
    dof = len(kin.arm_joints)
    rng = np.random.default_rng(0)
    joints = rng.uniform(kin.q_min, kin.q_max, size=(6, dof))
    batch_pos, batch_approach = kin.fk_batch(joints)
    poses = []
    for q in joints:
        pos, rot = kin.fk(q)
        poses.append([pos, rot, kin.tilt_of(q), finger_min_z(kin, q), finger_min_z(kin, q, 0.02)])
    # Çözülemeyen hedefte kalınan duruş yuvarlama gürültüsüne duyarlıdır: yalnızca çözülemediği kaydedilir
    def solved(result):
        return result if result[1] else [result[1]]

    targets = [(0.15, 0.0, 0.02), (0.20, 0.1, 0.05), (0.12, -0.12, 0.10), (0.50, 0.0, 0.02), (0.18, 0.05, 0.005)]
    return {
        "poses": poses,
        "batch": [batch_pos, batch_approach],
        "ik": [solved(kin.ik(t, ROBOT_REST_QPOS[:dof], tilt=0.2, roll=0.3)) for t in targets],
        "ik_position_only": [solved(kin.ik_multi_start(t)) for t in targets],
        "grasp": [solved(solve_grasp_ik(t, np.radians(d), roll=0.1)) for t in targets[:3] for d in (0, 20)],
    }


def parser_snapshot():
    from mahut_kol.speech.command_parser import CommandParser

    fuzzy, exact = CommandParser(), CommandParser(enable_fuzzy=False)
    return [[s, fuzzy.parse(s), exact.parse(s)] for s in PARSER_SENTENCES]


def phone_snapshot():
    """Debriyaj, sürükleme, çalışma alanı dışı hedef, masaya bastırma ve yeniden basma."""
    from mahut_kol.envs.multi_shape_task import ROBOT_REST_QPOS
    from mahut_kol.teleop.phone_webxr import PhoneTeleopMapper

    segments = [
        (15, (0.10, 0.02, -0.05), (0.2, 0.0, 0.3)),
        (15, (0.60, 0.00, 0.40), (0.0, 0.0, -1.0)),
        (30, (0.00, -0.60, 0.00), (0.9, 0.0, 0.0)),
        (10, (0.05, 0.20, 0.05), (-0.8, 0.0, 0.5)),
    ]
    # Geniş sınırlar erişilemeyen hedef ve masa koruması dallarını da çalıştırır
    wide = {"workspace_limits": {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "z": (-1.0, 1.0)}, "max_step_pos": 0.2}
    configs = {"wrist": {}, "world": {"control_frame": "world"}, "wide": wide,
               "wide_world": {"control_frame": "world", **wide}}
    out = {}
    for name, config in configs.items():
        mapper = PhoneTeleopMapper(config)
        mapper.reset(ROBOT_REST_QPOS)
        rows = []
        for steps, dpos, deul in segments:
            for k in range(steps):
                ramp = (k + 1) / steps
                q = mapper.step(True, k == 0, np.array(dpos) * ramp, np.array(deul) * ramp)
            rows.append([q, mapper.smooth_pos, mapper.smooth_tilt, mapper.smooth_roll, mapper.last_ik_ok,
                         mapper.guard_rejects, mapper.ik_fails, mapper.frame_drift_deg])
            rows.append(mapper.step(False, False, (1, 1, 1), (1, 1, 1)))
        # "wide" 1e-12 rad'lık farkı radyana büyütür (kaotik): açılar değil, koruma dallarının çalıştığı kaydedilir
        out[name] = [mapper.guard_rejects > 0, mapper.ik_fails > 0] if name == "wide" else rows
    return out


class FakeJoystick:
    def __init__(self, axes, hat=None, buttons=()):
        self.axes, self.hat, self.buttons = axes, hat, buttons

    def get_numaxes(self):
        return len(self.axes)

    def get_axis(self, i):
        return self.axes[i]

    def get_numhats(self):
        return int(self.hat is not None)

    def get_hat(self, _):
        return self.hat

    def get_numbuttons(self):
        return 12

    def get_button(self, i):
        return i in self.buttons


def gamepad_snapshot():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    from mahut_kol.teleop.teleop_ps4 import MahutPS4Controller

    pad = MahutPS4Controller()
    pad._pygame_initialized = True
    names = "a d w s UP DOWN LEFT RIGHT q e SPACE f r".split()
    keys, sticks = {}, []
    with mock.patch.object(pygame.event, "pump"), mock.patch.object(pygame.key, "get_pressed") as pressed:
        for name in names:
            code = getattr(pygame, f"K_{name}")
            pressed.return_value = {**{getattr(pygame, f"K_{n}"): False for n in names}, code: True}
            keys[name] = [pad.poll_action(), pad.poll_reset()]
        pressed.return_value = {pygame.K_r: False}
        for joystick in (
            FakeJoystick([0.5, -0.8, 1.0, -0.6, 0.3, -1.0], hat=(1, 0)),
            FakeJoystick([0.05, 0.9, -1.0, 0.7, -0.4, 0.2], hat=(-1, 0), buttons=(9,)),
            FakeJoystick([-0.5, 0.2, 0.9, -0.9], buttons=(2,)),
            FakeJoystick([1.0], buttons=(0, 1)),
        ):
            pad.joystick = joystick
            sticks.append([pad.poll_action(), pad.poll_reset()])
    return {"keys": keys, "sticks": sticks}


def _reset_error(env, options):
    with pytest.raises(ValueError) as err:
        env.reset(seed=0, options=options)
    return str(err.value)


def scene_snapshot():
    """Sabit tohumlu sahneler (rastgele çağrı sırası dahil) ve scripted planlar."""
    from mahut_kol.commands import Command
    from mahut_kol.envs import scripted_policy
    from mahut_kol.recording.session import make_env

    env = make_env(600, obs_mode="state_dict")
    task = env.unwrapped
    try:
        layouts = []
        for seed, options in enumerate([
            {}, {}, {"num_distractors": 0}, {"num_distractors": 7, "yaw_noise_deg": 0}, {"relation": "top"},
            {"manipulated_object": "red_cube"}, {"reference_object": "blue_triangular_prism"},
            {**Command("red_cube", "green_cube", "LEFT").to_reset_options(),
             "distractor_objects": ["blue_cube", "blue_cylinder"]},
        ]):
            env.reset(seed=seed, options=options)
            layouts.append([task.get_command(), task.distractor_object_ids, task.get_active_object_poses(),
                            task.get_relational_target_position()])
        command = Command("red_cube", "green_cube", "FRONT").to_reset_options()
        errors = [
            _reset_error(env, {**command, "distractor_objects": ["red_cube"]}),
            _reset_error(env, {"reference_object": "red_triangular_prism", "relation": "TOP"}),
            _reset_error(env, {"manipulated_object": "pink_cube"}),
            _reset_error(env, {**command, "num_distractors": 0, "object_poses": {"red_cube": (0.15, 0, 0)}}),
            _reset_error(env, {**command, "num_distractors": 0,
                               "object_poses": {"red_cube": (0.2, 0.1, 0), "green_cube": (0.11, 0, 0)}}),
            _reset_error(env, {**command, "num_distractors": 0,
                               "object_poses": {"red_cube": (0.12, 0, 0), "green_cube": (0.18, 0, 0)}}),
        ]
        plans = []
        for manipulated, reference, relation, seed, tilts in PLAN_CASES:
            env.reset(seed=seed, options=Command(manipulated, reference, relation).to_reset_options(2))
            policy = scripted_policy.MultiShapeScriptedPolicy(task)
            with mock.patch.object(scripted_policy, "TILT_ORDER_DEG", tilts):
                policy.reset(task.agent.robot.get_qpos()[0].numpy())
            plans.append([policy.plan_error, policy.tilt, policy.phases, len(policy), policy.plan[::12]])
        # Referansı çalışma alanının çok dışına taşı: plan kurulamamalı
        task.get_reference_object().set_pose(task.get_reference_object().pose * _far_pose())
        with mock.patch.object(scripted_policy, "TILT_ORDER_DEG", (20,)):
            policy.reset(task.agent.robot.get_qpos()[0].numpy())
        plans.append([policy.plan_error, len(policy), policy.phases])
        return {"layouts": layouts, "errors": errors, "plans": plans}
    finally:
        env.close()


def _far_pose():
    import sapien

    return sapien.Pose(p=[1.0, 0.0, 0.0])


def validator_snapshot():
    """Sağlam ve bilerek bozulmuş küçük bir veri kümesinin doğrulama çıktısı."""
    from mahut_kol.commands import Command, to_english_instruction, to_slots
    from mahut_kol.recording import SIDECAR_NAME, VLADatasetWriter, episode_meta, read_sidecar
    from mahut_kol.recording import validate as val

    commands = [Command("blue_cube", "red_cylinder", "RIGHT"), Command("red_cube", "green_cube", "TOP"),
                Command("green_cylinder", "blue_triangular_prism", "FRONT")]

    def frames(command, count, flat):
        for i in range(count):
            image = np.full((224, 224, 3), 90, np.uint8)
            if not flat:
                image[:, 112:] = 200
            yield {"observation.images.front": image, "observation.images.wrist": image,
                   "observation.state": np.full(6, i, np.float32), "action": np.full(6, -i, np.float32),
                   "command.slots": to_slots(command), "task": to_english_instruction(command)}

    def run(root, *extra):
        out, report = io.StringIO(), root.parent / "report.json"
        with contextlib.redirect_stdout(out):
            code = val.main(["--root", str(root), "--json", str(report), *extra])
        saved = json.loads(report.read_text(encoding="utf-8").replace(str(root), "<root>"))
        return [code, out.getvalue().replace(str(root), "<root>"), saved]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "ds"
        with VLADatasetWriter(root, image_writer_threads=0) as writer:
            for i, command in enumerate(commands):
                source = "scripted" if i else "teleop"
                writer.add_episode(frames(command, 5 + i, flat=i == 2),
                                   episode_meta(command, to_english_instruction(command), i, source, False, True, 1.0))
        result = {"good": run(root)}
        rows = read_sidecar(root / SIDECAR_NAME)
        rows[0].update(num_frames=99, instruction="?", source="robot", success=False)
        rows[1].update(slots=[0, 0, 0, 0, 0], heldout=True)
        rows[2].update(episode_index=7)
        rows.append({**rows[1], "episode_index": 3})
        (root / SIDECAR_NAME).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        info_path = root / "meta" / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info.update(total_episodes=8, total_frames=1)
        info_path.write_text(json.dumps(info), encoding="utf-8")
        result["broken"] = run(root, "--video-check", "none", "--allow-heldout")
        result["missing"] = run(Path(tmp) / "none")
        return result


SECTIONS = {
    "kinematics": kinematics_snapshot,
    "parser": parser_snapshot,
    "phone": phone_snapshot,
    "gamepad": gamepad_snapshot,
    "scenes": scene_snapshot,
    "validator": validator_snapshot,
}


def to_plain(value):
    """numpy/torch değerlerini JSON'daki karşılıklarına çevirir."""
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    return value


def assert_same(actual, expected, where):
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        assert actual == pytest.approx(expected, abs=FLOAT_TOLERANCE), where
    elif isinstance(expected, dict):
        assert list(actual) == list(expected), where
        for key in expected:
            assert_same(actual[key], expected[key], f"{where}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), where
        for i, (a, b) in enumerate(zip(actual, expected)):
            assert_same(a, b, f"{where}[{i}]")
    else:
        assert actual == expected, where


@pytest.mark.parametrize("section", SECTIONS)
def test_behavior_is_unchanged(section):
    expected = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))[section]
    assert_same(to_plain(SECTIONS[section]()), expected, section)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else SNAPSHOT_FILE
    snapshots = {name: to_plain(build()) for name, build in SECTIONS.items()}
    target.write_text(json.dumps(snapshots, ensure_ascii=False, indent=None) + "\n", encoding="utf-8")
    print(f"Yazıldı: {target}")
