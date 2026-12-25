"""
MahutRobot: yeni MahutKol (5-DOF + tek servolu paralel kıskaç) için ManiSkill 3 BaseAgent.

- Kol: joint0 (taban yaw), joint1-3 (paralel pitch), joint4 (bilek roll = yaklaşma ekseni).
  Hepsi Feetech FT5330M, ±90°, 3.4 Nm.
- Kıskaç: tek servo (gerçekte j6, 0 = açık, 2.094 rad = 120° = kapalı) 4-çubukla iki taşıyıcıyı
  0..0.0301 m sürer (doğrusal değil: GRIPPER_MAP); açıkken pedler arası 60 mm, parmak uçları
  arası 27 mm (25 mm nesneler için). Kıskacın 90° döndürülmüş montajı CAD'den bilinçli sapmadır
  (bkz. scripts/mjcf_to_urdf.py). URDF'te servo eklemi yok; eylemdeki
  servo açısı kontrolcüde iki parmak hedefine çevrilir. Temas anında parmak durur, servo da
  durur; bu yüzden kıskaç state'i parmak konumundan geri hesaplanır.
- Eylem (pd_joint_pos, 6): [joint0..4 (rad), kıskaç servo açısı (rad)].
  Robot qpos (7): [joint0..4, finger_left, finger_right (m)]. Dönüşüm: robot_state().
"""

import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import sapien
import torch

from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import (
    PDJointPosController,
    PDJointPosControllerConfig,
    deepcopy_dict,
)
from mani_skill.agents.registration import register_agent
from mani_skill.utils.structs.actor import Actor
from gymnasium import spaces

_DEFAULT_URDF_PATH = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../assets/urdf/mahut_kol.urdf")
)

ARM_DOF = 5
GRIPPER_OPEN = 0.0                        # rad
GRIPPER_CLOSED = 2.0944                   # rad (MJCF j6 aralığı, 120°)
# j6 -> taşıyıcı kayması (m), MuJoCo'da 4-çubukla ölçüldü (scripts/mjcf_to_urdf.py çıktısı)
GRIPPER_MAP_RAD = np.linspace(0.0, GRIPPER_CLOSED, 13)
GRIPPER_MAP_M = np.array([0.0, 2.32626e-03, 5.10349e-03, 8.17795e-03, 1.14320e-02, 1.46792e-02, 1.78310e-02,
                          2.07396e-02, 2.33400e-02, 2.55797e-02, 2.74702e-02, 2.89849e-02, 3.01377e-02])
FINGER_TRAVEL = float(GRIPPER_MAP_M[-1])  # m, parmak başına (URDF limiti)
ARM_LIMIT = 1.5708                        # FT5330M ±90°
# FT5330M satıcı verisi, 7.4 V besleme (gerçek kol; 6 V: 2.82 Nm, 4.4 rad/s)
ARM_STALL_TORQUE = 3.43                   # Nm (35 kg·cm @ 7.4 V)
ARM_MAX_VEL = 5.45                        # rad/s (0.192 s/60° @ 7.4 V)
ACTION_DIM = ARM_DOF + 1
STATE_NAMES = ["joint0", "joint1", "joint2", "joint3", "joint4", "gripper"]


def _interp(x, xp, fp):
    if isinstance(x, torch.Tensor):
        return torch.as_tensor(np.interp(x.detach().cpu().numpy(), xp, fp), dtype=x.dtype, device=x.device)
    return np.interp(x, xp, fp)


def gripper_to_finger(angle):
    """Kıskaç servo açısı (rad) -> parmak kayması (m)."""
    return _interp(angle, GRIPPER_MAP_RAD, GRIPPER_MAP_M)


def finger_to_gripper(finger):
    """Parmak kayması (m) -> kıskaç servo açısı (rad); eşleme tekdüze artan."""
    return _interp(finger, GRIPPER_MAP_M, GRIPPER_MAP_RAD)


def robot_state(qpos):
    """Robot qpos (..., 7) -> kayıt/eylem şeması (..., 6): 5 kol + kıskaç servo açısı (rad)."""
    if isinstance(qpos, torch.Tensor):
        return torch.cat([qpos[..., :ARM_DOF], finger_to_gripper(qpos[..., ARM_DOF:ARM_DOF + 2].mean(-1, keepdim=True))], -1)
    q = np.asarray(qpos)
    return np.concatenate([q[..., :ARM_DOF], finger_to_gripper(q[..., ARM_DOF:ARM_DOF + 2].mean(-1, keepdims=True))], -1)


class GripperServoController(PDJointPosController):
    """Tek eylem (servo açısı, rad) -> iki parmağın ortak konum hedefi (m)."""

    def _initialize_action_space(self):
        self.single_action_space = spaces.Box(
            np.array([GRIPPER_OPEN], np.float32), np.array([GRIPPER_CLOSED], np.float32), dtype=np.float32
        )

    def _preprocess_action(self, action):
        return gripper_to_finger(super()._preprocess_action(action))


class GripperServoControllerConfig(PDJointPosControllerConfig):
    controller_cls = GripperServoController


class ServoArmController(PDJointPosController):
    """Servo modeli: iç hedef, komut sıçrasa bile komuta en çok max_vel hızla yaklaşır."""

    def set_action(self, action):
        prev = self._target_qpos.clone()
        super().set_action(action)
        step = self.config.max_vel / self._control_freq
        self._target_qpos = torch.clamp(self._target_qpos, prev - step, prev + step)
        if self.config.interpolate:
            self._step_size = (self._target_qpos - self._start_qpos) / self._sim_steps
        else:
            self.set_drive_targets(self._target_qpos)


@dataclass
class ServoArmControllerConfig(PDJointPosControllerConfig):
    max_vel: float = ARM_MAX_VEL
    controller_cls = ServoArmController


@register_agent()
class MahutRobot(BaseAgent):
    uid = "mahut_kol"
    urdf_path = _DEFAULT_URDF_PATH
    disable_self_collisions: bool = True

    urdf_config = dict(
        _materials=dict(gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)),
        link=dict(
            finger_left_link=dict(material="gripper", patch_radius=0.05, min_patch_radius=0.02),
            finger_right_link=dict(material="gripper", patch_radius=0.05, min_patch_radius=0.02),
        ),
    )

    keyframes = dict(
        zero=Keyframe(qpos=np.zeros(7, dtype=np.float32), pose=sapien.Pose(p=[0, 0, 0])),
    )

    arm_joint_names: List[str] = ["joint0", "joint1", "joint2", "joint3", "joint4"]
    gripper_joint_names: List[str] = ["finger_left", "finger_right"]
    ee_link_name: str = "link_gripper_center"

    # Kol: FT5330M stall tork sınırı + hız sınırı (ServoArmController); yüksek kazanç gerçek servonun
    # sert konum döngüsünü taklit eder; yerçekimi açık (bkz. _controller_configs). Parmak: parmak başına 10 N
    # sınırı (MJCF'teki 0.1146 Nm servo sınırı 4-çubuk kaldıracıyla parmakta ~3-7 N; doğrulanmadı).
    ARM_STIFFNESS = 400.0
    # 20 idi: yerçekimi açıkken PhysX TGS durağan kolda ~0.1 rad/s hayalet hız raporluyor, yüksek
    # sönüm buna karşı çalışıp 0.4-1.4° sarkma yaratıyordu. 5'te sarkma 0.1°, adım cevabında aşım yok.
    ARM_DAMPING = 5.0
    ARM_FORCE = ARM_STALL_TORQUE
    FINGER_STIFFNESS = 1000.0
    FINGER_DAMPING = 10.0
    FINGER_FORCE = 10.0

    @property
    def _controller_configs(self) -> Dict:
        arm = ServoArmControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.ARM_STIFFNESS,
            damping=self.ARM_DAMPING,
            force_limit=self.ARM_FORCE,
            normalize_action=False,
            interpolate=True,
        )
        gripper = GripperServoControllerConfig(
            self.gripper_joint_names,
            lower=None,
            upper=None,
            stiffness=self.FINGER_STIFFNESS,
            damping=self.FINGER_DAMPING,
            force_limit=self.FINGER_FORCE,
            normalize_action=False,
        )
        # balance_passive_force=False: kol linklerinde yerçekimi açık, servolar kolun ağırlığını taşır
        # (ManiSkill varsayılanı yerçekimini kapatır; gerçek kolda tork payını sim de görmeli).
        return deepcopy_dict(dict(pd_joint_pos=dict(arm=arm, gripper=gripper, balance_passive_force=False)))

    def _after_loading_articulation(self):
        super()._after_loading_articulation()
        self.finger1_link = self.robot.links_map["finger_left_link"]
        self.finger2_link = self.robot.links_map["finger_right_link"]
        self.tcp = self.robot.links_map[self.ee_link_name]

    @property
    def tcp_pos(self):
        return self.tcp.pose.p

    @property
    def tcp_pose(self):
        return self.tcp.pose

    def is_grasping(self, object: Actor, min_force: float = 0.5) -> torch.Tensor:
        l_forces = self.scene.get_pairwise_contact_forces(self.finger1_link, object)
        r_forces = self.scene.get_pairwise_contact_forces(self.finger2_link, object)
        return torch.logical_and(
            torch.linalg.norm(l_forces, axis=1) >= min_force, torch.linalg.norm(r_forces, axis=1) >= min_force
        )

    def is_static(self, threshold: float = 0.2) -> torch.Tensor:
        qvel = self.robot.get_qvel()[:, :ARM_DOF]
        return torch.max(torch.abs(qvel), dim=1)[0] <= threshold
