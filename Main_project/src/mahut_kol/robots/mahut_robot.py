"""
MahutRobot: yeni MahutKol (5-DOF + tek servolu paralel kıskaç) için ManiSkill 3 BaseAgent.

Eklem adları ve sayısı, limitler, servo sınırları ve kıskaç tablosu `robots/kinematics.py` üzerinden
URDF ve yanındaki JSON'dan okunur; aşağıdaki sayılar bugünkü kolu anlatır.

- Kol: joint0 (taban yaw), joint1-3 (paralel pitch), joint4 (bilek roll = yaklaşma ekseni).
  Hepsi Feetech FT5330M, ±90°, 3.4 Nm.
- Kıskaç: tek servo (gerçekte j6, 0 = açık, 2.094 rad = 120° = kapalı) 4-çubukla iki taşıyıcıyı
  0..0.0301 m sürer (doğrusal değil: GRIPPER_MAP_*); açıkken pedler arası 60 mm, parmak uçları
  arası 27 mm (25 mm nesneler için). Kıskacın 90° döndürülmüş montajı CAD'den bilinçli sapmadır
  (bkz. scripts/mjcf_to_urdf.py). URDF'te servo eklemi yok; eylemdeki
  servo açısı kontrolcüde iki parmak hedefine çevrilir. Temas anında parmak durur, servo da
  durur; bu yüzden kıskaç state'i parmak konumundan geri hesaplanır.
- Eylem (pd_joint_pos, 6): [joint0..4 (rad), kıskaç servo açısı (rad)].
  Robot qpos (7): [joint0..4, finger_left, finger_right (m)]. Dönüşüm: robot_state().
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence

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

from mahut_kol.robots.kinematics import TCP_LINK, get_kinematics

ARM = get_kinematics()
ARM_DOF = len(ARM.arm_joints)
ARM_LOWER, ARM_UPPER = ARM.q_min, ARM.q_max  # rad, eklem başına
ARM_MAX_VEL = ARM.max_velocity  # rad/s, eklem başına
GRIPPER_MAP_RAD = ARM.gripper_servo_rad  # kıskaç servo açısı -> parmak kayması tablosu
GRIPPER_MAP_M = ARM.gripper_finger_m
GRIPPER_OPEN = float(GRIPPER_MAP_RAD[0])  # rad
GRIPPER_CLOSED = float(GRIPPER_MAP_RAD[-1])  # rad
FINGER_TRAVEL = float(GRIPPER_MAP_M[-1])  # m, parmak başına
ACTION_DIM = ARM_DOF + 1
STATE_NAMES = [*ARM.arm_joints, "gripper"]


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
    """Robot qpos (kol eklemleri + 2 parmak) -> kayıt/eylem şeması (kol eklemleri + kıskaç servo açısı, rad)."""
    if isinstance(qpos, torch.Tensor):
        return torch.cat([qpos[..., :ARM_DOF], finger_to_gripper(qpos[..., ARM_DOF:ARM_DOF + 2].mean(-1, keepdim=True))], -1)
    q = np.asarray(qpos)
    return np.concatenate([q[..., :ARM_DOF], finger_to_gripper(q[..., ARM_DOF:ARM_DOF + 2].mean(-1, keepdims=True))], -1)


class GripperServoController(PDJointPosController):
    """Tek eylem (servo açısı, rad) -> birlikte hareket eden iki parmağın ortak konum hedefi (m).

    Gerçek kıskaçta tek servo iki parmağı 4-çubukla birlikte sürer. Burada iki ayrı eklem olduklarından her
    sim adımında hedef, parmakların ortak konumundan en çok sürücünün doyduğu mesafe (kuvvet sınırı / sertlik)
    kadar ötede tutulur: sıkma kuvveti sınırda kalır, ortak konumdan ayrılan parmak tam sertlikle geri çekilir.
    """

    def _initialize_action_space(self):
        self.single_action_space = spaces.Box(
            np.array([GRIPPER_OPEN], np.float32), np.array([GRIPPER_CLOSED], np.float32), dtype=np.float32
        )

    def _preprocess_action(self, action):
        return gripper_to_finger(super()._preprocess_action(action))

    def before_simulation_step(self):
        super().before_simulation_step()
        common = self.qpos.mean(-1, keepdim=True)
        reach = self.config.force_limit / self.config.stiffness
        self.set_drive_targets(common + torch.clamp(self._target_qpos - common, -reach, reach))


class GripperServoControllerConfig(PDJointPosControllerConfig):
    controller_cls = GripperServoController


class ServoArmController(PDJointPosController):
    """Servo modeli: iç hedef, komut sıçrasa bile komuta en çok max_vel hızla yaklaşır."""

    def set_action(self, action):
        prev = self._target_qpos.clone()
        super().set_action(action)
        step = prev.new_tensor(np.asarray(self.config.max_vel) / self._control_freq)
        self._target_qpos = torch.clamp(self._target_qpos, prev - step, prev + step)
        if self.config.interpolate:
            self._step_size = (self._target_qpos - self._start_qpos) / self._sim_steps
        else:
            self.set_drive_targets(self._target_qpos)


@dataclass
class ServoArmControllerConfig(PDJointPosControllerConfig):
    max_vel: Sequence[float] = tuple(ARM_MAX_VEL)
    controller_cls = ServoArmController


@register_agent()
class MahutRobot(BaseAgent):
    uid = "mahut_kol"
    urdf_path = ARM.urdf_path
    disable_self_collisions: bool = True

    urdf_config = dict(
        _materials=dict(gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)),
        link={j.child: dict(material="gripper", patch_radius=0.05, min_patch_radius=0.02) for j in ARM.fingers},
    )

    keyframes = dict(
        zero=Keyframe(qpos=np.zeros(ARM_DOF + 2, dtype=np.float32), pose=sapien.Pose(p=[0, 0, 0])),
    )

    arm_joint_names: List[str] = list(ARM.arm_joints)
    gripper_joint_names: List[str] = [j.name for j in ARM.fingers]
    ee_link_name: str = TCP_LINK

    # Kol: FT5330M stall tork sınırı + hız sınırı (ServoArmController); yüksek kazanç gerçek servonun
    # sert konum döngüsünü taklit eder; yerçekimi açık (bkz. _controller_configs). Tork, hız ve parmak
    # kuvveti sınırları URDF'ten gelir.
    ARM_STIFFNESS = 400.0
    # 20 idi: yerçekimi açıkken PhysX TGS durağan kolda ~0.1 rad/s hayalet hız raporluyor, yüksek
    # sönüm buna karşı çalışıp 0.4-1.4° sarkma yaratıyordu. 5'te sarkma 0.1°, adım cevabında aşım yok.
    ARM_DAMPING = 5.0
    ARM_FORCE = ARM.max_torque
    # Taşırken iki parmak arasındaki farkı 1 mm altında tutan sertlik ve ona göre kritik sönüm
    FINGER_STIFFNESS = 10000.0
    FINGER_DAMPING = 35.0
    FINGER_FORCE = ARM.fingers[0].effort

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
        self.finger1_link, self.finger2_link = (self.robot.links_map[j.child] for j in ARM.fingers)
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
