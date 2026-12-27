"""
Bölümün gidişi: hangi aşamalar geçildi, bölüm ne zaman bitti, başarısızsa neden.

Kayıt (teleop, scripted) ve değerlendirme aynı kuralı kullanır. Bölüm başarı görülünce bitmez: kıskaç
nesneden uzaklaşıp RETREAT_HOLD_STEPS adım bekleyince biter. Böylece geri çekilme veriye girer ve geri
çekilirken nesneyi devirmek başarı sayılmaz.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from mahut_kol.envs.multi_shape_task import SUCCESS_XY_TOLERANCE
from mahut_kol.robots.kinematics import get_kinematics

NEAR_OBJECT_M = 0.04      # kavrama noktası nesne merkezine bundan yakınsa kıskaç nesnenin yanındadır
RETREAT_HOLD_STEPS = 20   # kıskaç uzaklaştıktan sonra bölüm bu kadar adım daha sürer (20 Hz'de 1 s)
LIFTED_OBJECT_Z = 0.04    # tutulan nesnenin merkezi bunun üstündeyse masadan kalkmış sayılır (m)
DROP_HEIGHT_M = 0.02      # nesne hedef yüksekliğinin bundan fazla üstündeyken bırakıldıysa düşmüştür


class EpisodeProgress:
    """Her `env.step` sonrası `update(info)` çağrılır (tek ortam)."""

    def __init__(self, task):
        self.task = task  # unwrapped MultiShapeRelationalTask
        self.grasp_offset = np.array([get_kinematics().grasp_depth, 0.0, 0.0])  # TCP çerçevesinde
        self.steps = 0
        self.success = False  # son adımda
        self.success_step: Optional[int] = None  # ilk görüldüğü adım
        self.reached = self.grasped = self.lifted = self.at_target = False
        self._info: Dict[str, bool] = {}
        self._last_held_height = 0.0  # nesne en son tutulurken hedef yüksekliğine göre (m)
        self._retreated_steps = 0

    def gripper_distance(self) -> float:
        """Kavrama noktasının nesne merkezine uzaklığı (m)."""
        tcp = self.task.agent.tcp.pose.to_transformation_matrix()[0].cpu().numpy()
        grasp_point = tcp[:3, :3] @ self.grasp_offset + tcp[:3, 3]
        return float(np.linalg.norm(grasp_point - self._object_position()))

    def _object_position(self) -> np.ndarray:
        return self.task.get_manipulated_object().pose.p[0].cpu().numpy()

    def update(self, info: Dict[str, Any]) -> None:
        self.steps += 1
        self._info = {k: bool(info[k].item()) for k in ("is_grasped", "is_upright", "is_placed", "is_released")}
        self.success = bool(info["success"].item())
        if self.success and self.success_step is None:
            self.success_step = self.steps
        near = self.gripper_distance() < NEAR_OBJECT_M
        self.reached |= near
        self.at_target |= float(info["xy_distance_to_target"].item()) < SUCCESS_XY_TOLERANCE
        if self._info["is_grasped"]:
            object_z = float(self._object_position()[2])
            self.grasped = True
            self.lifted |= object_z > LIFTED_OBJECT_Z
            self._last_held_height = object_z - float(self.task.get_relational_target_position()[0, 2])
        self._retreated_steps = self._retreated_steps + 1 if self.success and not near else 0

    @property
    def finished(self) -> bool:
        return self._retreated_steps > RETREAT_HOLD_STEPS

    @property
    def steps_since_success(self) -> int:
        return 0 if self.success_step is None else self.steps - self.success_step

    def stages(self) -> Dict[str, bool]:
        """Bölüm boyunca en az bir kez ulaşılan aşamalar; `success` yalnızca bölüm sonuna bakar."""
        return {
            "reached": self.reached,
            "grasped": self.grasped,
            "lifted": self.lifted,
            "at_target": self.at_target,
            "placed": self.success_step is not None,
            "success": self.success,
        }

    def failure_reason(self) -> str:
        """Bölümün sonucu: "success" ya da takıldığı ilk aşama."""
        if self.success:
            return "success"
        if self.success_step is not None:
            return "disturbed_after_success"
        if not self.reached:
            return "not_reached"
        if not self.lifted:
            return "grasp_failed"
        if self._info["is_grasped"]:
            return "not_released"
        if self._last_held_height > DROP_HEIGHT_M:
            return "dropped_in_transport"
        if not self._info["is_upright"]:
            return "toppled"
        if not self._info["is_placed"]:
            return "placement_miss"
        return "not_settled" if self._info["is_released"] else "not_released"
