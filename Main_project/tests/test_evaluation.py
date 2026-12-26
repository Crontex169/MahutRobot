"""mahut-eval: LeRobot politikası sarmalayıcısı kolun eylem boyutuyla çalışmalı (lerobot gerekmez)."""

import sys
from types import SimpleNamespace
from unittest import mock

import torch

from mahut_kol.evaluation import LeRobotPolicy
from mahut_kol.robots.mahut_robot import ACTION_DIM, ARM_DOF


class _ConstantPolicy:
    @classmethod
    def from_pretrained(cls, ckpt, config):
        return cls()

    def to(self, device):
        return self

    def eval(self):
        return self

    def select_action(self, batch):
        return torch.full((1, ACTION_DIM), 0.5)


def test_policy_step_returns_action_and_tracks_range():
    cfg = SimpleNamespace(type="act", device="cpu", input_features={})
    fake_lerobot = {
        "lerobot.configs.policies": SimpleNamespace(PreTrainedConfig=SimpleNamespace(from_pretrained=lambda ckpt: cfg)),
        "lerobot.policies.factory": SimpleNamespace(
            get_policy_class=lambda kind: _ConstantPolicy,
            make_pre_post_processors=lambda *args, **kwargs: (lambda batch: batch, lambda action: action),
        ),
    }
    with mock.patch.dict(sys.modules, fake_lerobot):
        policy = LeRobotPolicy("yok", None, {})
    policy.instruction = "put the red cube to the left of the blue cube"
    image = {"rgb": torch.zeros(1, 224, 224, 3, dtype=torch.uint8)}
    obs = {"sensor_data": {"front": image, "wrist": image}, "agent": {"qpos": torch.zeros(1, ARM_DOF + 2)}}
    assert policy.act(obs, env=None).shape == (1, ACTION_DIM)
    assert policy.stats()["action_max"] == [0.5] * ACTION_DIM
