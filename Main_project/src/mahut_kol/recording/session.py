"""
Kayıt oturumu: ortam kurulumu ve bölüm döngüsü. Operatör arayüzü ve hedef işareti: `ui.py`.
`mahut-record` ve `mahut-generate` tarafından paylaşılır.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

import numpy as np

from mahut_kol.envs.episode_progress import EpisodeProgress
from mahut_kol.envs.multi_shape_task import DEFAULT_MAX_EPISODE_STEPS, ENV_ID
from mahut_kol.recording.ui import Overlay

# Tohum = sahne. Kayıt tohumları bunun altında, `mahut-eval` tohumları üstünde kalır: model eğitimde
# gördüğü sahneyle sınanmaz.
EVAL_SEED_BASE = 1_000_000_000


def make_env(max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS, render_backend: Optional[str] = None, **kw):
    import gymnasium as gym

    import mahut_kol.envs  # noqa: F401

    kwargs = dict(
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        reward_mode="sparse",
        max_episode_steps=max_episode_steps,
    )
    if render_backend:
        kwargs["render_backend"] = render_backend
    kwargs.update(kw)
    return gym.make(ENV_ID, **kwargs)


@dataclass
class EpisodeResult:
    progress: EpisodeProgress
    frames: List[Dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0
    aborted: Optional[str] = None  # "reset" | "quit" | None

    @property
    def steps(self) -> int:
        return self.progress.steps

    @property
    def success(self) -> bool:
        """Bölüm sonunda, kıskaç geri çekildikten sonra."""
        return self.progress.success

    @property
    def success_step(self) -> Optional[int]:
        """Başarının ilk görüldüğü adım."""
        return self.progress.success_step


# ---------------------------------------------------------------------------
# Bölüm döngüsü
# ---------------------------------------------------------------------------


def _update_ui(ui, obs, status: str, success: bool, overlay: Optional[Overlay]) -> Set[str]:
    """Pencereyi yeniler, basılan tuş olaylarını döner. `overlay` yalnızca varsa geçirilir:
    bu parametreyi tanımayan arayüzler de kullanılabilsin."""
    if overlay:
        return ui.update(obs, status, success, overlay=overlay)
    return ui.update(obs, status, success)


def _requested_abort(events: Set[str]) -> Optional[str]:
    if "quit" in events:
        return "quit"
    if "discard" in events or "reset" in events:
        return "reset"
    return None


def wait_for_start(
    obs,
    actions,
    ui=None,
    poll_s: float = 0.05,
    timeout_s: Optional[float] = None,
    overlay: Optional[Overlay] = None,
) -> str:
    """
    Bölümden önce operatörü bekler; simülasyon adımlanmaz (sahne sabit, kare kaydedilmez).
    Döner: "start" (actions.ready() oldu), "reset" (yeni sahne istendi), "quit" ya da "timeout".
    """
    ready = getattr(actions, "ready", lambda: True)  # eski/duck-typed kaynaklar: hemen başla
    start_hint = getattr(actions, "start_hint", lambda: "")
    wait_started = time.time()
    last_hint = None
    while True:
        if ready():
            return "start"
        hint = start_hint()
        if hint != last_hint and ui is None:
            print(f"⏳ {hint}", flush=True)
        last_hint = hint
        events: Set[str] = set()
        if ui is not None:
            events |= _update_ui(ui, obs, f"⏳ {hint}", False, overlay)
        events |= actions.poll_events()
        abort = _requested_abort(events)
        if abort:
            return abort
        if timeout_s is not None and time.time() - wait_started > timeout_s:
            return "timeout"
        time.sleep(poll_s)


def run_episode(
    env,
    obs,
    act_fn: Callable[[np.ndarray], np.ndarray],
    frame_fn: Callable[[Any, np.ndarray], Dict[str, Any]],
    max_steps: int,
    ui=None,
    status_fn: Optional[Callable[[], str]] = None,
    events_fn: Optional[Callable[[], Set[str]]] = None,
    on_success: Optional[Callable[[int], None]] = None,
    realtime_hz: Optional[float] = None,
    overlay_fn: Optional[Callable[[], Overlay]] = None,
    push_fn: Callable[[np.ndarray], np.ndarray] = lambda action: action,
) -> EpisodeResult:
    """
    Gözlem -> eylem -> kare kaydı -> env.step döngüsü. Kare, eylemden ÖNCEKİ gözlem ile o
    gözlemde verilen eylemi eşler (LeRobot kuralı). Başarıdan sonra kıskaç nesneden
    uzaklaşana kadar sürer (`EpisodeProgress.finished`); `on_success` başarı ilk görüldüğünde çağrılır.
    `push_fn` kola giden hedefi bozar; kareye bozulmamış hedef girer.
    """
    import torch

    progress = EpisodeProgress(env.unwrapped)
    res = EpisodeResult(progress)
    episode_started = time.time()
    robot = env.unwrapped.agent.robot
    step_period = 1.0 / realtime_hz if realtime_hz else 0.0
    for _ in range(max_steps):
        step_started = time.time()
        qpos = robot.get_qpos()[0].cpu().numpy()
        action = np.asarray(act_fn(qpos), dtype=np.float32)
        res.frames.append(frame_fn(obs, action))
        obs, _, _, truncated, info = env.step(torch.as_tensor(push_fn(action)))
        progress.update(info)
        events: Set[str] = set()
        if ui is not None:
            overlay = overlay_fn() if overlay_fn else None
            events |= _update_ui(ui, obs, status_fn() if status_fn else "", progress.success, overlay)
        if events_fn is not None:
            events |= events_fn()
        res.aborted = _requested_abort(events)
        if res.aborted:
            break
        if on_success and progress.success_step == progress.steps:
            on_success(progress.steps)
        if progress.finished:
            break
        if bool(truncated.item() if hasattr(truncated, "item") else truncated):
            break
        if step_period:
            remaining = step_period - (time.time() - step_started)
            if remaining > 0:
                time.sleep(remaining)
    res.duration_s = time.time() - episode_started
    return res
