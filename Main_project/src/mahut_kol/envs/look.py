"""
Görüntü çeşitliliği: ışık, gölge, masa, zemin ve kamera yerleşimi bölümden bölüme değişir.

Hep aynı ışıkta ve aynı masada eğitilen model gerçek kameradaki görüntüyü tanımayabilir. Buradaki hiçbir ayar
fiziği, nesneleri ya da görevi değiştirmez. Kullanım: `env.reset(options={..., "look_seed": n})`; anahtar
verilmezse standart görünüm geri gelir. Aynı tohum hep aynı görünümü verir.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import sapien
from transforms3d.euler import euler2quat

# Kamera başına en büyük kayma (m): tepe kamerası elle yerleştirilir, bilek kamerası kıskaca vidalıdır
CAMERA_SHIFT = {"top": 0.02, "wrist": 0.003}
CAMERA_TURN_DEG = 2.0  # her eksende en büyük dönme
CAMERA_ZOOM = 0.03  # görüş açısının en büyük oransal değişimi
SHADOW_HALF_SIZE = 1.0  # m: gölge haritasının kapsadığı alan
TEXTURES = ("base_color_texture", "normal_texture", "roughness_texture")  # desen bunlardan gelir


@dataclass(frozen=True)
class CameraOffset:
    shift: np.ndarray  # m, kameranın kendi eksenlerinde
    turn: np.ndarray  # rad, kameranın kendi eksenlerinde
    zoom: float


@dataclass(frozen=True)
class Look:
    ambient: np.ndarray  # ışık renkleri: 1 = standart yönlü ışığın parlaklığı
    fill: np.ndarray  # tepeden gelen ışık
    sun: np.ndarray  # yandan gelen ışık
    sun_direction: np.ndarray
    shadow: bool
    table: np.ndarray  # masa rengi, 0-1
    wood: Optional[float]  # ahşap dokusunun masa rengine boyanma oranı; None = düz renkli masa
    floor: np.ndarray
    cameras: Dict[str, CameraOffset]


def sample_look(seed: int) -> Look:
    rng = np.random.default_rng(seed)
    warmth = rng.uniform(-0.12, 0.12)
    light = rng.uniform(0.65, 1.35) * np.array([1 + warmth, 1.0, 1 - warmth])
    azimuth = rng.uniform(0, 2 * np.pi)
    lean = rng.uniform(0.3, 1.5)
    return Look(
        ambient=0.3 * light * rng.uniform(0.7, 1.4),
        fill=light * rng.uniform(0.3, 1.2),
        sun=light * rng.uniform(0.5, 1.3),
        sun_direction=np.array([lean * np.cos(azimuth), lean * np.sin(azimuth), -1.0]),
        shadow=bool(rng.random() < 0.7),
        table=_pale_colour(rng),
        wood=float(rng.random()) if rng.random() < 0.5 else None,
        floor=_pale_colour(rng),
        cameras={name: _camera_offset(rng, shift) for name, shift in CAMERA_SHIFT.items()},
    )


def _pale_colour(rng) -> np.ndarray:
    """Her tonda ama soluk renk: canlı renkli nesneler masadan ayırt edilebilsin."""
    return np.array(colorsys.hsv_to_rgb(rng.random(), rng.uniform(0, 0.3), rng.uniform(0.25, 0.95)))


def _camera_offset(rng, shift: float) -> CameraOffset:
    turn = np.radians(CAMERA_TURN_DEG)
    return CameraOffset(rng.uniform(-shift, shift, 3), rng.uniform(-turn, turn, 3), rng.uniform(-CAMERA_ZOOM, CAMERA_ZOOM))


class SceneLook:
    """Kurulu sahnenin standart görünümünü saklar, istenen görünümü uygular ve geri getirir."""

    def __init__(self, env):
        if env.num_envs > 1:
            raise ValueError("look_seed yalnızca tek ortamda (num_envs=1) kullanılabilir")
        self.scene = env.scene
        self.standard_ambient = env.scene.ambient_light
        self.standard_sun, fill = [e for e in self._sapien.entities if e.name == "directional_light"]
        self.sun = self.standard_sun
        self.fill = fill.find_component_by_type(sapien.render.RenderDirectionalLightComponent)
        self.standard_fill = self.fill.color
        self.table = [_Surface(material) for material in _textured_materials(env.table_scene.table)]
        self.floor = [_Surface(material) for material in _textured_materials(env.table_scene.ground)]
        self.cameras = {
            name: (sensor.camera, sensor.camera.get_local_pose().sp, sensor.camera.fovy)
            for name, sensor in env._sensors.items() if name in CAMERA_SHIFT
        }

    @property
    def _sapien(self) -> sapien.Scene:
        return self.scene.sub_scenes[0]

    def apply(self, seed: Optional[int]) -> None:
        if seed is None:
            self._restore()
            return
        look = sample_look(seed)
        self.scene.set_ambient_light(look.ambient.tolist())
        self.fill.color = look.fill
        self._set_sun(_directional_light(look.sun_direction, look.sun, look.shadow))
        for surface in self.table:
            surface.paint(look.table, look.wood)
        for surface in self.floor:
            surface.paint(look.floor)
        for name, (camera, pose, fov) in self.cameras.items():
            offset = look.cameras[name]
            _move_camera(camera, pose * sapien.Pose(offset.shift, euler2quat(*offset.turn)), fov * (1 + offset.zoom))

    def _restore(self) -> None:
        self.scene.set_ambient_light(self.standard_ambient)
        self.fill.color = self.standard_fill
        self._set_sun(self.standard_sun)
        for surface in self.table + self.floor:
            surface.restore()
        for camera, pose, fov in self.cameras.values():
            _move_camera(camera, pose, fov)

    def _set_sun(self, entity: sapien.Entity) -> None:
        """Gölge sahnedeki bir ışıkta sonradan açılamaz; bu yüzden ışık değiştirilir."""
        self._sapien.remove_entity(self.sun)
        self._sapien.add_entity(entity)
        self.sun = entity


class _Surface:
    """Dokulu bir malzeme ve onun standart hâli.

    Düz renk de tek renkli dokuyla verilir: çizici, dokusu kaldırılan malzemenin yeni rengini hemen kullanmıyor.
    """

    def __init__(self, material):
        self.material = material
        self.standard = {name: getattr(material, name) for name in TEXTURES}
        self.pixels = self.standard["base_color_texture"].download()
        self.smooth = {name: _flattened(texture) for name, texture in self.standard.items()}

    def paint(self, colour: np.ndarray, texture_mix: Optional[float] = None) -> None:
        """Düz renge ya da (texture_mix verilirse) dokusunu koruyarak o oranda `colour`a boyar."""
        if texture_mix is None:
            self._set(self.smooth)
            pixels = np.full((4, 4, 4), [*(255 * colour), 255], dtype=np.uint8)
        else:
            self._set(self.standard)
            rgb = self.pixels[..., :3].astype(np.float32)
            grain = rgb.mean(axis=2, keepdims=True)
            painted = grain / grain.mean() * colour.astype(np.float32) * 255
            pixels = self.pixels.copy()
            pixels[..., :3] = np.clip((1 - texture_mix) * rgb + texture_mix * painted, 0, 255)
        self.material.base_color_texture = _texture_like(self.standard["base_color_texture"], pixels)

    def restore(self) -> None:
        self._set(self.standard)

    def _set(self, textures: dict) -> None:
        for name, texture in textures.items():
            setattr(self.material, name, texture)


def _flattened(texture):
    """Aynı ortalamada desensiz doku."""
    if texture is None:
        return None
    pixels = texture.download()
    return _texture_like(texture, np.full((4, 4, 4), pixels.mean(axis=(0, 1)), dtype=np.uint8))


def _texture_like(texture, pixels: np.ndarray):
    return sapien.render.RenderTexture2D(
        pixels, texture.format, texture.mipmap_levels, texture.filter_mode, texture.address_mode, texture.is_srgb
    )


def _textured_materials(actor) -> list:
    body = actor._objs[0].find_component_by_type(sapien.render.RenderBodyComponent)
    materials = [part.material for shape in body.render_shapes for part in shape.parts]
    return [material for material in materials if material.base_color_texture is not None]


def _directional_light(direction: np.ndarray, colour: np.ndarray, shadow: bool) -> sapien.Entity:
    entity = sapien.Entity()
    entity.name = "directional_light"
    light = sapien.render.RenderDirectionalLightComponent()
    entity.add_component(light)  # ışığın pozu ancak bir varlığa eklenince ayarlanabilir
    light.color = colour
    light.shadow = shadow
    light.shadow_near, light.shadow_far = -10.0, 10.0
    light.shadow_half_size = SHADOW_HALF_SIZE
    light.pose = sapien.Pose(q=sapien.math.shortest_rotation([1, 0, 0], direction / np.linalg.norm(direction)))
    return entity


def _move_camera(camera, pose: sapien.Pose, fov: float) -> None:
    camera.set_local_pose(pose)
    camera.set_fovy(fov)
    camera._cached_intrinsic_matrix = None  # ManiSkill görüş açısı değişince bunu yenilemiyor
