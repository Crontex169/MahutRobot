"""
Kolun Denavit-Hartenberg tablosunu ve çizimlerini URDF'ten üretir: `docs/DH.md` ve `docs/dh/`.

Kol değişince yeniden çalıştırın; tablo da çizimler de yeni ölçülerle yazılır.

    python scripts/dh_parameters.py
    MAHUT_URDF=/yol/deneme.urdf python scripts/dh_parameters.py --out /tmp/deneme   # bugünkü belgeyi ezmeden
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sapien
from mani_skill.utils import sapien_utils
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Arc

from mahut_kol.robots.dh import DHModel, dh_model
from mahut_kol.robots.kinematics import MahutKinematics, get_kinematics

DOCS = Path(__file__).resolve().parents[1] / "docs"
X_COLOR, Z_COLOR, INK = "#c62828", "#1553b5", "#18181b"
SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
HALO = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)


def sub(letter: str, i: int) -> str:
    return letter + str(i).translate(SUBSCRIPT)


def number(value: float, digits: int = 1) -> str:
    """Yuvarlanmış sayı, Türkçe ondalık virgülle; -0 yazılmaz."""
    return f"{round(value, digits) + 0.0:.{digits}f}".replace(".", ",").replace("-", "−")


class ArmView:
    """Kolun q = 0 duruşundaki görüntüsü ve dünya noktalarının o görüntüdeki yeri."""

    def __init__(self, K: MahutKinematics, eye, target, fov_deg: float, size):
        scene = sapien.Scene()
        scene.set_ambient_light([0.55, 0.55, 0.55])
        scene.add_directional_light([-0.4, 0.8, -1.0], [1.6, 1.6, 1.6])
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        robot = loader.load(K.urdf_path)
        robot.set_root_pose(sapien.Pose(K.base_pos))
        robot.set_qpos(np.zeros(robot.dof))
        camera = scene.add_camera("view", *size, np.deg2rad(fov_deg), 0.01, 100)
        camera.entity.set_pose(sapien_utils.look_at(eye, target).sp)
        scene.update_render()
        camera.take_picture()
        on_robot = camera.get_picture("Segmentation")[..., 1:2] > 0
        self.image = np.where(on_robot, np.clip(camera.get_picture("Color")[..., :3], 0, 1), 1.0)
        rows, columns = np.nonzero(on_robot[..., 0])
        self.box = columns.min(), columns.max(), rows.min(), rows.max()  # kolun görüntüdeki sınırları, piksel
        self.projection = camera.get_intrinsic_matrix() @ camera.get_extrinsic_matrix()[:3]

    def pixel(self, point) -> np.ndarray:
        u, v, w = self.projection @ np.append(point, 1.0)
        return np.array([u / w, v / w])


def label(ax, at, text, color=INK, size=13, **kwargs):
    ax.text(*at, text, color=color, fontsize=size, ha="center", va="center", bbox=HALO, zorder=9, **kwargs)


def arrow(ax, start, end, color, width=2.6, style="-|>"):
    ax.annotate("", end, start, zorder=7, annotation_clip=False,
                arrowprops=dict(arrowstyle=style, color=color, lw=width, shrinkA=0, shrinkB=0, mutation_scale=16))


def draw_frames(K: MahutKinematics, model: DHModel):
    """Çerçeveler kolun üzerinde: z eksenleri dönme eksenleri, x eksenleri ortak dikmeler."""
    frames = model.frames(np.zeros(len(model.rows)))
    points = np.array([frame[:3, 3] for frame in frames])
    center, extent = (points.min(0) + points.max(0)) / 2, np.ptp(points, axis=0).max()
    view = ArmView(K, center + extent * np.array([2.6, -6.0, 2.4]), center, 15.5, (1500, 1500))
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    ax.imshow(view.image, alpha=0.45)
    ax.axis("off")
    ax.plot(*np.array([view.pixel(point) for point in points]).T, color=INK, lw=2, ls=(0, (4, 3)), zorder=5)
    length, tips = extent * 0.2, []
    for i, frame in enumerate(frames):
        origin = view.pixel(frame[:3, 3])
        for column, letter, color in ((0, "x", X_COLOR), (2, "z", Z_COLOR)):
            tip = view.pixel(frame[:3, 3] + length * frame[:3, column])
            arrow(ax, origin, tip, color)
            tips.append(tip)
            label(ax, tip + (tip - origin) / np.linalg.norm(tip - origin) * 30, sub(letter, i), color, 17)
        ax.plot(*origin, "o", color=INK, ms=7, zorder=8)
    left, right, top, bottom = view.box
    low, high = np.minimum(np.min(tips, axis=0), [left, top]), np.maximum(np.max(tips, axis=0), [right, bottom])
    ax.set(xlim=(low[0] - 70, high[0] + 70), ylim=(high[1] + 70, low[1] - 70))
    axes = [f"{sub('z', i)}: {row.joint}" for i, row in enumerate(model.rows)] + [f"{sub('z', len(model.rows))}: uç"]
    ax.set_title("DH çerçeveleri, bütün eklemler 0°", fontsize=17, loc="left", pad=30)
    ax.text(0, 1.012, "Dönme eksenleri:  " + "   ".join(axes), color=Z_COLOR, fontsize=12, transform=ax.transAxes)
    return fig


def draw_dimensions(K: MahutKinematics, model: DHModel):
    """Ölçekli yan görünüş (x-z düzlemi, mm): d, a ve teta kaymaları."""
    frames = [frame.copy() for frame in model.frames(np.zeros(len(model.rows)))]
    side = np.array([[1000.0, 0, 0], [0, 0, 1000.0]])  # dünya (m) -> çizim düzlemi (mm)
    points = np.array([side @ frame[:3, 3] for frame in frames])
    center, extent = (points.min(0) + points.max(0)) / 2, np.ptp(points, axis=0).max()
    middle = np.array([center[0] / 1000, 0, center[1] / 1000])
    distance = 20.0  # m: uzaktan dar açıyla bakınca görüntü paralel izdüşüme yaklaşır
    fov = 2 * np.degrees(np.arctan(extent * 0.85 / 1000 / distance))
    view = ArmView(K, middle - [0, distance, 0], middle, fov, (1500, 1500))
    low, high = view.pixel(middle), view.pixel(middle + [0.1, 0, 0.1])
    scale = 100 / (high[0] - low[0])  # mm/piksel, çerçevelerin durduğu düzlemde
    half = view.image.shape[0] / 2 * scale
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    ax.imshow(view.image, alpha=0.3, extent=[center[0] - half, center[0] + half, center[1] - half, center[1] + half])
    ax.set_aspect("equal")
    for i, (row, frame, after) in enumerate(zip(model.rows, frames, frames[1:]), start=1):
        x, z = side @ after[:3, 0] / 1000, side @ frame[:3, 2] / 1000
        start, end = side @ frame[:3, 3], side @ after[:3, 3]
        corner = start + 1000 * row.d * z
        for name, value, begin, stop in (("d", row.d, start, corner), ("a", row.a, corner, end)):
            if abs(value) > 1e-4:
                ax.plot(*zip(begin, stop), color=INK, lw=3, zorder=5)
                along = (stop - begin) / np.linalg.norm(stop - begin)
                across = np.array([-along[1], along[0]])
                clear = 8 + 20 * abs(across[0])  # yazı yatay olduğu için dik çizgiden daha uzakta durur
                label(ax, (begin + stop) / 2 + across * clear, f"{sub(name, i)} = {number(1000 * value)}")
        x_before = side @ frame[:3, 0] / 1000
        if abs(row.offset) > 1e-3:
            angles = np.degrees([np.arctan2(x_before[1], x_before[0]), np.arctan2(x[1], x[0])])
            ax.plot(*zip(start, start + 45 * x_before), color=X_COLOR, lw=1, ls=":", zorder=4)
            ax.add_patch(Arc(start, 60, 60, theta1=min(angles), theta2=max(angles), color=X_COLOR, lw=1.6, zorder=6))
            bisector = np.radians(angles.mean())
            label(ax, start + [54, 40] * np.array([np.cos(bisector), np.sin(bisector)]),
                  f"{sub('θ', i)} = {number(np.degrees(row.offset), 0)}°", X_COLOR)
    for i, (frame, at) in enumerate(zip(frames, points)):
        ax.plot(*at, "o", color="white", mec=Z_COLOR, mew=2, ms=13, zorder=8)
        toward = -frame[1, 2]  # z ekseni bakana doğruysa nokta, bakandan öteye ise çarpı
        if abs(toward) > 0.5:
            ax.plot(*at, "o" if toward > 0 else "x", color=Z_COLOR, ms=5 if toward > 0 else 8, mew=2, zorder=9)
    left, right, top, bottom = view.box
    ax.set(xlim=(center[0] - half + left * scale - 15, center[0] - half + right * scale + 25),
           ylim=(center[1] + half - bottom * scale - 10, center[1] + half - top * scale + 30))
    ax.set_title("Yan görünüş, mm, bütün eklemler 0°", fontsize=17, loc="left", pad=30)
    ax.text(0, 1.012, "Dönme ekseni:  nokta = bize doğru,  çarpı = bizden öteye,  boş = sayfa düzleminde",
            color=Z_COLOR, fontsize=12, transform=ax.transAxes)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def table(rows, head: str) -> str:
    lines = [head, "|---|---|---:|---:|---:|---:|"]
    for i, row in enumerate(rows, start=1):
        offset = number(np.degrees(row.offset))
        theta = sub("q", i) + ("" if offset == "0,0" else f" {'−' if offset[0] == '−' else '+'} {offset.lstrip('−')}°")
        lines.append(f"| {i} | `{row.joint}` | {theta} | {number(1000 * row.d, 2)} | {number(1000 * row.a, 2)} "
                     f"| {number(np.degrees(row.alpha))}° |")
    return "\n".join(lines)


def matrix(T: np.ndarray) -> str:
    return "\n".join("  ".join(f"{value + 0.0:8.4f}" for value in row) for row in np.round(T, 4))


def document(K: MahutKinematics, model: DHModel) -> str:
    n = len(model.rows)
    tip = ", ".join(f"{axis} = {number(1000 * v, 2)}" for axis, v in zip("xyz", model.fk(np.zeros(n))[:3, 3]))
    limits = ", ".join(f"{sub('q', i)}: {number(np.degrees(low), 0)}°…{number(np.degrees(high), 0)}°"
                       for i, (low, high) in enumerate(zip(K.q_min, K.q_max), start=1))
    return f"""# Denavit–Hartenberg parametreleri

> Bu dosyayı ve çizimleri `python scripts/dh_parameters.py` URDF'ten üretir; elle düzenlemeyin, kol değişince
> yeniden çalıştırın. Hesap: `src/mahut_kol/robots/dh.py`.

## Tablo (klasik düzen)

{table(model.rows, "| i | Eklem | θᵢ | dᵢ (mm) | aᵢ (mm) | αᵢ |")}

`qᵢ`, motorun URDF'teki açısıdır (radyan, 0 = çizimdeki duruş). Sınırlar: {limits}.

Her satır bir dönüşümdür, uç bunların çarpımıdır:

```text
Aᵢ = Rz(θᵢ) · Tz(dᵢ) · Tx(aᵢ) · Rx(αᵢ)          uç = {" · ".join(sub("A", i) for i in range(1, n + 1))}
```

## Çizimler

![Kolun üzerinde DH çerçeveleri](dh/cerceveler.png)

![Ölçülü yan görünüş](dh/olculer.png)

İki çizim tek dosyada, yazdırmaya uygun: [`dh/dh_cizimler.pdf`](dh/dh_cizimler.pdf)

## Okurken

- `zᵢ₋₁`, i. eklemin dönme eksenidir. `xᵢ`, iki komşu eksenin ortak dikmesi boyuncadır.
- Çerçeveler motorların üzerinde değil, eksenlerin üzerindedir: paralel eksenlerde yer serbesttir, `d = 0`
  olan yer seçildi.
- Negatif `a`, sonraki eksenin `xᵢ`nin ters yönünde kaldığını söyler. Bu seçim açı kaymalarını 90°'yi aşmayacak
  biçimde tutar.
- `α = 180°`, ardışık iki paralel motorun artı yönlerinin birbirine ters olmasındandır.
- Son çerçevenin `z`si kıskacın yaklaşma yönüdür. URDF'in uç çerçevesine (`link_gripper_center`, yaklaşma = x)
  geçmek için sonuç sabit `tool` matrisiyle çarpılır.

Sağlama: bütün eklemler 0 iken uç {tip} mm noktasındadır (tabanın merkezi 0, 0, 0).

`tool`:

```text
{matrix(model.tool)}
```

## Craig (değiştirilmiş) düzeni

Aynı sayılar; `a` ve `α` bir satır aşağı kayar. `Tᵢ = Rx(αᵢ₋₁) · Tx(aᵢ₋₁) · Rz(θᵢ) · Tz(dᵢ)`

{table(model.modified_rows(), "| i | Eklem | θᵢ | dᵢ (mm) | aᵢ₋₁ (mm) | αᵢ₋₁ |")}

## Kodda kullanım

```python
from mahut_kol.robots.dh import dh_model
from mahut_kol.robots.kinematics import get_kinematics

model = dh_model(get_kinematics())
model.rows      # tablo (m, rad)
model.fk(q)     # ucun 4x4 pozu; get_kinematics().fk(q) ile aynı
```
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DOCS, help="DH.md ve dh/ buraya yazılır (varsayılan: docs/)")
    out = ap.parse_args().out
    K = get_kinematics()
    model = dh_model(K)
    (out / "dh").mkdir(parents=True, exist_ok=True)
    figures = {"cerceveler": draw_frames(K, model), "olculer": draw_dimensions(K, model)}
    with PdfPages(out / "dh" / "dh_cizimler.pdf") as pdf:
        for name, figure in figures.items():
            figure.savefig(out / "dh" / f"{name}.png", bbox_inches="tight")
            pdf.savefig(figure, bbox_inches="tight")
    (out / "DH.md").write_text(document(K, model), encoding="utf-8")
    print(f"yazıldı: {out / 'DH.md'}, {out / 'dh'}/")


if __name__ == "__main__":
    main()
