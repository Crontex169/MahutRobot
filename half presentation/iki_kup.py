#!/usr/bin/env python3
"""
Siyah/beyaz küp sahnesi: kontrol ve otomatik gösterim kaydı (bkz. TASARIM.md).

Ana paketi değiştirmez; renkleri yalnızca bu süreçte siyah/beyaz yapar. Yönler robotun
gözündendir, ana sahnede sol/sağ karşıdaki operatöre göre olduğu için LEFT <-> RIGHT çevrilir.

Kullanım (~/.venvs/lerobot/bin/python ile):
    python iki_kup.py kontrol                       # 8 görevi oynat, yönleri ölç, kontrol.png
    python iki_kup.py kayit --root <yol> --bolum 8  # toplam 8 bölüme tamamla (kaldığı yerden sürer)
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import sapien
import torch
from mani_skill.utils import sapien_utils

from mahut_kol.commands import schema
from mahut_kol.envs import multi_shape_task as mst
from mahut_kol.envs import shape_objects

RENKLER = {"black": [0.02, 0.02, 0.02, 1.0], "white": [0.95, 0.95, 0.95, 1.0]}
shape_objects.OBJECT_COLORS.clear()
shape_objects.OBJECT_COLORS.update(RENKLER)
mst.OBJECT_IDS = schema.OBJECT_IDS = tuple(f"{c}_{s}" for c in RENKLER for s in shape_objects.OBJECT_SHAPES)
schema.COLORS = tuple(RENKLER)

# Bu deneyin verisi ve modelleri ana paketin eski ön kamerasıyla ("front") hazırlandı; burada o kamera kullanılır.
# Kamera yalnızca çalışma alanını görür: küp ~94 yerine ~350 piksel. v1 verisiyle eğitilen modeller
# (en_*, tr_*) eski görüşle test edilmeli: IKI_KUP_KAMERA=eski
mst.TOP_CAMERA_NAME, mst.TOP_CAMERA_EYE = "front", (0.62, 0.0, 0.56)
if os.environ.get("IKI_KUP_KAMERA") == "eski":
    mst.TOP_CAMERA_TARGET, mst.TOP_CAMERA_FOV_DEG = (0.14, 0.0, 0.10), 55.0
else:
    mst.TOP_CAMERA_TARGET, mst.TOP_CAMERA_FOV_DEG = (0.15, 0.0, 0.02), 30.0

from mahut_kol.envs import scripted_policy as sp  # noqa: E402
from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy  # noqa: E402
from mahut_kol.recording import FPS, VLADatasetWriter, build_frame, episode_meta  # noqa: E402
from mahut_kol.recording.session import make_env, run_episode  # noqa: E402
from mahut_kol.robots.mahut_robot import robot_state  # noqa: E402

BURASI = Path(__file__).resolve().parent
CUMLELER = json.loads((BURASI / "gorevler.json").read_text(encoding="utf-8"))
GOREVLER = list(dict.fromkeys(c["task"] for c in CUMLELER))
SAHNE_YONU = {"FRONT": "FRONT", "BACK": "BACK", "LEFT": "RIGHT", "RIGHT": "LEFT"}
# Robot +x'e bakar: sol = +y, sağ = -y, ön = robota yakın (-x), arka = +x
ROBOT_YONU = {"FRONT": (-1, 0), "BACK": (1, 0), "LEFT": (0, 1), "RIGHT": (0, -1)}
MAX_DENEME = 20


def komut(gorev):
    renk, yon = gorev.split("_")
    diger = "white" if renk == "black" else "black"
    return schema.Command(f"{renk}_cube", f"{diger}_cube", SAHNE_YONU[yon])


def _boya(actor, renk):
    """Aktörün bütün malzemelerini düz renge boyar (doku kaldırılır)."""
    for e in actor._objs:
        for s in e.find_component_by_type(sapien.render.RenderBodyComponent).render_shapes:
            for m in [p.material for p in s.parts]:
                m.base_color_texture = None
                m.base_color = [*map(float, renk), 1.0]


def cesitle(u, rng):
    """Işık, masa, küp tonu ve kamera pozunu bölüm başına rastgele yapar (gerçek kola geçiş için)."""
    sahne = u.scene.sub_scenes[0]
    sahne.ambient_light = rng.uniform(0.15, 0.55, 3) * rng.uniform(0.8, 1.2)
    for e in sahne.entities:
        for c in e.components:
            if isinstance(c, sapien.render.RenderDirectionalLightComponent):
                c.color = rng.uniform(0.3, 1.3) * rng.uniform(0.85, 1.15, 3)
                goz = np.array([*rng.uniform(-1.5, 1.5, 2), 2.0])
                e.pose = sapien_utils.look_at(goz, [0, 0, 0]).sp
    ton = rng.uniform(0.2, 0.7)  # siyah ve beyazdan ayrık parlaklık
    _boya(u.table_scene.table, np.clip(ton + rng.uniform(-0.15, 0.15, 3), 0.12, 0.75))
    _boya(u.manipulation_objects["black_cube"], np.full(3, rng.uniform(0.0, 0.05)))
    _boya(u.manipulation_objects["white_cube"], np.full(3, rng.uniform(0.85, 1.0)))
    on = sapien_utils.look_at(mst.TOP_CAMERA_EYE + rng.uniform(-0.03, 0.03, 3),
                              mst.TOP_CAMERA_TARGET + rng.uniform(-0.02, 0.02, 3)).sp
    aci = np.radians(mst.WRIST_CAMERA_PITCH_DEG + rng.uniform(-5, 5)) / 2
    bilek = sapien.Pose(mst.WRIST_CAMERA_POS + rng.uniform(-0.005, 0.005, 3), [np.cos(aci), 0, np.sin(aci), 0])
    for ad, poz in (("front", on), ("wrist", bilek)):
        for kam in u._sensors[ad].camera._render_cameras:
            kam.local_pose = poz


GURULTU_RAD = 0.045  # yol dürtmesi (eklem başına ~2,6°, uçta birkaç cm); küpe değmeden söner
EN_BUYUK_ADIM = np.radians(5)  # bundan büyük adım = ters kinematik duruş değiştirmiş


class DuzgunPolitika(MultiShapeScriptedPolicy):
    """Duruş sıçraması olmayan en dik planı seçer; `kayma` kavrama noktasını bilerek kaydırır (ıskalama)."""

    kayma = np.zeros(3)

    def _state(self):
        p, yaw, hedef = super()._state()
        return p + self.kayma, yaw, hedef

    def reset(self, qpos):
        self.i, self.plan, self.phases, self.plan_error = 0, [], [], "düzgün plan yok"
        p, yaw, hedef = self._state()
        for derece in range(0, 31, 5):
            try:
                plan, fazlar = self._build(
                    np.asarray(qpos, dtype=np.float64)[:5], p + [0, 0, sp.GRASP_DZ],
                    hedef + [0, 0, sp.GRASP_DZ + sp.PLACE_DZ], yaw, "cube", np.radians(derece))
            except sp.Unreachable:
                continue
            if np.abs(np.diff(np.array(plan)[:, :5], axis=0)).max() < EN_BUYUK_ADIM:
                self.plan, self.phases, self.plan_error, self.tilt = plan, fazlar, None, np.radians(derece)
                return


def _iskala(env, rng):
    """Küpü 1,2-3,5 cm ıskalayıp boş kıskacı kapatır (kaydedilmez). Döner: küpün üstüne dönüş hedefi ya da None."""
    u = env.unwrapped
    aci, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.012, 0.035)
    pol = DuzgunPolitika(u)
    pol.kayma = np.array([r * np.cos(aci), r * np.sin(aci), 0.0])
    pol.reset(u.agent.robot.get_qpos()[0].cpu().numpy())
    if pol.plan_error:
        return None
    for a in pol.plan[:pol.phase_end("lift" if rng.random() < 0.5 else "close")]:
        obs, *_ = env.step(torch.as_tensor(a))
    bos = robot_state(u.agent.robot.get_qpos()[0].cpu().numpy())[5] > 1.5  # küp varken en çok ~0,55
    return (obs, pol.plan[pol.phase_end("approach") - 1][:5]) if bos else None


def oynat(env, gorev, seed, cumle, cesitli=False, yeniden=False):
    """Bir bölümü otomatik politikayla oynatır; plan kurulamazsa None.

    cesitli=True: görünüm rastgele, kola dürtme uygulanır ama temiz hedef kaydedilir (düzeltmeyi öğretir).
    yeniden=True: kayıt boş kapanmış kıskaçla başlar; kol açar, yükselir, yeniden dener.
    """
    cmd = komut(gorev)
    obs, _ = env.reset(seed=seed, options=cmd.to_reset_options(0))
    u = env.unwrapped
    rng = np.random.default_rng(seed)
    if cesitli:
        cesitle(u, rng)
        obs = u.get_obs()
    onek = []
    if yeniden:
        if (sonuc := _iskala(env, rng)) is None:
            return None
        obs, ust = sonuc
        q = robot_state(u.agent.robot.get_qpos()[0].cpu().numpy())[:5]
        onek = [np.r_[q, 0.0]] * 8 + [np.r_[q + (ust - q) * (0.5 - 0.5 * np.cos(np.pi * k / 20)), 0.0] for k in range(1, 21)]
        onek = [a.astype(np.float32) for a in onek]
    pol = DuzgunPolitika(u)
    son = {"d": np.zeros(5), "serbest": []}

    def planla(qpos):
        pol.reset(qpos)
        faz = {ad: (b, e) for ad, b, e in pol.phases}
        # Dürtme küpe (ya da masaya) inişin son bölümünde söner; kavrama ve bırakma noktası bozulmaz.
        son["serbest"] = [] if pol.plan_error else [(faz["approach"][0], faz["descend_pick"][1] - 11),
                                                    (faz["transport"][0], faz["descend_place"][1] - 14)]

    if not onek:
        planla(u.agent.robot.get_qpos()[0].cpu().numpy())
        if pol.plan_error:
            return None

    def act(qpos):
        if onek:
            son["temiz"] = onek.pop(0)
            if not onek:
                son["planla"] = True
            return son["temiz"]
        if son.pop("planla", False):
            planla(qpos)
        i = pol.i
        son["temiz"] = a = pol.act(qpos)
        if not cesitli:
            return a
        guc = max([np.clip((e - i) / 12, 0, 1) for b, e in son["serbest"] if b <= i < e], default=0.0)
        son["d"] = 0.9 * son["d"] + rng.normal(0, GURULTU_RAD * 0.44, 5)
        a = a.copy()
        a[:5] = np.clip(a[:5] + guc * son["d"], -1.57, 1.57)
        return a

    return run_episode(env, obs, act, lambda o, _a: build_frame(o, son["temiz"], cumle, cmd),
                       len(onek) + (len(pol) or 260))


def kontrol(_args):
    from PIL import Image, ImageDraw

    env = make_env()
    u = env.unwrapped
    satirlar, hatalar = [], []
    for i, gorev in enumerate(GOREVLER):
        res = next((r for t in range(MAX_DENEME) if (r := oynat(env, gorev, 1000 * i + t, gorev)) and r.success), None)
        if res is None:
            hatalar.append(f"{gorev}: {MAX_DENEME} denemede başarı yok")
            continue
        d = (u.get_manipulated_object().pose.p[0] - u.get_reference_object().pose.p[0]).cpu().numpy()[:2]
        beklenen = np.array(ROBOT_YONU[gorev.split("_")[1]]) * u.relational_delta
        ok = np.linalg.norm(d - beklenen) < mst.SUCCESS_XY_TOLERANCE
        if not ok or not u.manipulated_object_id.startswith(gorev.split("_")[0]):
            hatalar.append(f"{gorev}: ölçülen {d}, beklenen {beklenen}")
        print(f"{gorev:12s} dx={d[0] * 100:+.1f} cm dy={d[1] * 100:+.1f} cm {'OK' if ok else 'YANLIŞ'}", flush=True)
        ilk, son = res.frames[0], res.frames[-1]
        kareler = [ilk["observation.images.front"], son["observation.images.front"],
                   res.frames[len(res.frames) // 3]["observation.images.wrist"]]
        im = Image.fromarray(np.hstack(kareler))
        ImageDraw.Draw(im).text((4, 4), gorev, fill=(255, 0, 0))
        satirlar.append(np.asarray(im))
    env.close()
    if len(satirlar) == len(GOREVLER):
        yari = len(satirlar) // 2
        Image.fromarray(np.hstack([np.vstack(satirlar[:yari]), np.vstack(satirlar[yari:])])).save(BURASI / "kontrol.png")
    if hatalar:
        raise SystemExit("\n".join(["KALDI", *hatalar]))
    print("GEÇTİ: 8 görev, yönler robotun gözünden doğru")


def kayit(args):
    egitim = {g: [c for c in CUMLELER if c["task"] == g and c["split"] == "train"] for g in GOREVLER}
    yazici = VLADatasetWriter(args.root, "local/iki_kup")
    env = make_env()
    deneme, t0, ilk = 0, time.time(), yazici.num_episodes
    try:
        for j in range(ilk, args.bolum):
            k = j * args.parca_sayisi + args.parca
            gorev = GOREVLER[k % len(GOREVLER)]
            c = egitim[gorev][(k // len(GOREVLER)) % len(egitim[gorev])]
            yeniden = k // len(GOREVLER) % 4 == 3  # her görevin dörtte biri ıskalama sonrası
            for t in range(MAX_DENEME):
                seed = 10_000_000 + k * MAX_DENEME + t
                deneme += 1
                res = oynat(env, gorev, seed, c["tr"], cesitli=True, yeniden=yeniden)
                if res is not None and res.success:
                    break
            else:
                raise RuntimeError(f"{gorev}: {MAX_DENEME} denemede başarı yok")
            # Veri kümesindeki talimat Türkçedir; İngilizce sürüm sidecar'daki en / tr2en_nllb'den üretilir.
            yazici.add_episode(res.frames, episode_meta(
                komut(gorev), c["tr"], seed, source="scripted", heldout=False, success=True,
                duration_s=res.steps / FPS, gorev=gorev, yeniden=yeniden, wording=c["wording"], en=c["en"], tr2en_nllb=c["tr2en_nllb"]))
            print(f"{j + 1}/{args.bolum} {gorev} | {(time.time() - t0) / (j + 1 - ilk):.1f} s/bölüm", flush=True)
    finally:
        yazici.close()
        env.close()
    print(f"bitti: {yazici.num_episodes} bölüm, {yazici.num_frames} kare, bu çalıştırmada {deneme} deneme -> {args.root}")


def birlestir(args):
    """Paralel kaydedilen parçaları tek veri kümesinde toplar (parçalara dokunmaz)."""
    from lerobot.datasets.aggregate import aggregate_datasets

    kokler = [Path(p) for p in args.parcalar]
    aggregate_datasets(["local/iki_kup"] * len(kokler), "local/iki_kup", roots=kokler, aggr_root=Path(args.root))
    satirlar = [json.loads(s) for p in kokler for s in open(p / "mahut_episodes.jsonl", encoding="utf-8")]
    toplam = json.loads((Path(args.root) / "meta" / "info.json").read_text())["total_episodes"]
    assert toplam == len(satirlar), f"{toplam} bölüm != {len(satirlar)} sidecar satırı"
    with open(Path(args.root) / "mahut_episodes.jsonl", "w", encoding="utf-8") as fh:
        for i, r in enumerate(satirlar):
            fh.write(json.dumps({**r, "episode_index": i}, ensure_ascii=False) + "\n")
    print(f"birleşti: {toplam} bölüm -> {args.root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    sub.add_parser("kontrol").set_defaults(f=kontrol)
    p = sub.add_parser("kayit")
    p.add_argument("--root", required=True)
    p.add_argument("--bolum", type=int, required=True, help="veri kümesindeki TOPLAM bölüm hedefi")
    p.add_argument("--parca", type=int, default=0, help="paralel kayıtta bu sürecin sırası")
    p.add_argument("--parca-sayisi", type=int, default=1)
    p.set_defaults(f=kayit)
    p = sub.add_parser("birlestir")
    p.add_argument("--root", required=True)
    p.add_argument("parcalar", nargs="+")
    p.set_defaults(f=birlestir)
    a = ap.parse_args()
    a.f(a)
