"""Gerçek kolda elle gösterim kaydı: `mahut-record`ın kumandaları, komutları ve veri şemasıyla.

    mahut-record-real --top 0 --wrist 2 --device phone          # ya da psmove, gamepad
    mahut-record-real --top 0 --wrist 2 --command-source voice  # komutu söyleyerek

Her bölüm: komutu oku ve nesneleri masaya koy → ENTER, kol başlangıç duruşuna gider → kumandayla görevi yap → nesneyi
bırakıp uzaklaşınca kayıt biter → doğru yere konduysa kaydet. Kameralar önce `mahut-run --camera-check` ile yerleştirilir.

Kayda kumandanın istediği hedef ve ondan önceki ölçüm girer, simülasyondaki gibi. Veri varsayılan olarak ayrı bir
kümeye yazılır; başarıyı program ölçemez, operatör söyler. Parmakları masaya sokacak hedef uygulanmaz, kol bekler.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from mahut_kol.commands import load_heldout, to_english_instruction
from mahut_kol.recording import FPS, VLADatasetWriter, build_frame, episode_meta
from mahut_kol.recording.record_teleop import (
    add_operator_args,
    make_action_source,
    make_command_source,
    make_ui,
    take_seed,
)
from mahut_kol.recording.session import wait_for_start
from mahut_kol.robots.kinematics import finger_min_z
from mahut_kol.robots.mahut_robot import gripper_to_finger

from .config_mahut_kol import MahutKolConfig
from .mahut_kol import ARM, JOINTS, MahutKol
from .run_policy import TABLE_MARGIN, ReleaseWatch, add_robot_args, camera_configs, measure

DEFAULT_ROOT = Path("~/vla_data/mahut_real")
LATE_SHARE = 0.05  # adımların bundan fazlası gecikirse kaydın hızı eğitimdekinden sapmıştır


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(ap)
    add_operator_args(ap)
    ap.set_defaults(root=str(DEFAULT_ROOT), repo_id="local/mahut_real")
    return ap.parse_args(argv)


def as_simulated(images: dict, measured: list) -> dict:
    """Ölçüm, simülasyonun gözlem biçiminde: kumandalar, pencere ve veri yazıcı ikisini ayırt etmez."""
    finger = float(gripper_to_finger(np.float64(measured[-1])))
    return {
        "agent": {"qpos": torch.tensor([[*measured[:-1], finger, finger]], dtype=torch.float32)},
        "sensor_data": {name: {"rgb": torch.from_numpy(image)[None]} for name, image in images.items()},
    }


def record_take(robot: MahutKol, actions, ui, cmd, instruction: str, max_steps: int) -> tuple[str, list, int]:
    """Bir gösterim: (karar, kareler, geciken adım). Karar: "save", "discard" ya da "quit"."""
    obs = as_simulated(*measure(robot))
    actions.reset(obs["agent"]["qpos"][0].numpy())
    actions.publish_status(instruction=instruction, success=False)
    started = wait_for_start(obs, actions, ui)
    if started != "start":
        return ("quit" if started == "quit" else "discard"), [], 0
    print(f"▶️  Bölüm başladı ({max_steps / FPS:.0f} s). Nesneyi bırakıp uzaklaşınca kayıt biter.", flush=True)

    frames, late, watch = [], 0, ReleaseWatch()
    for _ in range(max_steps):
        step_started = time.perf_counter()
        images, measured = measure(robot)
        obs = as_simulated(images, measured)
        target = actions.act(obs["agent"]["qpos"][0].numpy())
        status = actions.status_text()
        if frames and finger_min_z(ARM, target[:-1]) < -TABLE_MARGIN:
            target, status = frames[-1]["action"], "⚠️ Masaya çok yakın: kol bekliyor, yukarı çekin"
        frames.append(build_frame(obs, target, instruction, cmd))
        robot.send_action(dict(zip(JOINTS, target)))
        events = ui.update(obs, status, False) | actions.poll_events()
        if "quit" in events:
            return "quit", [], 0
        if events & {"discard", "reset"}:
            return "discard", [], 0
        if watch.update(measured, target) or "save" in events:
            break
        spare = 1 / FPS - (time.perf_counter() - step_started)
        late += spare < 0
        time.sleep(max(0.0, spare))
    actions.publish_status(instruction=instruction, success=True)
    return ui.confirm(f"⏹️  {len(frames)} adım. Nesne doğru yere kondu mu?", actions.poll_events), frames, late


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.root).expanduser()
    heldout = load_heldout()
    source = make_command_source(args, root, heldout)
    robot = MahutKol(MahutKolConfig(port=args.port, id=args.id, cameras=camera_configs(args)))
    writer = VLADatasetWriter(root, args.repo_id)
    print(f"📁 Veri kümesi: {root} ({'yeni' if writer.created else 'devam'}; {writer.num_episodes} bölüm)")
    actions, ui = make_action_source(args), make_ui(args)
    saved = attempt = 0
    try:
        robot.connect()
        while saved < args.num_episodes:
            cmd, info = source.next_command()
            if cmd is None:
                print(f"❌ Komut kabul edilmedi, bölüm başlatılmadı: {info.get('error')}")
                continue
            seed = take_seed(args.seed, writer.num_episodes, attempt)
            attempt += 1
            instruction = to_english_instruction(cmd, seed=None if args.no_paraphrase else seed)
            ui.show_instruction(instruction, f"[{cmd.key}]")
            print("Bu iki nesneyi ve birkaç başka nesneyi masaya rastgele yerlere koyun.")
            robot.start()
            decision, frames, late = record_take(robot, actions, ui, cmd, instruction, args.max_steps)
            if decision == "quit":
                break
            if decision != "save":
                print("↩️  Bölüm atıldı.")
                continue
            if late > LATE_SHARE * len(frames):
                print(f"⚠️  {late} adım {1000 / FPS:.0f} ms'ye sığmadı: bilgisayar yavaş, kayıttaki hareket hızı yanlış.")
            episode = writer.add_episode(frames, episode_meta(
                cmd, instruction, seed, source="real", heldout=cmd in heldout, success=True,
                duration_s=len(frames) / FPS, device=args.device, command_source=args.command_source,
                steps=len(frames), late_steps=late, fps=FPS,
                command_input=info.get("raw_text") or info.get("transcript"),
            ))
            source.on_saved(cmd)
            saved += 1
            print(f"💾 Bölüm {episode} kaydedildi. Oturum: {saved}/{args.num_episodes}")
    except KeyboardInterrupt:
        print("\n⛔ Ctrl+C: kayıtlı bölümler korunuyor; servolar kolu son hedefte tutuyor.")
    finally:
        writer.close()
        actions.close()
        ui.close()
        if robot.ser is not None:
            robot.disconnect()
    print(f"✅ Toplam {writer.num_episodes} bölüm: {root}")


if __name__ == "__main__":
    main()
