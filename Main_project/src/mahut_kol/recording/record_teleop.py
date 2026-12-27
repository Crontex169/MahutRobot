#!/usr/bin/env python3
"""
Teleoperasyonla VLA demo kaydı (MultiShapeRelationalTask, LeRobot v0.4.4 formatı).

Her bölüm: komut seç -> reset(options) -> İngilizce talimatı göster -> teleop ->
operatör hazır olunca (telefonda/PS Move'da ilk debriyaj) süre başlar ->
başarı otomatik algılanır -> operatör onaylar (Enter kaydet, R at ve yeniden dene, Q çık).

Veri kümesi var ise AÇILIR ve sonuna eklenir; hiçbir şey silinmez. Şema uyuşmazsa hata verir.
Sidecar: <root>/mahut_episodes.jsonl (source: teleop). Komut kuyruğu durumu:
<root>/command_queue_state.json (devam ettirilebilir).

Örnekler:
    # Telefon (önce: adb reverse tcp:8000 tcp:8000; telefonda http://localhost:8000)
    mahut-record --device phone
    # PS Move + PS Eye (kurulum: docs/PSMOVE.md)
    mahut-record --device psmove
    # Klavye / PS4 (pygame penceresi odakta)
    mahut-record --device gamepad
    # Komutu Türkçe yazarak ya da sesle ver
    mahut-record --device phone --command-source text
    mahut-record --device phone --command-source voice
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple, Optional

from mahut_kol.commands import (
    BalancedCommandQueue,
    Command,
    QueueCommandSource,
    TextCommandSource,
    VoiceCommandSource,
    load_heldout,
    to_english_instruction,
)
from mahut_kol.envs.multi_shape_task import DEFAULT_NUM_DISTRACTORS
from mahut_kol.recording import (
    DEFAULT_REPO_ID,
    DEFAULT_ROOT,
    FPS,
    QUEUE_STATE_NAME,
    VLADatasetWriter,
    build_frame,
    episode_meta,
)
from mahut_kol.recording.session import EVAL_SEED_BASE, EpisodeResult, make_env, run_episode, wait_for_start
from mahut_kol.recording.ui import PygameUI, TerminalUI, goal_overlay

# İnsan teleopu scripted politikadan yavaş: 60 s (ortamın 600 adımı = 30 s dar kalıyor)
TELEOP_MAX_STEPS = 1200


def add_operator_args(ap: argparse.ArgumentParser) -> None:
    """Kumanda, komut ve veri kümesi seçenekleri; gerçek kolun kaydı da (`mahut-record-real`) bunları kullanır."""
    ap.add_argument("--device", choices=["phone", "psmove", "gamepad", "keyboard"], default="phone")
    ap.add_argument("--command-source", choices=["queue", "text", "voice"], default="queue")
    ap.add_argument("--voice-mode", choices=["push_to_talk", "vad"], default="push_to_talk")
    ap.add_argument("--whisper-model", default="base")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="LeRobot veri kümesi kökü")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--queue-state", default=None, help=f"varsayılan: <root>/{QUEUE_STATE_NAME}")
    ap.add_argument("--num-episodes", type=int, default=10, help="bu oturumda kaydedilecek bölüm sayısı")
    ap.add_argument("--seed", type=int, default=0, help="komut kuyruğu ve sahne tohumu tabanı")
    ap.add_argument("--max-steps", type=int, default=TELEOP_MAX_STEPS,
                    help=f"bölüm adım sınırı ({FPS} Hz; varsayılan {TELEOP_MAX_STEPS})")
    ap.add_argument("--include-heldout", action="store_true", help="held-out komutları da kaydet")
    ap.add_argument("--no-display", action="store_true", help="pygame penceresi yerine terminal")
    ap.add_argument("--phone-port", type=int, default=8000, help="telefon sunucusu portu")
    ap.add_argument("--control-frame", choices=["wrist", "world"], default="wrist",
                    help="telefon/PS Move hareketi hangi kameraya göre: wrist = kıskaç kamerası, world = tepe kamerası")
    ap.add_argument("--camera", type=int, default=None, help="PS Move'u izleyen kamera (varsayılan: PS Eye)")
    ap.add_argument("--camera-tilt", type=float, default=0.0, help="o kameranın aşağı eğimi (derece)")
    ap.add_argument("--no-paraphrase", action="store_true", help="hep kanonik talimat")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_operator_args(ap)
    ap.add_argument("--num-distractors", type=int, default=DEFAULT_NUM_DISTRACTORS)
    ap.add_argument("--no-goal-marker", action="store_true",
                    help="hedef bölgeyi pencerede gösterme (işaret zaten kayda girmez)")
    ap.add_argument("--fixed-look", action="store_true", help="ışık, masa ve kamera her bölümde aynı kalsın")
    ap.add_argument("--render-backend", default=None, help="ör. 'cpu' (varsayılan: ManiSkill seçimi)")
    return ap.parse_args(argv)


def make_action_source(args):
    if args.device == "phone":
        from mahut_kol.teleop.phone_webxr import PhoneActionSource

        return PhoneActionSource(config={"port": args.phone_port, "control_frame": args.control_frame})
    if args.device == "psmove":
        from mahut_kol.teleop.psmove import PSMoveActionSource

        return PSMoveActionSource(config={"camera_index": args.camera, "camera_tilt_deg": args.camera_tilt,
                                          "control_frame": args.control_frame})
    from mahut_kol.teleop.action_source import GamepadKeyboardActionSource

    return GamepadKeyboardActionSource()


def make_command_source(args, root: Path, heldout):
    heldout_keys = {c.key for c in heldout}
    if args.command_source == "queue":
        queue_path = Path(args.queue_state) if args.queue_state else root / QUEUE_STATE_NAME
        return QueueCommandSource(
            BalancedCommandQueue(queue_path, seed=args.seed, include_heldout=args.include_heldout, heldout=heldout)
        )
    if args.command_source == "text":
        return TextCommandSource(input_fn=input, heldout_keys=heldout_keys, include_heldout=args.include_heldout)
    return VoiceCommandSource(
        mode=args.voice_mode, heldout_keys=heldout_keys, include_heldout=args.include_heldout,
        model_size=args.whisper_model,
    )


def take_seed(base: int, episodes: int, attempt: int) -> int:
    """Denemenin tohumu (sahne ve talimat): veri kümesindeki bölüm sayısı + deneme -> oturumlar arası tekrar yok."""
    return (base * 1_000_003 + episodes * 101 + attempt) % EVAL_SEED_BASE


def make_ui(args):
    if args.no_display:
        return TerminalUI()
    control_camera = None
    if args.device in ("phone", "psmove"):
        control_camera = "wrist" if args.control_frame == "wrist" else "top"
    return PygameUI(control_camera=control_camera)


def review_episode(res: EpisodeResult, ui, device_events) -> str:
    """Biten bölüme ne yapılacağı: "save", "discard", "failed" (başarı yok) ya da "quit"."""
    if res.aborted == "quit":
        print("👋 Çıkılıyor (bu bölüm kaydedilmedi).")
        return "quit"
    if res.aborted == "reset":
        print("↩️  Bölüm atıldı, aynı komut yeniden denenecek.")
        return "discard"
    if not res.success:
        # Pencereyi dondurup tuş beklemek yerine doğrudan sonraki bölüme geçilir.
        reason = "başarı yok" if res.success_step is None else "nesne yerleştikten sonra başarı bozuldu"
        print(f"⏱️  {res.steps} adımda {reason}; bölüm atıldı.")
        return "failed"
    choice = ui.confirm(f"✅ Başarılı ({res.steps} adım, {res.duration_s:.1f} s).", device_events)
    if choice == "quit":
        print("👋 Çıkılıyor (bu bölüm kaydedilmedi).")
        return "quit"
    if choice != "save":
        print("↩️  Bölüm atıldı.")
        return "discard"
    return "save"


class Take(NamedTuple):
    """Bir kayıt denemesi. outcome: "save", "discard", "failed" (başarı yok) ya da "quit"."""

    outcome: str
    result: Optional[EpisodeResult] = None
    instruction: str = ""
    look_seed: Optional[int] = None


def record_take(env, actions, ui, cmd: Command, seed: int, episode: int, args) -> Take:
    """Sahneyi kurar, operatör hazır olunca bölümü oynatır ve ne yapılacağını sorar."""
    look_seed = None if args.fixed_look else seed
    obs, _ = env.reset(seed=seed, options=cmd.to_reset_options(args.num_distractors, look_seed=look_seed))
    instruction = to_english_instruction(cmd, seed=None if args.no_paraphrase else seed)
    ui.show_instruction(instruction, f"[{cmd.key}] seed={seed}")
    actions.reset(env.unwrapped.agent.robot.get_qpos()[0].cpu().numpy())
    actions.publish_status(instruction=instruction, success=False, episode=episode)

    # Süre sayacı ve kayıt, operatör hazır olunca başlar (telefonda/PS Move'da ilk debriyaj).
    hint = getattr(actions, "start_hint", lambda: "")()
    if hint:
        print(f"⏳ {hint}", flush=True)
    overlay_fn = None if args.no_goal_marker else (lambda: goal_overlay(env))
    start = wait_for_start(obs, actions, ui, overlay=overlay_fn() if overlay_fn else None)
    if start == "quit":
        print("👋 Çıkılıyor.")
        return Take("quit")
    if start == "reset":
        print("↩️  Yeni sahne istendi.")
        return Take("discard")
    print(f"▶️  Bölüm başladı ({args.max_steps} adım = {args.max_steps / FPS:.0f} s).", flush=True)

    def on_success(_step):
        print("✅ Yerleşti. Kolu nesneden uzaklaştırın; kayıt kendiliğinden biter.", flush=True)
        actions.publish_status(instruction=instruction, success=True)

    result = run_episode(
        env, obs,
        act_fn=actions.act,
        frame_fn=lambda o, a: build_frame(o, a, instruction, cmd),
        max_steps=args.max_steps,
        ui=ui,
        status_fn=actions.status_text,
        events_fn=actions.poll_events,
        on_success=on_success,
        realtime_hz=FPS,
        overlay_fn=overlay_fn,
    )
    return Take(review_episode(result, ui, actions.poll_events), result, instruction, look_seed)


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.root).expanduser()
    heldout = load_heldout()
    heldout_keys = {c.key for c in heldout}

    writer = VLADatasetWriter(root, args.repo_id)
    print(f"📁 Veri kümesi: {root}  ({'yeni' if writer.created else 'devam'}; "
          f"{writer.num_episodes} bölüm, {writer.num_frames} kare)")

    source = make_command_source(args, root, heldout)
    env = make_env(args.max_steps, render_backend=args.render_backend)
    actions = make_action_source(args)
    ui = make_ui(args)
    saved = 0
    attempt = 0
    try:
        while saved < args.num_episodes:
            cmd, info = source.next_command()
            if cmd is None:
                print(f"❌ Komut kabul edilmedi, bölüm başlatılmadı: {info.get('error')}")
                continue
            seed = take_seed(args.seed, writer.num_episodes, attempt)
            attempt += 1
            take = record_take(env, actions, ui, cmd, seed, writer.num_episodes, args)
            if take.outcome == "quit":
                break
            if take.outcome == "failed":
                source.on_failed(cmd)
            if take.outcome != "save":
                continue
            res = take.result
            ep = writer.add_episode(
                res.frames,
                episode_meta(
                    cmd, take.instruction, seed, source="teleop", heldout=cmd.key in heldout_keys,
                    success=True, duration_s=res.duration_s, device=args.device,
                    command_source=args.command_source, steps=res.steps,
                    success_step=res.success_step, fps=FPS, look_seed=take.look_seed,
                    command_input=info.get("raw_text") or info.get("transcript"),
                ),
            )
            source.on_saved(cmd)
            saved += 1
            print(f"💾 Bölüm {ep} kaydedildi ({len(res.frames)} kare). Oturum: {saved}/{args.num_episodes}")
    except KeyboardInterrupt:
        print("\n⛔ Ctrl+C: kayıtlı bölümler korunuyor, kapatılıyor...")
    finally:
        writer.close()
        actions.close()
        ui.close()
        env.close()
    print(f"✅ Toplam {writer.num_episodes} bölüm, {writer.num_frames} kare: {root}")


if __name__ == "__main__":
    main()
