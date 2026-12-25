#!/usr/bin/env python3
"""
Eğitim devri: bir eğitimi proje ekibinden kişiler sırayla sürdürür. HERKES KENDİ Modal hesabını
kendi bilgisayarında kullanır (`modal setup` kişinin kendi işi). Model Google Drive'da durur,
dosyalar tarayıcıdan elle yüklenip indirilir.

Yalnızca `modal` + `pyyaml` + standart kütüphane gerekir (lerobot/torch/GPU gerekmez).

    python cloud/devir.py durum --hat act_v1
    python cloud/devir.py kur                                   # sabit tar -> kendi Volume'unuz (bir kez)
    python cloud/devir.py basla  --hat act_v1 --config configs/training/act.yaml --kisi deniz --adim 5000
    python cloud/devir.py paketle --hat act_v1 --kisi deniz     # -> Data_Model/iterasyonlar/act_v1/iter_....tar
    python cloud/devir.py devam  --hat act_v1 --kisi ali --adim 5000
    python cloud/devir.py sabit-olustur --surum 1 --veri ~/vla_data/mahut_smoke_v1 [--act-veri ...]
    python cloud/devir.py temizle --hat act_v1 [--onayla]       # paketlenmiş ESKİ checkpoint'leri kendi Volume'unuzdan siler

Hiçbir komut token/e-posta saklamaz ya da yazmaz; profil değiştirme/çoklu hesap özelliği YOKTUR.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import devir_lib as L  # noqa: E402
from modal_yardim import (  # noqa: E402
    download_dir,
    modal_exe,
    open_volume,
    run_training,
    train_checkpoints,
    vol_list,
    vol_read,
)
import train_entry  # noqa: E402

DM = REPO / "Data_Model"
SABIT_DIR = DM / "sabit"
ITER_DIR = DM / "iterasyonlar"
STATE_DIR = DM / ".devir_state"          # yerel, git'e girmez; kişi/launch bilgisi (kimlik içermez)
DEFAULT_MAX_TIMEOUT_MIN = 90


def die(msg: str):
    print(f"❌ {msg}", file=sys.stderr)
    sys.exit(1)


# ----------------------------------------------------------------------------------------------
# Modal yardımcıları
# ----------------------------------------------------------------------------------------------


def profile_ok() -> bool:
    """Modal profili var mı? Kimlik/ad GÖSTERİLMEZ."""
    return subprocess.run([modal_exe(), "profile", "current"], capture_output=True, text=True).returncode == 0


def require_profile():
    if not profile_ok():
        die("Modal profili yok. Kendi bilgisayarınızda `modal setup` çalıştırıp kendi hesabınızla giriş yapın.")


def spent_now() -> float:
    """Bu ayki gerçek harcama (USD): `modal billing summary --json` -> kredi + faturalanan."""
    result = subprocess.run([modal_exe(), "billing", "summary", "--json"], capture_output=True, text=True)
    if result.returncode != 0:
        die("Bu ayki harcama okunamadı (modal billing summary). Güvenli tarafta kalmak için durduruldu.")
    try:
        return L.credit_used(json.loads(result.stdout))
    except ValueError:
        die("modal billing summary çıktısı çözümlenemedi.")


def volumes():
    """(veri Volume'u, koşu Volume'u)"""
    data_name, runs_name = L.volume_names()
    return open_volume(data_name), open_volume(runs_name)


def remote_call(fn: str, *args):
    sys.path.insert(0, str(HERE))
    import modal_app  # noqa: PLC0415  (yerel içe aktarma: GPU/timeout ortam değişkenleri burada okunur)

    with modal_app.app.run():
        return getattr(modal_app, fn).remote(*args)


# ----------------------------------------------------------------------------------------------
# Yerel durum
# ----------------------------------------------------------------------------------------------


def sabit_files() -> dict[int, Path]:
    """{sürüm: yol}"""
    files = {}
    for path in sorted(SABIT_DIR.glob("sabit_v*.tar")):
        match = L.SABIT_RE.match(path.name)
        if match:
            files[int(match[1])] = path
    return files


def pick_sabit(arg: str | None, surum: int | None = None) -> Path:
    if arg:
        path = Path(arg).expanduser()
        if not path.exists():
            die(f"{path} yok")
        return path
    files = sabit_files()
    if surum is not None:
        if surum not in files:
            die(f"sabit_v{surum}.tar {SABIT_DIR} içinde yok. Drive'dan Data_Model/sabit/ klasörüne indirin.")
        return files[surum]
    if not files:
        die(f"Data_Model/sabit/ içinde sabit_v*.tar yok. Drive'dan indirip {SABIT_DIR} klasörüne koyun.")
    return files[max(files)]


def state_path(hat: str) -> Path:
    return STATE_DIR / f"{hat}.json"


def read_state(hat: str) -> dict | None:
    path = state_path(hat)
    return json.loads(path.read_text()) if path.exists() else None


def write_state(hat: str, state: dict):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_path(hat).write_text(json.dumps(state, indent=1))


def dataset_for(cfg: dict, sabit_manifest: dict) -> str:
    names = sabit_manifest["veri_kumeleri"]
    if cfg["policy"] == "act":
        if "act" not in names:
            die("Bu sabit pakette ACT türev veri kümesi yok (sabit-olustur --act-veri ...).")
        return names["act"]
    return names["ham"]


def sabit_marker_path(name: str) -> str:
    return f"/{name}/SABIT.json"


def check_sabit_installed(data_volume, sabit_manifest: dict, name: str):
    raw = vol_read(data_volume, sabit_marker_path(name))
    if raw is None:
        die(f"Veri kümesi '{name}' Volume'unuzda yok. Önce `python cloud/devir.py kur` çalıştırın.")
    marker = json.loads(raw)
    if marker.get("manifest_ozeti") != L.manifest_digest(sabit_manifest):
        die(f"Volume'unuzdaki '{name}' bu sabit tar'dan farklı bir sürümden. (Eski sürüm silinmez; farklı sabit_vN kullanın.)")


# ----------------------------------------------------------------------------------------------
# sabit-olustur / kur
# ----------------------------------------------------------------------------------------------


def cmd_sabit_olustur(args):
    veri = Path(args.veri).expanduser()
    act = Path(args.act_veri).expanduser() if args.act_veri else None
    names = L.dataset_names(veri.name, args.surum, act is not None)
    out = SABIT_DIR / L.sabit_name(args.surum)
    if out.exists():
        die(f"{out} zaten var; sabit değişmez. Veri değiştiyse yeni --surum verin.")
    manifest = L.build_sabit_tar(out, args.surum, veri, act, names["ham"], names.get("act"))
    print(f"✅ {out} ({out.stat().st_size / 1e6:.0f} MB)  bölüm={manifest['bolum_sayisi']} kare={manifest['kare_sayisi']} "
          f"veri kümeleri={manifest['veri_kumeleri']} ortak ACT videosu={len(manifest['act_video_ham_ile_ortak'])}")


def is_installed(data_volume, name: str, digest: str) -> bool:
    """Veri kümesi bu sabit paketten kurulmuş mu? Aynı adla başka bir şey varsa durdurur (üzerine yazılmaz)."""
    raw = vol_read(data_volume, sabit_marker_path(name))
    if raw is not None:
        if json.loads(raw).get("manifest_ozeti") != digest:
            die(f"'{name}' Volume'unuzda FARKLI bir sürümle kurulu; üzerine yazılmaz.")
        return True
    if vol_list(data_volume, f"/{name}"):
        die(f"'{name}' Volume'unuzda işaretsiz (SABIT.json yok) duruyor; üzerine yazılmaz.")
    return False


def upload_dataset(data_volume, extracted: Path, kind: str, name: str, manifest: dict, digest: str) -> None:
    files = {p.relative_to(extracted / kind).as_posix(): p
             for p in sorted((extracted / kind).rglob("*")) if p.is_file()}
    if kind == "act":  # ham ile ortak videolar tar'da tek kopya
        for act_name, ham_name in manifest["act_video_ham_ile_ortak"].items():
            files[act_name.removeprefix("act/")] = extracted / ham_name
    with data_volume.batch_upload(force=False) as batch:
        for rel, path in sorted(files.items()):
            batch.put_file(str(path), f"/{name}/{rel}")
        marker = json.dumps({"surum": manifest["surum"], "manifest_ozeti": digest}).encode()
        batch.put_file(io.BytesIO(marker), sabit_marker_path(name))
    print(f"✅ {name}: {len(files)} dosya yüklendi")


def cmd_kur(args):
    require_profile()
    tar = pick_sabit(args.sabit)
    manifest = L.verify_tar(tar, "sabit")
    data_volume, _ = volumes()
    digest = L.manifest_digest(manifest)
    missing = {}
    for kind, name in manifest["veri_kumeleri"].items():
        if is_installed(data_volume, name, digest):
            print(f"= {name}: Volume'unuzda zaten kurulu (özet aynı), atlandı")
        else:
            missing[kind] = name
    if not missing:
        return
    tmp = Path(tempfile.mkdtemp(prefix=".kur_", dir=DM if DM.exists() else None))
    try:
        L.extract_tar(tar, tmp, "sabit")
        for kind, name in missing.items():
            upload_dataset(data_volume, tmp, kind, name, manifest, digest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # kendi oluşturduğumuz geçici klasör


# ----------------------------------------------------------------------------------------------
# Eğitim başlatma (basla / devam)
# ----------------------------------------------------------------------------------------------


def launch_train(cfg: dict, hat: str, launch_id: str, resume: bool) -> int:
    print(f"▶ {hat}: politika={cfg['policy']} hedef adım={cfg['steps']} gpu={cfg['gpu']} timeout={cfg['timeout_min']} dk")
    return run_training(cfg, hat, launch_id, resume)


def run_round(cfg: dict, hat: str, kisi: str, sabit_manifest: dict, start_step: int = 0, parent: dict | None = None) -> int:
    """Turun yerel durumunu yazar ve eğitimi başlatır; `parent` (devam edilen iterasyon) varsa sürdürür. Çıkış kodu döner."""
    launch_id = uuid.uuid4().hex
    write_state(hat, {
        "launch_id": launch_id, "kisi": kisi,
        "parent": parent["ad"] if parent else None, "parent_iterasyon": parent["iterasyon"] if parent else None,
        "baslangic_adim": start_step, "hedef_adim": cfg["steps"], "cfg": cfg,
        "sabit_surumu": sabit_manifest["surum"], "sabit_manifest_ozeti": L.manifest_digest(sabit_manifest),
        "baslangic": time.strftime("%FT%T"),
    })
    return launch_train(cfg, hat, launch_id, parent is not None)


def cmd_basla(args):
    kisi, hat = L.check_kisi(args.kisi), L.check_hat(args.hat)
    require_profile()
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    if L.scan_iterations(ITER_DIR / hat):
        die(f"'{hat}' hattında yerel iterasyon dosyası var; ilk tur zaten yapılmış. `devam` kullanın.")
    L.check_git(REPO, None)
    sabit_manifest = L.verify_tar(pick_sabit(args.sabit), "sabit")
    data_volume, runs_volume = volumes()
    cfg["dataset"] = dataset_for(cfg, sabit_manifest)
    check_sabit_installed(data_volume, sabit_manifest, cfg["dataset"])
    if vol_list(runs_volume, f"/runs/{hat}"):
        die(f"Volume'unuzda '{hat}' koşusu zaten var (üzerine yazılmaz). Önceki turdan devam için `devam`, aksi halde başka --hat.")
    timeout = L.check_steps_allowed(cfg, args.adim, spent_now(), args.max_timeout_min)
    cfg.update(steps=args.adim, timeout_min=timeout)
    returncode = run_round(cfg, hat, kisi, sabit_manifest)
    if returncode != 0:
        die(f"Eğitim başarısız (kod {returncode}). Ayrıntı yukarıda; kalıcı hatalar yeniden denenmez.")
    print(f"✅ Eğitim bitti. Şimdi: python cloud/devir.py paketle --hat {hat} --kisi {kisi}")


def restore_checkpoint(hat: str, tar: Path, manifest: dict, runs_volume) -> None:
    """Tar'daki checkpoint'i /runs/<hat>/train/checkpoints/<adım>/ altına geri yükler (aynı yol -> train_config.json
    içindeki mutlak yollar geçerli kalır). Aynı adım varsa özet aynıysa atlanır, farklıysa hata verilir."""
    step = manifest["adim"]
    expected = {name: digest for name, digest in manifest["dosyalar"].items() if name.split("/")[0] in L.ITER_DIRS}
    existing = remote_call("volume_sha", hat, step)
    if existing["bulundu"]:
        if existing["dosyalar"] == expected:
            print(f"= adım {step}: Volume'unuzda zaten var (özet aynı), geri yükleme atlandı")
            return
        die(f"Volume'unuzda '{hat}' adım {step} FARKLI içerikle zaten var; üzerine yazılmaz.")
    tmp = Path(tempfile.mkdtemp(prefix=".restore_", dir=DM))
    try:
        L.extract_tar(tar, tmp, "iter")
        with runs_volume.batch_upload(force=False) as batch:
            for name in sorted(expected):
                batch.put_file(str(tmp / name), f"/runs/{hat}/train/checkpoints/{step:06d}/{name}")
            launch_path = f"/runs/{hat}/launch.json"
            if not vol_list(runs_volume, launch_path):
                batch.put_file(io.BytesIO(json.dumps({"launch_id": "restore"}).encode()), launch_path)
            for name in ("train.log", "attempts.jsonl"):
                if (tmp / name).exists():
                    batch.put_file(str(tmp / name), f"/runs/{hat}/restored/{step:06d}_{name}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if remote_call("volume_sha", hat, step)["dosyalar"] != expected:
        die("Geri yükleme sonrası özet doğrulaması BAŞARISIZ (Volume'daki dosyalar tar ile aynı değil). Eğitim başlatılmadı.")
    print(f"✅ adım {step} checkpoint'i Volume'a geri yüklendi ve özetleri doğrulandı ({len(expected)} dosya)")


def check_same_image(manifest: dict) -> None:
    """Eğitim aynı paket sürümleriyle sürsün: Modal imajı manifest'teki sürümlerle karşılaştırılır."""
    differences = L.compare_versions(manifest.get("paket_surumleri", {}), remote_call("env_info"))
    if differences:
        die("Modal imajındaki paket sürümleri manifest ile aynı değil:\n  " + "\n  ".join(differences)
            + "\nAynı git commit'inde olduğunuzdan emin olun; sürümler değiştiyse sabit sürümü/commit güncellenmeli.")


def cmd_devam(args):
    kisi, hat = L.check_kisi(args.kisi), L.check_hat(args.hat)
    require_profile()
    hat_dir = ITER_DIR / hat
    parent = L.pick_parent(hat_dir, args.sec)
    if parent is None:
        die(f"{hat_dir} içinde iter_*.tar yok. Drive'dan son iterasyonu indirip bu klasöre koyun (ilk tur için `basla`).")
    manifest = L.verify_tar(parent["yol"], "iter")  # sha256 + üye güvenliği
    L.check_git(REPO, manifest.get("git_commit"))
    sabit_manifest = L.verify_tar(pick_sabit(args.sabit, manifest.get("sabit_surumu")), "sabit")
    L.check_hat_and_sabit(manifest, hat, L.manifest_digest(sabit_manifest), sabit_manifest["surum"])

    cfg = dict(manifest["config"])
    data_volume, runs_volume = volumes()
    check_sabit_installed(data_volume, sabit_manifest, cfg["dataset"])
    check_same_image(manifest)
    start_step = manifest["adim"]
    target_step = start_step + args.adim
    timeout = L.check_steps_allowed(cfg, args.adim, spent_now(), args.max_timeout_min)
    restore_checkpoint(hat, parent["yol"], manifest, runs_volume)
    cfg.update(steps=target_step, timeout_min=timeout)
    returncode = run_round(cfg, hat, kisi, sabit_manifest, start_step, parent)
    if returncode != 0:
        die(f"Eğitim başarısız (kod {returncode}).")
    print(f"✅ Eğitim bitti (adım {start_step} → {target_step}). Şimdi: python cloud/devir.py paketle --hat {hat} --kisi {kisi}")


# ----------------------------------------------------------------------------------------------
# paketle / temizle / durum
# ----------------------------------------------------------------------------------------------


def volume_checkpoints(runs_volume, hat: str) -> list[tuple[int, str]]:
    """[(adım, uzak_yol)] büyükten küçüğe, tüm deneme klasörlerinden."""
    return train_checkpoints(lambda path: vol_list(runs_volume, path), hat)


def download_latest_complete(runs_volume, checkpoints, dest: Path) -> tuple[int, Path]:
    """En yeni TAM checkpoint'i indirir: (adım, yerel klasör). Yarım kalanlar atlanır."""
    for step, remote in checkpoints:
        local = dest / f"{step:06d}"
        for folder in L.ITER_DIRS:
            download_dir(runs_volume, f"{remote}/{folder}", local / folder)
        if train_entry.checkpoint_is_complete(local):
            return step, local
        print(f"⚠️ adım {step} checkpoint'i eksik/yarım, bir öncekine düşülüyor")
    die("Tam (doğrulanmış) checkpoint bulunamadı.")


def cmd_paketle(args):
    kisi, hat = L.check_kisi(args.kisi), L.check_hat(args.hat)
    require_profile()
    state = read_state(hat)
    if not state:
        die(f"'{hat}' için yerel durum yok; bu bilgisayarda `basla`/`devam` çalıştırılmamış.")
    L.check_git(REPO, None)
    _, runs_volume = volumes()
    raw_round = vol_read(runs_volume, f"/runs/{hat}/round_{state['launch_id']}.json")
    if raw_round is None:
        die("Bu turun bitiş kaydı (round_*.json) Volume'da yok: eğitim bitmemiş ya da başarısız olmuş. Paketlenmedi.")
    round_info = json.loads(raw_round)
    checkpoints = volume_checkpoints(runs_volume, hat)
    if not checkpoints:
        die("Volume'da checkpoint yok")
    iteration = (state["parent_iterasyon"] or 0) + 1
    tmp = Path(tempfile.mkdtemp(prefix=".paket_", dir=DM))
    try:
        step, checkpoint_dir = download_latest_complete(runs_volume, checkpoints, tmp)
        if step <= state["baslangic_adim"]:
            die(f"En yeni tam checkpoint (adım {step}) turun başlangıcından ({state['baslangic_adim']}) ileri değil.")
        logs = {}
        for name in ("train.log", "attempts.jsonl"):
            data = vol_read(runs_volume, f"/runs/{hat}/{name}")
            if data is not None:
                (tmp / name).write_bytes(data)
                logs[name] = tmp / name
        out = ITER_DIR / hat / L.iter_name(iteration, step, kisi)
        L.build_iter_tar(out, checkpoint_dir, logs, {
            "hat": hat, "iterasyon": iteration, "adim": step, "kisi": kisi, "parent": state["parent"],
            "parent_iterasyon": state["parent_iterasyon"], "politika": state["cfg"]["policy"],
            "git_commit": L.git_head(REPO), "config": state["cfg"], "sabit_surumu": state["sabit_surumu"],
            "sabit_manifest_ozeti": state["sabit_manifest_ozeti"], "paket_surumleri": round_info["paket_surumleri"],
            "gpu": round_info["gpu"], "tur_suresi_s": round_info["tur_suresi_s"],
        })
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"✅ {out} ({out.stat().st_size / 1e6:.0f} MB) — iterasyon {iteration}, adım {step}, ebeveyn: {state['parent']}")
    print(f"   Bu dosyayı tarayıcıdan Drive'daki Data_Model/iterasyonlar/{hat}/ klasörüne yükleyin.")


def cmd_temizle(args):
    hat = L.check_hat(args.hat)
    require_profile()
    _, runs_volume = volumes()
    checkpoints = volume_checkpoints(runs_volume, hat)
    if len(checkpoints) < 2:
        print("Silinecek eski checkpoint yok (en son checkpoint'e dokunulmaz).")
        return
    iterations = L.scan_iterations(ITER_DIR / hat)
    for it in iterations:
        L.verify_tar(it["yol"], "iter")  # yalnızca doğrulanmış paketler "paketlenmiş" sayılır
    packaged_steps = {it["adim"] for it in iterations}
    (latest_step, _), *older = checkpoints
    # Aynı adım başka bir deneme klasöründe de olabilir; en son adım hiçbir kopyasıyla silinmez
    removable = [(step, path) for step, path in older if step in packaged_steps and step != latest_step]
    unpackaged = [step for step, _ in older if step not in packaged_steps]
    print(f"En son (korunur): adım {latest_step}. Silinebilir (paketlenmiş+doğrulanmış): {[step for step, _ in removable]}. "
          f"Paketlenmediği için korunan: {unpackaged}")
    if not args.onayla:
        print("Kuru çalıştırma. Gerçekten silmek için --onayla ekleyin (yalnızca KENDİ Volume'unuz; yerel tar ve Drive etkilenmez).")
        return
    for _, path in removable:
        runs_volume.remove_file(path, recursive=True)
        print(f"🗑  silindi: {path}")


def print_account_status(iterations: list[dict]) -> None:
    """Kişinin kendi Modal hesabı: harcama, alınabilecek adım, veri kümesi kurulu mu."""
    import yaml

    spent = spent_now()
    print(f"bu ay harcanan (kredi): {spent:.2f} USD / {L.CREDIT_USD:.0f} USD, güvenlik payı {L.CREDIT_MARGIN_USD:.0f} USD")
    for policy in ("act", "smolvla"):
        cfg = yaml.safe_load((REPO / "configs" / "training" / f"{policy}.yaml").read_text())
        print(f"  azami --adim ({policy}): {L.max_steps(cfg, L.available_budget(spent))}")
    sabit = sabit_files()
    if sabit and iterations:
        sabit_manifest = L.read_manifest(sabit[max(sabit)], "sabit")
        data_volume, _ = volumes()
        name = dataset_for(iterations[-1]["manifest"]["config"], sabit_manifest)
        installed = vol_read(data_volume, sabit_marker_path(name))
        print(f"sabit Volume'unuzda: {'kurulu' if installed else 'KURULU DEĞİL (`kur`)'}")


def cmd_durum(args):
    hat = L.check_hat(args.hat)
    has_profile = profile_ok()
    print(f"Modal profili: {'var' if has_profile else 'YOK (kendi bilgisayarınızda `modal setup`)'}")
    print(f"sabit (yerel): {[path.name for path in sabit_files().values()] or 'YOK'}")
    iterations = []
    try:
        iterations = L.scan_iterations(ITER_DIR / hat)
    except L.DevirHata as e:
        print(f"⚠️ {e}")
    if iterations:
        print(f"yerel son iterasyon: {iterations[-1]['ad']} (adım {iterations[-1]['adim']})")
    else:
        print("yerel iterasyon: YOK (ilk tur için `basla`)")
    try:
        L.pick_parent(ITER_DIR / hat)
    except L.CatallanmaHatasi as e:
        print(f"⚠️ {e}")
    print(f"sıradaki iterasyon no: {iterations[-1]['iterasyon'] + 1 if iterations else 1}")
    if has_profile:
        print_account_status(iterations)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="cmd", required=True)

    durum = commands.add_parser("durum")
    durum.add_argument("--hat", required=True)
    durum.set_defaults(fn=cmd_durum)

    sabit_olustur = commands.add_parser("sabit-olustur")
    sabit_olustur.add_argument("--surum", type=int, required=True)
    sabit_olustur.add_argument("--veri", required=True)
    sabit_olustur.add_argument("--act-veri")
    sabit_olustur.set_defaults(fn=cmd_sabit_olustur)

    kur = commands.add_parser("kur")
    kur.add_argument("--sabit")
    kur.set_defaults(fn=cmd_kur)

    basla = commands.add_parser("basla")
    basla.add_argument("--hat", required=True)
    basla.add_argument("--config", required=True)
    basla.add_argument("--kisi", required=True)
    basla.add_argument("--adim", type=int, required=True)
    basla.add_argument("--sabit")
    basla.add_argument("--max-timeout-min", type=int, default=DEFAULT_MAX_TIMEOUT_MIN)
    basla.set_defaults(fn=cmd_basla)

    devam = commands.add_parser("devam")
    devam.add_argument("--hat", required=True)
    devam.add_argument("--kisi", required=True)
    devam.add_argument("--adim", type=int, required=True)
    devam.add_argument("--sec", help="çatallanmada devam edilecek iter_*.tar dosyası")
    devam.add_argument("--sabit")
    devam.add_argument("--max-timeout-min", type=int, default=DEFAULT_MAX_TIMEOUT_MIN)
    devam.set_defaults(fn=cmd_devam)

    paketle = commands.add_parser("paketle")
    paketle.add_argument("--hat", required=True)
    paketle.add_argument("--kisi", required=True)
    paketle.set_defaults(fn=cmd_paketle)

    temizle = commands.add_parser("temizle")
    temizle.add_argument("--hat", required=True)
    temizle.add_argument("--onayla", action="store_true")
    temizle.set_defaults(fn=cmd_temizle)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except L.DevirHata as e:  # alt komutların tüm beklenen hataları burada kullanıcıya yazdırılır
        die(str(e))


if __name__ == "__main__":
    main()
