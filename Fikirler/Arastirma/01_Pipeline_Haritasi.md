# Pipeline haritası

Bu dosya bileşenleri ve dayandıkları kaynakları listeler; öneri içermez. "Zayıflık düzeyi" sütunu literatür kanıtının ve projedeki ölçümün durumunu özetleyen bir `[Çıkarım]`tır:

- **Yüksek kanıt**: literatürde bu bileşene doğrudan ölçülmüş ciddi zayıflık var.
- **Orta kanıt**: yakın çalışmalar veya hakemsiz ölçümler işaret ediyor.
- **Düşük kanıt**: az veya dolaylı kanıt.
- **Projede ölçülmedi**: zayıflığın bizde olup olmadığı bilinmiyor; tam eğitim yapılmadı, kısa denemeler var (`YAPILANLAR.md` §16).

Kaynak: Hazır / Uyarlama / Bizim.

| Halka | Bileşen | Kod veya ayar | Kaynak türü | Dayandığı kaynak | Literatür zayıflığı | Projede durum |
|---|---|---|---|---|---|---|
| 1. Ses yakalama | Bas-konuş / enerji VAD (RMS eşiği 0,02) | `speech/audio_recorder.py` | Bizim | – | Orta kanıt: RMS en iyi MCC 0,11, Silero 0,72 ([2601.17270](https://arxiv.org/abs/2601.17270)) | Gürültüde ölçülmedi |
| 2. ASR | faster-whisper (`language="tr"`, `vad_filter`, alan `initial_prompt`/hotwords; GPU float16, CPU int8) | `speech/stt_engine.py` | Hazır + ayar | [Whisper](https://arxiv.org/abs/2212.04356), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), Silero (gömülü) | Orta kanıt: halüsinasyon ([2501.11378](https://arxiv.org/abs/2501.11378)); Türkçe genel WER; kısa komut ölçümü yok | Kısa komut WER'i ölçülmedi |
| 3. Komut ayrıştırma | Kural tabanlı, Türkçe ekler, rapidfuzz eşik 85/75, onay akışı | `speech/command_parser.py`, `voice_commander.py` | Bizim | – | Düşük kanıt: Türkçe kıyas bulunamadı; İngilizce hibrit çalışma [2604.04233](https://arxiv.org/abs/2604.04233) | Birim testli; gerçek ses üzerinde ölçülmedi |
| 4. Komut modeli | `Command`, 5 slot, 336 geçerli, 30 held-out | `commands/schema.py`, `queue.py`, `configs/commands/heldout_commands.json` | Bizim | – | Orta kanıt: B'deki held-out çalışmaları | Holdout tasarımı: (manipüle,ilişki) ve (referans,ilişki) çiftleri eğitimde kalacak şekilde deterministik seçim |
| 5. Talimat metni | Sabit İngilizce, 5 şablon, tohumlu paraphrase | `commands/schema.py` | Bizim | – | Orta kanıt: yeniden ifadede 22–52 puan ([2603.28301](https://arxiv.org/abs/2603.28301)) | Eval `--paraphrase` seçeneği var; ölçülmedi |
| 6. Görev ortamı | ManiSkill3, 9 nesne, 5 ilişki, Δ=0,06 m, 600 adım, 20 Hz | `envs/multi_shape_task.py`, `shape_objects.py` | Uyarlama | [ManiSkill3](https://arxiv.org/abs/2410.00425), SAPIEN | Düşük kanıt: PhysX kavrama doğruluğu kıyası bulunamadı; issue başlıkları | Scripted başarı %92,9 (250 bölüm) |
| 7. Kinematik | Saf numpy FK, eğim kısıtlı DLS IK | `robots/kinematics.py` | Bizim | DLS literatürü | Düşük kanıt: QP alternatiflerle kıyas bulunamadı | Scripted hatalarının çoğu IK erişilemez |
| 8. Kontrolcü | `pd_joint_pos`, mutlak 7 boyutlu eylem | `robots/controllers.py` | Uyarlama | ManiSkill | Orta kanıt: delta/mutlak ([2602.23408](https://arxiv.org/abs/2602.23408)) | Ölçülmedi |
| 9. Teleop | Telefon WebXR, EMA 0,35, adım sınırı, debriyaj; PS4/klavye | `teleop/phone_webxr.py`, `action_source.py` | Uyarlama (Side_project'ten kopya) | RoboTurk, COBALT, ARCore/WebXR | Düşük kanıt: politika başarısına etkisi bulunamadı | 3 bölüm; teleop ~2,4× uzun |
| 10. Scripted demo | Yaklaş-kavra-kaldır-taşı-bırak | `envs/scripted_policy.py`, `scripts/generate_scripted_demos.py` | Bizim | – | Orta kanıt: karışım/dilüsyon ([2604.13645](https://arxiv.org/abs/2604.13645), [2603.00592](https://arxiv.org/abs/2603.00592)) | Karışım denenmedi |
| 11. Kayıt | LeRobot v3, sidecar, video | `recording/writer.py`, `session.py` | Hazır + uyarlama | LeRobot 0.4.4 | Düşük kanıt (format) | Doğrulama betiği geçiyor |
| 12. Veri doğrulama | Şema, kapsama, sızıntı | `scripts/validate_dataset.py` | Bizim | – | – | Çalışıyor |
| 13. ACT türev veri | Komut → 17 boyut one-hot `environment_state` | `commands/onehot.py`, `make_act_dataset.py` | Bizim | – | Bulunamadı (yapılandırılmış vs serbest dil kıyası) | Ölçülmedi |
| 14. Politika A | ACT: `chunk_size 50`, `n_action_steps 50` | `configs/training/act.yaml`, LeRobot | Hazır | [ACT](https://arxiv.org/abs/2304.13705) | Orta kanıt: chunk yürütme ufku; özgün repo decoder notu | Ezber iyi, kapalı çevrim 0/5 |
| 15. Politika B | SmolVLA `smolvla_base`: `chunk 50`, `n_action_steps 50`, `tokenizer_max_length 48`, `freeze_vision_encoder=true`, `train_expert_only=true`, 3. kamera boş, 256×256 giriş | `configs/training/smolvla.yaml`, HF `config.json` | Hazır | [SmolVLA](https://arxiv.org/abs/2506.01844) | Yüksek kanıt: talimat izleme ve kompozisyon ([2602.24143](https://arxiv.org/abs/2602.24143)), yürütme ufku ([#4614](https://github.com/huggingface/lerobot/issues/4614)) | Ezber iyi, kapalı çevrim 0/5; tam eğitim yok |
| 16. Eğitim | Modal, A10/L4, kişi başı aylık 30 USD | `cloud/*` | Bizim | Modal, LeRobot | Düşük kanıt (Modal özel kaynak yok) | Çalışıyor |
| 17. Altyapı sürümü | LeRobot 0.4.4, torch 2.6, transformers 4.57.6, Python 3.10 | Modal imaj, `~/.venvs/lerobot` | Hazır | [Sürüm notları](https://github.com/huggingface/lerobot/releases) | Orta kanıt: 0.6.0/0.6.1/0.7.0'da SmolVLA düzeltmeleri; bkz. H | Etkisi ölçülmedi |
| 18. Devir | Tar + manifest + sha256 | `cloud/devir.py`, `devir_lib.py` | Bizim | – | – | Testli |
| 19. Değerlendirme | Varsayılan 45 eğitim + 30 held-out + 10 sahne × 3 komut; `policy_stats` | `scripts/eval_policy.py` | Bizim | LIBERO benzeri | Orta kanıt: B ve G'deki ayrık metrikler | Kısa denemelerde 5–7 bölüm; varsayılan koşu yapılmadı |
| 20. Açık çevrim | MAE karşılaştırması | `scripts/open_loop_check.py` | Bizim | – | Orta kanıt: [2606.00253](https://arxiv.org/abs/2606.00253) toplam hatayı yanıltıcı buluyor | Çalışıyor |
| 21. Çıkarım | RTX 4060 8 GB, senkron chunk | Yerel | Hazır | [RTC](https://arxiv.org/abs/2506.07339), [2609.14146](https://arxiv.org/abs/2609.14146) | Orta kanıt: chunk sınırı; ONNX Spatial düşüşü | SmolVLA GPU tepe 925 MiB; ~370 ms tek seferlik sıçrama |
| 22. Sim-to-real | Yok (donanım bekleniyor) | – | – | ManiSkill, SO-101 kıyası | Orta kanıt: düşük maliyetli kolda yürütme kararsızlığı ([2606.08881](https://arxiv.org/abs/2606.08881)) | Kapsam dışı (şimdilik) |

## Bileşen bağımlılığı (özet akış)

```text
Türkçe ses → [1] → [2] → [3] → [4] → Komut JSON
                                      ├→ [6] env.reset
                                      ├→ [5] İngilizce talimat → [15] SmolVLA
                                      └→ [13] one-hot 17B → [14] ACT
[6]+[7]+[8] ← [9] teleop / [10] scripted → [11] kayıt → [12] → [16] Modal eğitim → [19]/[20] → [21]
```

## Kapsam dışı bırakılan eski kod

`Teleoperasyonlar/`, `utils/teleop_ps4.py`, eski PickCube ortamları ve `Side_project/` bu tabloya alınmadı (`Side_project/` dokunulmazdır).
