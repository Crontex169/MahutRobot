# Betikler

Depo içinde kullanılan bağımsız araçlar; pip paketine girmezler. Günlük işler için `mahut-*` komutları vardır
(`PROJE_REHBERI.md`). Hepsi `Main_project/` içinden çalıştırılır.

## `arm/`: kol tasarımı ve denetimi

Kol değişince yalnızca ilk ikisi yeter: `mjcf_to_urdf.py`, sonra `check_arm.py`.

| Betik | Ne yapar |
|---|---|
| `mjcf_to_urdf.py` | CAD'den gelen MJCF'ten URDF, kıskaç verisi (JSON) ve mesh üretir |
| `check_arm.py` | Aşağıdaki üç denetimi ve kameraları (`task/render_task_cameras.py`) koşar; kalan olursa değişecek sabiti yazar |
| `check_urdf.py` | Kütleler, çarpışma şekilleri, kolun kendine çarpması |
| `check_robot_control.py` | Servo cevabı, kavrama ve bırakma eşiği |
| `compute_workspace.py` | Kolun ulaştığı alan ve görev sahnelerinde plan kurulabilmesi |
| `dh_parameters.py` | URDF'ten DH tablosu ve çizimleri (`docs/DH.md`) |
| `arm_capacity.py` | Taşınabilecek yük ve servo torkları |
| `grasp_benchmark.py`, `reach_benchmark.py` | Kavrama ve erişim haritaları (`docs/yeni_kol/*.txt`) |

## `task/`: görev sahnesi ve veri

| Betik | Ne yapar |
|---|---|
| `view_multi_shape.py` | Sahneyi pencerede gösterir |
| `render_task_cameras.py` | İki kameranın görüntüsünü çizer, yönleri ve görüş alanını denetler |
| `render_site_media.py` | Kılavuz sitesinin resim ve videolarını üretir |
| `open_loop_check.py` | Modelin eğitim verisindeki eylemi ne kadar iyi tekrarladığını ölçer |
| `make_heldout_split.py` | Eğitimde kullanılmayacak komutların üç kademeli listesi (bir kez çalıştırıldı) |

## `devices/`: elle denenen cihazlar

| Betik | Ne yapar |
|---|---|
| `test_ps4.py` | PS4 kolunun eksen ve tuşlarını yazar |
| `test_psmove.py` | PS Move'un küresini ve hareket yönlerini gösterir |
| `test_voice_command.py` | Türkçe komutu yazıdan, mikrofondan ya da ses dosyasından çözer |
| `teleop_maniskill_ps4.py` | PS4 kolu ya da klavyeyle kayıtsız sürüş |
