# Kol ve nesne dosyaları

```text
assets/
├── urdf/mahut_kol.urdf   # kol: eklemler, limitler, servo tork/hızı, kütleler, çarpışma şekilleri, TCP
├── urdf/mahut_kol.json   # URDF'in anlatamadığı kıskaç verisi
├── meshes/*.stl          # kolun parçaları
└── objects/              # görev nesneleri (python -m mahut_kol.envs.prism_mesh)
```

URDF, JSON ve mesh'leri `scripts/arm/mjcf_to_urdf.py` birlikte yazar; elle düzenlenmez ve birbirinden ayrı
güncellenmez (mesh'lerin yerel eksenleri URDF'teki yerleşimle eşleşir). Kolu bilen bütün kod bu iki dosyayı
`mahut_kol.robots.kinematics` üzerinden okur.

`mahut_kol.json`:
- `gripper.servo_rad`, `gripper.finger_m`: servo açısı (rad) → parmak kayması (m) tablosu. İkisi de artan;
  uçları URDF'teki parmak limitleriyle aynı.
- `gripper.grasp_depth_m`: kavranan nesnenin merkezinin TCP'den yaklaşma yönünde uzaklığı.

## Başka bir kaynaktan gelen URDF

Kolun uyması gereken sözleşme `robots/kinematics.py` başında yazar. Ayrıca SAPIEN için:
- Her link'in kütlesi, ataleti ve çarpışma şekli olmalı; eksik ya da sıfır atalet simülasyonu bozar.
- Çarpışma mesh'lerinin dışbükey zarfı alınır. İçbükey parçayı (ör. parmak) kutulara bölün.
- `<limit effort velocity>` motorun gerçek tork ve hız sınırı olmalı; simülasyon bunları kullanır.

Yeni kolu devreye alma adımları: `PROJE_REHBERI.md` §6, "Yeni ya da değişmiş kol".
