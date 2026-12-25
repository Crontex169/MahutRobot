# Arama günlüğü

Tarih: 2026-11-09. Araçlar: WebSearch (standard), arXiv API (`export.arxiv.org`), arXiv HTML tam metin (ar5iv yedekli), GitHub REST API (anonim, saatte 60 istek), GitHub atom beslemesi, Hugging Face model API.

Sınırlamalar:
- GitHub API anonim limiti (60/saat) nedeniyle mink, pink, SAPIEN ve binomial_cis için yalnızca son commit bakıldı; bu repoların issue'ları okunmadı.
- `gh` CLI bu ortamda yok.
- Bazı siteler otomatik erişimi engelledi (Medium, iris.unicampania.it, MDPI DOI, uni-halle bot denetimi, TÜBİTAK PDF).
- Arama özeti ile görülen kaynaklar yazıda belirtildi; özetler kaynak sayılmadı, sayılar mümkünse tam metinden doğrulandı.

Sonuç kodu: **Y** yararlı · **K** kısmi · **N** doğrudan sonuç bulunamadı (aşağıdaki "bulunamayanlar" listesi bunlardır).

## B. Dil temellendirme
| Sorgu | Sonuç |
|---|---|
| vision-language-action models language grounding failure ignore instruction counterfactual evaluation arXiv 2025 | Y (LIBERO-CF, BeTTER) |
| VLA compositional generalization unseen object attribute combinations benchmark robot manipulation 2025 2026 | Y (2602.24143, ACT-VLA, AC-VLA) |
| VLM spatial reasoning weakness left right evaluation SpatialVLM What's Up Spatial-MM paper frame of reference | K (What's Up; diğerleri ayrı) |
| SpatialVLA spatial representations ...; language conditioning FiLM vs cross attention relational placement | K (SpatialVLA; FiLM kıyası yok) |
| object-centric representation language-conditioned manipulation slot attention attribute binding ... 2025 | K (SlotVLA, OBEYED, STORM) |
| structured command vs free-form natural language robot policy comparison one-hot goal encoding ... | **N** (yapılandırılmış vs serbest dil kıyası bulunamadı) |
| FiLM language conditioning versus concatenation cross-attention robot policy comparison ... | K (yalnız ablasyonlar) |
| SmolVLA evaluation independent results language ignored issue LIBERO comparison pi0 ACT success rate reproduce | K |
| spatial relation placement "left of" robot policy VLA egocentric frame ambiguity ... | K (VLM, VLA yok) |
| SlotVLA ... ; OBEYED-VLA ... | Y |

## A. Politikalar
| Sorgu | Sonuç |
|---|---|
| small dataset fine-tuning pi0 pi0.5 SmolVLA OpenVLA comparison low-cost arm SO-100 real robot benchmark independent evaluation 2026 | K (topluluk raporları; sonra 2606.08881 bulundu) |
| action chunking temporal ensembling ACT weaknesses compound error analysis ... | Y (2608.02547) |
| cross-embodiment transfer pretrained VLA different kinematics action representation joint space vs end-effector 5-DOF fine-tuning degradation | K; **N** (5-DOF özel ölçüm) |
| lightweight open vision-language-action models 2026 VLA-Adapter NORA SmolVLA2 X-VLA pi0.6 GR00T N1.6 ... | K (Evo-1, NanoVLA, EdgeVLA) |
| SmolVLA training tips GitHub issues low success rate finetune ... | Y (issue'lara yönlendirme) |
| "ACT" vs "SmolVLA" vs "Diffusion Policy" small dataset comparison simulation ManiSkill LeRobot ... 2026 | **N** (ManiSkill'de üç model kıyası) |

## C. İngilizce dışı dil
| Sorgu | Sonuç |
|---|---|
| multilingual VLA non-English instructions LIBERO translation success drop ACL 2026 Dong language dependence | Y |
| Turkish language robot instruction following VLM; agglutinative language CLIP SigLIP performance multilingual VLM evaluation Turkish benchmark | **N** |
| "Beyond English" multilingual gap VLA arXiv 2026 | Y |
| multilingual CLIP SigLIP Turkish captions performance morphological agglutinative ... TasvirEt | **N** (morfoloji analizi); K (Türkçe altyazılama) |
| machine translation layer versus direct multilingual training VLA ... | K; **N** (kontrollü MT kalite kıyası) |

## D. Ses ve komut
| Sorgu | Sonuç |
|---|---|
| Whisper Turkish ASR fine-tuning WER Common Voice Turkish benchmark comparison large-v3 faster-whisper Turkish short commands | K; **N** (kısa komut ölçümü) |
| Turkish speech recognition Whisper evaluation paper WER Turkish morphology agglutinative ASR benchmark arXiv 2024 2025 | Y (2307.04765, Electronics 2024) |
| Evaluating Whisper Turkish LoRA fine-tuning Electronics 2024 13 4227 ... | Y |
| faster-whisper CTranslate2 accuracy difference vs openai whisper latency benchmark int8 float16 quantization WER impact | K; **N** (WER eşitliği ölçümü) |
| Silero VAD vs energy-based VAD evaluation noise comparison benchmark WebRTC pyannote short utterances paper | K (2601.17270); **N** (kısa konuşma + pyannote) |
| Whisper hallucination short audio silence no_speech_prob confidence calibration word-level confidence ASR error detection initial prompt keywords | K; **N** (kalibrasyon, initial_prompt) |
| Careless Whisper speech-to-text hallucination harms paper; Whisper non-speech hallucination study looping 2025 | Y |
| robot command semantic parsing LLM grammar-constrained output small language model vs rule-based slot filling structured generation GBNF comparison | K; **N** (küçük model + GBNF vs kural) |
| robot asks for clarification ambiguous instruction KnowNo conformal prediction uncertainty LLM planner; speech ASR errors HRI clarification 2025 | K; **N** (ASR hatası + açıklama) |
| voice command robot speech recognition errors impact Whisper LLM correction robot manipulation spoken instructions evaluation noise 2025 | K |
| Turkish NLP lightweight LLM slot filling Turkish intent recognition ATIS Turkish rule-based morphological analyzer Zemberek comparison | K; **N** (LLM vs kural Türkçe) |

## E. Veri
| Sorgu | Sonuç |
|---|---|
| MimicGen SkillMimicGen DexMimicGen data generation results; synthetic scripted demonstrations mixed with human demonstrations ... sampling weights | K; **N** (insan+scripted karışım ağırlığı) |
| smartphone teleoperation robot data RoboTurk WebXR ARCore phone teleop arm low-cost data quality comparison GELLO UMI ALOHA demonstration quality | K (COBALT); **N** (politika başarısı üzerinden kıyas) |
| demonstration speed variability temporal scale imitation learning action chunk mixed-speed demonstrations policy failure slow human teleop pauses filtering idle frames | K; **N** (idle frame, karışık hız etkisi) |
| how many demonstrations needed imitation learning data diversity coverage study robot manipulation scaling results object pose diversity vs quantity 2025 | Y |
| image augmentation domain randomization robot imitation learning VLA comparison color jitter crop robustness sim-to-real visual policy RoboEngine GreenAug 2025 | K; **N** (renk/kırpma doğrudan kıyas) |
| sim-and-real co-training weighting mixing dataset human demos synthetic demos imitation sampling ratio domain imbalance results "co-training" | Y |

## F. Simülasyon ve kontrol
| Sorgu | Sonuç |
|---|---|
| ManiSkill3 benchmark paper GPU parallelized rendering limitations contact accuracy SAPIEN PhysX grasp friction sim-to-real known issues | K (§V sınırları tam metinden) |
| joint space vs end-effector action space imitation learning comparison absolute joint position delta action policy learning results study relative actions UMI ACT | Y (2602.23408) |
| SO-100 SO-101 sim-to-real low-cost arm backlash calibration servo STS3215 system identification imitation policy transfer problems paper 2025 2026 | **N** (hakemli) |
| damped least squares inverse kinematics 5-DOF underactuated arm constraint orientation pitch singularity comparison mink pink differential IK QP | K; **N** (doğrudan kıyas) |
| physics engine contact accuracy comparison grasping simulation PhysX vs MuJoCo Drake benchmark friction slip manipulation sim-to-sim policy transfer study | **N** |
| SO-100 ManiSkill sim2real RGB policy lerobot-sim2real results domain randomization low-cost arm visual sim-to-real paper | K (Squint, docs) |

## G. Değerlendirme
| Sorgu | Sonuç |
|---|---|
| statistical reporting robot manipulation evaluation few trials confidence intervals rliable "robot learning" reproducibility best practices success rate Wilson Bayesian evaluation | Y (Vincent 2024) |
| LIBERO CALVIN RLBench ARNOLD VLABench evaluation protocol unseen task language-conditioned benchmark comparison metrics; failure taxonomy robot policy evaluation language sensitivity metric | K |
| robot policy failure mode taxonomy categorization VLA failures grasp placement wrong object analysis automatic failure classification VLM eval 2025 2026 | Y |

## H. Altyapı
| Sorgu | Sonuç |
|---|---|
| LeRobot 0.5 0.6 0.7 release notes breaking changes dataset format SmolVLA changelog what changed since 0.4.4 | K (sonra GitHub Releases API) |
| Modal GPU training robot policy LeRobot experience; SmolVLA quantization ONNX torch.compile inference speed RTX consumer GPU ... | K; **N** (Modal + LeRobot deneyim yazısı) |

## I. Diğer
| Sorgu | Sonuç |
|---|---|
| VLA failure detection recovery online uncertainty estimation policy FAIL-Detect robot runtime monitor action chunk ensemble disagreement 2025 2026 | Y |
| action smoothing inference latency compensation VLA real-time chunk jitter policy delay async inference real-time action chunking robot smooth execution study | Y (RTC) |
| safety layer learned robot policy joint limits collision action filter control barrier function VLA runtime safety shield low-cost arm | K; **N** (düşük maliyet kol eklem limiti) |
| gripper closure action imbalance imitation learning binary gripper event loss weighting keyframe upweight grasp phase policy failure critical phases | K; **N** (gripper ağırlıklı kayıp) |
| spatial prompt conditioning visual trace bounding box overlay VLA instruction grounding object mask input policy pointing "reference object" goal image robot manipulation visual cue following LIBERO-VIFO | Y |

## GitHub arama sorguları
- `repo:huggingface/lerobot smolvla is:issue` (249 sonuç, yorum sayısına göre ilk 22)
- `repo:huggingface/lerobot smolvla language instruction is:issue`
- `repo:SYSTRAN/faster-whisper hallucination is:issue`, `repo:SYSTRAN/faster-whisper Turkish` (Türkçe için 2 sonuç, ilgisiz)
- `repo:mani-skill/ManiSkill friction grasp is:issue`, `... sim2real is:issue`, `... contact force is:issue`

## Bulunamayanlar (özet)
"Bulamadım" ≠ "yok". Aşağıdakiler yukarıdaki sorgularda doğrudan çalışma çıkmayan konulardır:

1. VLA'da Türkçe talimat ölçümü; sondan eklemeli dilin VLM tokenizasyonuna etkisi.
2. Yapılandırılmış komut (one-hot/slot) ile serbest dil politikasının kıyası.
3. ManiSkill'de ACT, SmolVLA, Diffusion Policy üçlü kıyası (aynı dataset, az demo).
4. Nesne × ilişki × referans düzeyinde VLA kompozisyon holdout'u.
5. 5-DOF kol için önceden eğitilmiş VLA ince ayar ve DOF farkının kayıp/başarı etkisi.
6. Kısa Türkçe robot komutu ASR ölçümü.
7. faster-whisper int8 ve float16 arasında hakemli WER karşılaştırması.
8. Küçük Türkçe LLM + grammar ile kural tabanlı çözümleyici kıyası.
9. ASR belirsizliği ile açıklama isteme birleşimi.
10. Telefon teleopu ile GELLO/UMI karşılaştırmasının öğrenilen politika başarısına etkisi.
11. İnsan + scripted karışımında örnekleme ağırlıkları.
12. Karışık hızlı demolar ve boşta kare filtresi etkisi.
13. PhysX kavrama/sürtünme doğruluğu için güncel karşılaştırmalı çalışma.
14. Modal üzerinde LeRobot eğitimiyle ilgili karşılaştırılabilir kaynak.
15. Gripper olayına ağırlık veren kayıp fonksiyonu kanıtı.

## İkinci aşama (fikir yürütme) sorguları

Tarih: 2026-11-09. WebSearch (standard), arXiv HTML, GitHub HTML; GitHub API yine sınıra takıldı (#3433, #3434, #4292, #4019 için API yanıtı alınamadı, #4019 HTML ile okundu).

| Sorgu | Sonuç |
|---|---|
| same scene different instructions counterfactual demonstrations pairing training data VLA instruction following contrastive 2026 | K (LIBERO-CF, 2606.23641); **N** (eğitim verisi olarak eşli karşı-olgusal demo) |
| structured symbolic goal vs natural language conditioning robot imitation policy comparison object-centric pointing visual prompt relational pick and place VLA | K (MBZUAI tezi, RoVI, VP-VLA, VLA Grounder); **N** (aynı politikada yapılandırılmış ve doğal dil kıyası) |
| spatial relation placement "to the left of" compositional held-out object relation reference VLA benchmark unseen combination 2026 | K (2602.24143, gSCAN, MultihopSpatial); **N** (robot politikasında nesne × ilişki × referans holdout) |
| Turkish frame of reference "front" "önünde" relative reflection translation spatial language | K (Atak & Uzun 2019); **N** (iç önü olmayan nesnede Türkçe tercih) |
| Turkish voice command robot arm Whisper LLM manipulation speech interface evaluation | K (2018 MFCC kol, başlık düzeyinde kobot makalesi); **N** (Türkçe Whisper + kol ölçümü) |
| noise injection scripted expert demonstrations BC covariate shift DART recovery states diffusion policy ACT simulation 2025 | Y (DART, 2507.09061); **N** (ACT/flow üzerinde doğrudan ölçüm) |
| Visual goal conditioning pick-and-place pixel-space UV goal conditioning thesis MBZUAI | Y |
| lerobot SmolVLA fix uint8 images normalize PR 4292; loss normalization PR 3434; freeze VLM 4019 | Y (kısmi) |
| lerobot "actions_id_pad" SmolVLA typo action_is_pad padding mask | **N** (arama sonucu yok; bulgu doğrudan v0.4.4 kaynağından) |
