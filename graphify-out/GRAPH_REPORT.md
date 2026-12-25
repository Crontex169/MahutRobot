# Graph Report - MahutKol  (2026-12-18)

## Corpus Check
- 96 files · ~524,252 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 2054 nodes · 4020 edges · 153 communities (93 shown, 60 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 281 edges (avg confidence: 0.85)
- Token cost: 557,210 input · 0 output

## Community Hubs (Navigation)
- Turkish Instruction Matcher
- Shape Object Factory
- Cloud Training Tests
- Task Env & Robot Checks
- Devir CLI Tests
- Arm Capacity Analysis
- Devir CLI Commands
- Real-Sim LeRobot Driver
- Task Spec & Controller
- Goal Overlay UI
- Train Entry & Board Tests
- Research Topics
- Kinematics Core
- Balanced Command Queue
- Phone Teleop Mapping
- Voice Commander Tests
- STT Engine
- PS4 Controller
- Camera Render & Scripted
- Phone Action Source
- Scripted/Teleop Recording
- Command Parser Core
- Phone WebSocket Protocol
- Devir Library Checks
- arXiv HTML Conversion
- Gamepad/Keyboard Source
- Side Webcam Teleop Math
- Closed-Loop Evaluation
- ACT Derived Dataset
- URDF Check & Prism Mesh
- Paper Results Summary
- Side MediaPipe Hands
- LIBERO Eval Patching
- Command Schema
- Command Parser Tests
- Matcher Implementation
- Structural Variant Tests
- Scripted Pipeline Tests
- Audio Device Loading
- Mahut Cloud CLI
- Commands Package
- Scripted Policy Kinematics
- Dataset Writer Core
- Audio Recorder
- Side WebXR Server
- Modal Entry Points
- Modal App
- Text Command Source
- Parser Fuzzy Tests
- MahutRobot Agent
- Multi-Shape Task Env
- Manifest & MJCF Gripper
- VLADatasetWriter
- Turkish Confirmation Prompts
- Findings Report Overview
- Turkish Instruction Paths
- VQA Set Builder
- Phone Clutch Tests
- Translation Comparison
- Side HRI Survey
- Onehot Command Encoding
- Task Evaluate & Obs
- Turkish Text Normalization
- ActionSource Interface
- Side PS4 MuJoCo Teleop
- Side SO-100 IK Solver
- Side Webcam README
- Devir Tar Building
- Policy & VLA Comparison
- Command Validity Rules
- Dataset Validation
- Multi-Shape Integration Tests
- Side HRI Experiment
- Phone Background Server
- Relational Target Layout
- Env Rules Test Fixtures
- Side MuJoCo Main
- Backbone Pretest
- Side Phone Teleop README
- New Arm v2 & Reach Reports
- Devir Tar Safety
- Command Queue Heldout
- Gripper Servo Controller
- Side Prism Task Viewer
- Side WebXR Shared State
- Devir Credit Budget
- Workspace Computation
- Prism Mesh Tests
- Recording Writer Tests
- Side Viewer Proxy
- Arm Capacity & Camera Report
- Main Docs Index
- HRI Study Results
- Side Prism Task Logic
- Scripted Demo Images
- Robot Controllers
- Side SO-100 README
- Side Threaded Camera
- Matcher Findings
- Quaternion Delta Tests
- VQA Scenes 00-04
- VQA Scenes 05-09
- SO-ARM100 Model README
- Voice Pipeline Plan
- Phone FastAPI App
- Relational Math Tests
- STT Domain Prompt Tests
- Multi-Shape Env Prompt
- Data_Model Handoff Docs
- Project Spec Docs
- Hardware Info
- Turkish Fuzzy Stemming
- Paper Stage-1 Arms
- Paper para_runs Script
- Paper run_arms Script
- Variant run_sim Script
- SO-ARM100 Changelog
- Modal Training Prompt
- New Arm Prompts
- New Arm Report v1
- Devir Credit Usage
- Devir Dataset Names
- CAD to URDF Guide
- Collision-Free Spawn
- run_all.sh
- PM durum panosu
- Prompt 06: Turkish-instruction 4-VLA com
- Fizik motoru ve donanım düzeltme planı
- Faz 0 eval teşhis raporu
- kameralar_genel.png (overview render)
- Main_project README
- requirements
- LIBERO-Plus (arXiv 2510.13626)
- oracle_v1 invalid results (mislabeled)
- lerobot_robot_mahut
- mahut_kol
- MahutKol root README

## God Nodes (most connected - your core abstractions)
1. `CommandParser` - 32 edges
2. `Command` - 29 edges
3. `MahutKol` - 27 edges
4. `MultiShapeRelationalTask` - 27 edges
5. `DevirHata` - 25 edges
6. `BalancedCommandQueue` - 24 edges
7. `VoiceCommander` - 21 edges
8. `run_webcam_teleoperation()` - 21 edges
9. `MahutKinematics` - 21 edges
10. `PhoneActionSource` - 21 edges

## Surprising Connections (you probably didn't know these)
- `pi0.5 Modal calismasi (1,26 USD)` --semantically_similar_to--> `Modal egitim hatti ve devir sistemi`  [INFERRED] [semantically similar]
  Fikirler/Raporlar/06_vla_karsilastirma.md → BULGULAR_RAPORU.md
- `Alma/birakma ayri egim (alani x4)` --conceptually_related_to--> `Scripted politika (%93,3 basari)`  [INFERRED]
  Fikirler/Raporlar/08_kol_erisim_benchmark.md → BULGULAR_RAPORU.md
- `main()` --calls--> `make_env()`  [INFERRED]
  Paper/structral_change_test/test_variants.py → Main_project/src/mahut_kol/recording/session.py
- `ACT training config (chunk 50, A10/L4, cost model)` --implements--> `ACT / ALOHA`  [INFERRED]
  Main_project/configs/training/act.yaml → Fikirler/Arastirma/02_A_Politikalar_ve_VLA.md
- `Paper real/other ayrimi` --references--> `LIBERO benchmark`  [INFERRED]
  CLAUDE.md → Fikirler/Arastirma/02_A_Politikalar_ve_VLA.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Türkçe ses komut hattı** — fikirler_promptlar_tamamlanan_2026_11_03_turkish_speech_command_parser_audiorecorder, fikirler_promptlar_tamamlanan_2026_11_03_turkish_speech_command_parser_sttengine, fikirler_promptlar_tamamlanan_2026_11_03_turkish_speech_command_parser_commandparser, fikirler_promptlar_tamamlanan_2026_11_03_turkish_speech_command_parser_voicecommander [EXTRACTED 1.00]
- **Faz 0 değerlendirme teşhisi zinciri** — fikirler_promptlar_01_faz0_eval_teshis_doc, fikirler_iyilestirme_plani_faz0, fikirler_arastirma_firsatlar_f1, fikirler_arastirma_firsatlar_f2 [INFERRED 0.75]
- **Modal training & handover** — fikirler_promptlar_tamamlanan_vla_modal_egitim_prompt_modal_pipeline, main_project_docs_egitim_devir_kilavuzu_devir_sistemi, main_project_configs_training_smolvla_doc [INFERRED 0.85]
- **Turkce komutu duzeltme yollari** — bulgular_raporu_dogrudan_tr, bulgular_raporu_ceviri_kolu, bulgular_raporu_esleyici [EXTRACTED 1.00]
- **Kol v2 donanim analizi (erisim, kapasite, yay)** — fikirler_raporlar_08_kol_erisim_benchmark_erisim_bench, fikirler_raporlar_09_kol_kapasite_kamera_omuz_zayif, fikirler_raporlar_09_kol_kapasite_kamera_omuz_yayi, fikirler_raporlar_09_kol_kapasite_kamera_tasima_kapasite [INFERRED 0.85]
- **LIBERO'da karsilastirilan VLA'lar** — fikirler_raporlar_06_vla_karsilastirma_xvla, fikirler_raporlar_06_vla_karsilastirma_vla_adapter, fikirler_raporlar_06_vla_karsilastirma_pi05, fikirler_raporlar_06_vla_karsilastirma_smolvla [EXTRACTED 1.00]
- **Multi-shape relational task definition** — main_project_docs_vla_gorev_tanimlari_multishape_task, main_project_docs_vla_gorev_tanimlari_valid_commands_336, main_project_docs_vla_gorev_tanimlari_directions, main_project_docs_vla_gorev_tanimlari_success_criterion, main_project_docs_vla_gorev_tanimlari_cameras, main_project_docs_vla_gorev_tanimlari_workspace_box [EXTRACTED 1.00]
- **VLA data-to-eval flow** — main_project_proje_rehberi_dataset_schema, main_project_proje_rehberi_modal_training, main_project_proje_rehberi_act_onehot, main_project_proje_rehberi_smolvla, main_project_proje_rehberi_devir_handoff [EXTRACTED 0.95]
- **Arm reach and grasp design studies** — main_project_docs_yeni_kol_grasp_benchmark_tilt_grid, main_project_docs_yeni_kol_reach_benchmark_geometry_variants, main_project_docs_workspace_map_fk_ik_map, main_project_yapilanlar_yeni_kol_v2 [INFERRED 0.85]
- **Prior work on closed-list/rewriting precedents of the matcher idea** — paper_docs_other_kaynak_katalogu_paraphrase_consensus, paper_docs_other_kaynak_katalogu_vla_grounder, paper_docs_other_kaynak_katalogu_rephrase_before_you_act, paper_docs_other_kaynak_katalogu_gsr, paper_docs_other_kaynak_katalogu_cobovla [EXTRACTED 1.00]
- **Matcher evaluation chain: offline test, LIBERO-Para Turkish translation, closed-loop eval** — paper_docs_other_result_tables_matcher_offline, paper_docs_other_result_tables_para_closed_loop, paper_docs_other_kaynak_katalogu_libero_para, paper_docs_other_result_tables_labse [INFERRED 0.85]
- **Support for rejection design outside the VLA** — paper_docs_other_fikir_gorev_eslestirici_rejection, paper_docs_other_kaynak_katalogu_visa, paper_docs_other_kaynak_katalogu_drom, paper_docs_other_kaynak_katalogu_lfp, paper_docs_other_makale_notlari_vla_cannot_reject [INFERRED 0.85]
- **Three compared teleop interfaces (PS4, phone, camera)** — side_project_ps4_teleop, side_project_webxr_teleop, side_project_teleop_webcam, side_project_prism_task [EXTRACTED 0.95]
- **Measures pipeline: questionnaires and Friedman analysis** — side_project_nasa_tlx, side_project_sus, side_project_friedman_test, side_project_anket [EXTRACTED 0.90]

## Communities (153 total, 60 thin omitted)

### Community 0 - "Turkish Instruction Matcher"
Cohesion: 0.05
Nodes (62): fikir_gorev_eslestirici.md (closed-set task matcher idea), Matcher variants E1 embedding NN, E2 list-choosing LLM, E3 translation cascade, Evidence that VLA checkpoints memorize instruction sentences (single-word test), Rejection ('anlamadim') when match score is below threshold, Tasarim B: separate Turkish encoder to soft tokens (deferred idea), kaynak_katalogu.md (109-paper source catalog), Beyond English / MPCA (arXiv 2606.15714), Bring the Apple, Not the Sofa (arXiv 2510.07067) (+54 more)

### Community 1 - "Shape Object Factory"
Cohesion: 0.07
Nodes (11): _apply_mass(), build_cube(), build_cylinder(), build_manipulation_objects(), build_triangular_prism(), disable_actor_collision(), enable_actor_collision(), get_entity() (+3 more)

### Community 2 - "Cloud Training Tests"
Cohesion: 0.07
Nodes (43): _cfg(), test_build_argv_resume_only_overrides_steps(), test_build_argv_smolvla_has_rename_and_empty_cameras(), test_complete_checkpoint_accepted(), test_empty_file_rejected(), test_new_run_then_refuses_existing_without_resume(), test_only_partial_checkpoint_means_no_resume(), test_partial_checkpoint_rejected() (+35 more)

### Community 3 - "Task Env & Robot Checks"
Cohesion: 0.08
Nodes (14): grasp(), main(), step_response(), main(), plan(), setpose(), trial(), main() (+6 more)

### Community 4 - "Devir CLI Tests"
Cohesion: 0.07
Nodes (18): dm(), FakeVol, make_iter(), test_devam_stops_on_fork_before_any_remote_call(), test_restore_fails_if_post_upload_digest_differs(), test_restore_refuses_when_step_exists_with_different_content(), test_restore_skips_when_digest_same(), test_restore_uses_same_absolute_paths_and_verifies() (+10 more)

### Community 5 - "Arm Capacity Analysis"
Cohesion: 0.09
Nodes (16): cam_urdf(), check_against_sapien(), dyn_report(), dyn_run(), grav_torque(), link_frames(), _links(), static_report() (+8 more)

### Community 6 - "Devir CLI Commands"
Cohesion: 0.16
Nodes (29): check_sabit_installed(), cmd_basla(), cmd_devam(), cmd_durum(), cmd_kur(), cmd_paketle(), cmd_sabit_olustur(), cmd_temizle() (+21 more)

### Community 8 - "Task Spec & Controller"
Cohesion: 0.07
Nodes (31): Controller config: arm stiffness 400 damping 5; gripper servo->finger, front + wrist cameras 224x224, Relational directions FRONT/BACK/LEFT/RIGHT/TOP (delta 0.06 m), MahutKol-MultiShapeRelational-v1 task, success = placed AND released AND static, 336 valid commands (9x8x5-24), Object/target workspace x[0.10,0.22] y[-0.16,0.12], FK/IK reachable cell maps; candidate rect 137/153 cells (+23 more)

### Community 9 - "Goal Overlay UI"
Cohesion: 0.08
Nodes (6): goal_overlay(), goal_region_world(), project_points(), PygameUI, TerminalUI, TestGoalOverlay

### Community 10 - "Train Entry & Board Tests"
Cohesion: 0.10
Nodes (13): build_argv(), checkpoint_is_complete(), _human_to_int(), last_checkpoint_config(), load_config(), main(), next_attempt_dir(), prepare_run() (+5 more)

### Community 11 - "Research Topics"
Cohesion: 0.06
Nodes (17): Araştırma özeti, Pipeline haritası, B. Dil temellendirme, C. Çok dilli ve Türkçe, D. Ses ve komut hattı, E. Veri toplama, F. Simülasyon ve kontrol, G. Değerlendirme yöntemi (+9 more)

### Community 12 - "Kinematics Core"
Cohesion: 0.12
Nodes (8): _axis_angle(), _chain(), _finger_hulls(), finger_points_world(), _Joint, MahutKinematics, _parse_urdf(), _rpy_to_mat()

### Community 13 - "Balanced Command Queue"
Cohesion: 0.12
Nodes (5): BalancedCommandQueue, coverage_tables(), load_heldout(), TestBalancedQueue, TestHeldout

### Community 14 - "Phone Teleop Mapping"
Cohesion: 0.12
Nodes (7): finger_min_z(), phone_to_world_delta(), phone_to_wrist_delta(), PhoneTeleopMapper, wrist_camera_rotation(), wrist_control_basis(), TestWristCameraFrame

### Community 15 - "Voice Commander Tests"
Cohesion: 0.09
Nodes (3): DummyRecorder, DummySTT, TestVoiceCommander

### Community 16 - "STT Engine"
Cohesion: 0.11
Nodes (3): STTEngine, _supports_transcribe_kwarg(), TestSTTEngine

### Community 18 - "Camera Render & Scripted"
Cohesion: 0.13
Nodes (5): main(), project(), MultiShapeScriptedPolicy, _yaw_of(), TestScriptedPolicy

### Community 19 - "Phone Action Source"
Cohesion: 0.14
Nodes (4): PhoneActionSource, teleop_msg(), TestFrameDriftWarning, TestWaitForStart

### Community 20 - "Scripted/Teleop Recording"
Cohesion: 0.14
Nodes (10): classify_failure(), main(), parse_args(), main(), make_action_source(), parse_args(), EpisodeResult, make_env() (+2 more)

### Community 22 - "Phone WebSocket Protocol"
Cohesion: 0.13
Nodes (4): quat_rel_rotvec(), TeleopSharedState, TestProtocol, TestTrackingJump

### Community 23 - "Devir Library Checks"
Cohesion: 0.15
Nodes (14): CatallanmaHatasi, check_hat(), check_hat_and_sabit(), check_kisi(), _check_member_name(), compare_versions(), DevirHata, iter_name() (+6 more)

### Community 24 - "arXiv HTML Conversion"
Cohesion: 0.12
Nodes (8): convert(), _Parser, main(), main(), save(), nllb_en2tr(), parse(), tgemma_en2tr()

### Community 25 - "Gamepad/Keyboard Source"
Cohesion: 0.14
Nodes (5): clip_action(), GamepadKeyboardActionSource, gripper_open_ratio_to_angle(), ScriptedActionSource, TestPhoneActionSourceInSim

### Community 26 - "Side Webcam Teleop Math"
Cohesion: 0.12
Nodes (9): apply_ema(), apply_step_limiter(), clamp_to_workspace(), compute_hand_orientation(), compute_pinch_ratio(), main(), map_camera_deltas_to_robot(), run_webcam_teleoperation() (+1 more)

### Community 27 - "Closed-Loop Evaluation"
Cohesion: 0.13
Nodes (8): language_variants(), latest_checkpoint(), LeRobotPolicy, main(), by(), rate(), run(), ScriptedOraclePolicy

### Community 28 - "ACT Derived Dataset"
Cohesion: 0.16
Nodes (8): build(), _env_stats(), _link_or_copy(), main(), _make_src(), test_build_adds_onehot_and_keeps_source(), test_existing_destination_is_never_overwritten(), test_only_videos_are_hardlinked_meta_and_sidecars_are_copied()

### Community 29 - "URDF Check & Prism Mesh"
Cohesion: 0.14
Nodes (7): main(), self_collisions(), main(), main(), main(), prism_obj_text(), prism_vertices()

### Community 30 - "Paper Results Summary"
Cohesion: 0.16
Nodes (9): main(), wilson(), check(), main(), variants(), main(), main(), per_task() (+1 more)

### Community 31 - "Side MediaPipe Hands"
Cohesion: 0.10
Nodes (7): Clutch (relative anchor control), EMA smoothing and step limiter, MediaPipe Hands (21 landmarks), Pinch ratio to gripper mapping, compute_gripper_value(), gripper_to_jaw_angle(), WebXR + ARCore phone pose tracking

### Community 32 - "LIBERO Eval Patching"
Cohesion: 0.14
Nodes (9): main(), patch_instruction(), patch_model(), embed_prefix(), sample_actions(), check_init(), instruction(), load_mapping() (+1 more)

### Community 33 - "Command Schema"
Cohesion: 0.15
Nodes (3): Command, CommandSource, QueueCommandSource

### Community 35 - "Matcher Implementation"
Cohesion: 0.15
Nodes (7): EmbedMatcher, LLMMatcher, load(), main(), summary(), test_sets(), main()

### Community 36 - "Structural Variant Tests"
Cohesion: 0.15
Nodes (8): dists(), load_variants(), main(), compare(), observations(), parse_args(), Probe, write()

### Community 37 - "Scripted Pipeline Tests"
Cohesion: 0.11
Nodes (3): ScriptedPolicyActionSource, TestEvalLanguageVariants, TestRecordingScripts

### Community 38 - "Audio Device Loading"
Cohesion: 0.12
Nodes (3): compute_rms(), _ensure_portaudio_loaded(), TestAudioRecorder

### Community 39 - "Mahut Cloud CLI"
Cohesion: 0.23
Nodes (9): cmd_check(), cmd_download(), cmd_ls(), cmd_train(), cmd_upload(), listdir(), main(), parse_episodes() (+1 more)

### Community 40 - "Commands Package"
Cohesion: 0.19
Nodes (7): all_instructions(), from_slots(), object_phrase(), split_object_id(), to_english_instruction(), to_slots(), TestSchema

### Community 41 - "Scripted Policy Kinematics"
Cohesion: 0.13
Nodes (6): _wrap(), get_kinematics(), solve_grasp_ik(), wrap_roll(), _quat_to_mat(), TestKinematics

### Community 42 - "Dataset Writer Core"
Cohesion: 0.19
Nodes (6): build_frame(), check_schema(), episode_meta(), _normalize_feature(), read_sidecar(), vla_features()

### Community 43 - "Audio Recorder"
Cohesion: 0.15
Nodes (3): AudioRecorder, audio_callback(), audio_callback()

### Community 44 - "Side WebXR Server"
Cohesion: 0.16
Nodes (4): BackgroundServer, create_app(), main(), run_teleoperation()

### Community 45 - "Modal Entry Points"
Cohesion: 0.18
Nodes (10): info(), train_cli(), Colors, main(), parse_args(), print_banner(), print_command_summary(), eval_one() (+2 more)

### Community 47 - "Text Command Source"
Cohesion: 0.17
Nodes (6): cost_usd(), env_info(), _gpu_key(), train(), _versions(), volume_sha()

### Community 48 - "Parser Fuzzy Tests"
Cohesion: 0.15
Nodes (5): command_from_parsed(), TextCommandSource, VoiceCommandSource, TestSources, __init__()

### Community 50 - "Multi-Shape Task Env"
Cohesion: 0.14
Nodes (3): GripperServoControllerConfig, MahutRobot, ServoArmControllerConfig

### Community 52 - "VLADatasetWriter"
Cohesion: 0.18
Nodes (7): manifest_digest(), sha256_bytes(), gripper_map(), main(), joint(), origin(), rpy()

### Community 54 - "Findings Report Overview"
Cohesion: 0.16
Nodes (4): _genitive(), _last_vowel(), _object_tr(), _question_particle()

### Community 55 - "Turkish Instruction Paths"
Cohesion: 0.25
Nodes (15): ACT 17 boyutlu one-hot komut, Bulgular Raporu (tum bulgular), Faz 0 degerlendirme teshisi (ACT birakmiyor), Side_project HRI teleop deneyi, Yeni kol v2 (L130, 4-cubuk kiskac), MahutKol projesi (5-DOF kol + VLA), Modal egitim hatti ve devir sistemi, MultiShapeRelationalTask (9 nesne, 336 komut) (+7 more)

### Community 56 - "VQA Set Builder"
Cohesion: 0.23
Nodes (14): Ceviri yolu (K2, TR-EN), Dogrudan Turkce talimat (K1) calismiyor, K9 yanlis gorev kontrolu, Tek makale karari (2026-12-07), Paper real/other ayrimi, LIBERO benchmark, Rapor 06: VLA karsilastirma, pi0.5 Modal calismasi (1,26 USD) (+6 more)

### Community 57 - "Phone Clutch Tests"
Cohesion: 0.17
Nodes (4): main(), name(), questions(), main()

### Community 59 - "Side HRI Survey"
Cohesion: 0.27
Nodes (11): chrf(), glossary(), google(), load_json(), main(), nllb(), norm(), score() (+3 more)

### Community 60 - "Onehot Command Encoding"
Cohesion: 0.18
Nodes (8): ask_int(), main(), sus_score(), Deney Komutlari (experiment command sheet), Result files denemeler.csv and anketler.csv, Per-laptop setup (venv, adb, requirements), NASA-TLX (raw), System Usability Scale (SUS)

### Community 61 - "Task Evaluate & Obs"
Cohesion: 0.20
Nodes (6): slots_to_onehot(), all_valid_commands(), test_all_336_commands_unique_and_batch_equals_single(), test_each_block_has_exactly_one_hot(), test_known_vector(), test_out_of_range_raises()

### Community 63 - "ActionSource Interface"
Cohesion: 0.18
Nodes (3): turkish_lower(), resolve_device_and_compute_type(), _ask_yes_no()

### Community 65 - "Side SO-100 IK Solver"
Cohesion: 0.21
Nodes (4): deadzone(), Pad, read_velocity(), run()

### Community 67 - "Devir Tar Building"
Cohesion: 0.15
Nodes (12): 1. Gecikme ve Kontrol İyileştirmeleri (Neler Değişti?), 2. Kurulum ve Gereksinimler, 3. Çalıştırma Komutları, 4. Kontrol Mantığı ve Kullanım, 5. Kısayol Tuşları Tablosu, 6. Birim Testleri (Unit Tests), A. Debriyaj (Clutch), B. Robot Eksen Haritalaması (+4 more)

### Community 68 - "Policy & VLA Comparison"
Cohesion: 0.26
Nodes (7): build_iter_tar(), build_sabit_tar(), check_git(), _git(), git_dirty_files(), git_head(), sha256_file()

### Community 69 - "Command Validity Rules"
Cohesion: 0.18
Nodes (9): ACT / ALOHA, Why does action chunking work (Lazzati 2026), Diffusion Policy, SmolVLA (0.45B), SmolVLM, VLA comparison table (2026-12-03), pi0 / pi0.5, Evo-1, VLA-Adapter, OpenVLA(-OFT), Octo, GR00T, RDT-1B (+1 more)

### Community 70 - "Dataset Validation"
Cohesion: 0.20
Nodes (4): is_valid_command(), object_shape(), validate_command(), TestCommandRules

### Community 71 - "Multi-Shape Integration Tests"
Cohesion: 0.27
Nodes (6): coverage_table(), format_table(), main(), _read_parquets(), Report, validate()

### Community 73 - "Phone Background Server"
Cohesion: 0.18
Nodes (9): Cube pick-and-place task (5 fixed trials), Limitations (small n, unbalanced order, no lift requirement), lerobot_phone_teleop.py (official LeRobot phone pipeline), Pilot and corrections (prism to cube, diagonal view, etc.), HRI experiment README: cube pick-and-place, Real-time physics catch-up (_ViewerProxy._catch_up), Reset false-success fix, Screen-relative camera direction mapping (+1 more)

### Community 77 - "Backbone Pretest"
Cohesion: 0.22
Nodes (3): get_model_path(), main(), print_robot_info()

### Community 78 - "Side Phone Teleop README"
Cohesion: 0.31
Nodes (6): is_correct(), main(), Model, normalize(), tokenizer_inflation(), vqa()

### Community 79 - "New Arm v2 & Reach Reports"
Cohesion: 0.18
Nodes (10): 1. Adım: Telefonu USB ile PC'ye Bağlayın ve Portu Köprüleyin, 1. Mimarisi ve Çalışma Mantığı, 2. Adım: Teleoperasyon Betiğini Başlatın, 2. Gereksinimler ve Kurulum, 3. Adım: Telefonda Tarayıcıyı Açın, 3. Sistemi Çalıştırma Adımları, 4. Adım: Teleoperasyona Başlayın, 4. Yapılandırma ve Eksen Ayarları (`CONFIG`) (+2 more)

### Community 80 - "Devir Tar Safety"
Cohesion: 0.24
Nodes (9): Calisma alani x 0.10-0.22, y +-0.14, Rapor 07: Yeni kol v2, G1-G6 kol dogrulama kapilari, Kiskac 90 derece donuk montaj, 25 mm gorev nesneleri, Rapor 08: Kol erisim benchmark, Alma/birakma ayri egim (alani x4), Erisim benchmark (egim bazli) (+1 more)

### Community 81 - "Command Queue Heldout"
Cohesion: 0.31
Nodes (5): extract_tar(), inspect_tar(), read_manifest(), verify_tar(), _write_tar()

### Community 83 - "Side Prism Task Viewer"
Cohesion: 0.20
Nodes (3): gripper_to_finger(), GripperServoController, ServoArmController

### Community 84 - "Side WebXR Shared State"
Cohesion: 0.20
Nodes (5): _float_camera_window(), install(), launch_passive(), main(), screen_relative()

### Community 86 - "Workspace Computation"
Cohesion: 0.28
Nodes (6): available_budget(), check_steps_allowed(), cost_model(), max_steps(), paketle_reserve_usd(), timeout_minutes()

### Community 87 - "Prism Mesh Tests"
Cohesion: 0.33
Nodes (5): fk_scan(), ik_grid(), main(), print_grid(), spawn_check()

### Community 88 - "Recording Writer Tests"
Cohesion: 0.33
Nodes (3): test_committed_obj_matches_generator(), test_geometry(), test_rejects_non_positive()

### Community 89 - "Side Viewer Proxy"
Cohesion: 0.25
Nodes (3): fake_frames(), snapshot(), TestWriter

### Community 91 - "Main Docs Index"
Cohesion: 0.39
Nodes (6): Bilek kamerasi XIAO ESP32S3 Sense, Rapor 09: Kol kapasite ve kamera, FT5330M servo, Omuz yayi yercekimi dengeleme (sifir boylu yay), Omuz (j1) en zayif nokta, Tasima kapasitesi (108 g -> 308 g)

### Community 92 - "HRI Study Results"
Cohesion: 0.25
Nodes (8): mahut_kol.yaml robot summary, VLA_GOREV_TANIMLARI (task definitions), workspace_map (FK/IK sampling output), grasp_benchmark (tilt x radius grid), kameralar.png (front/wrist camera views), reach_benchmark (geometry variants), PROJE_REHBERI (project guide), YAPILANLAR (changelog)

### Community 93 - "Side Prism Task Logic"
Cohesion: 0.25
Nodes (7): Friedman test analysis, HRI experiment: low-cost teleop interface comparison (PS4 vs phone vs camera), Results (n=8): PS4 precise, phone usable, camera hardest, Oral exam notes (Deniz), prism_task_scene.xml (table, cube, goal), SO-100 arm MuJoCo model, Within-subjects design with Latin-square order

### Community 95 - "Robot Controllers"
Cohesion: 0.33
Nodes (7): Scripted Demo Check (first/last frame grid), Front Camera View, English Language Instructions, MahutKol 5-DOF Arm with Parallel Gripper, 9 Objects (cube/cylinder/triangular prism x red/green/blue), Spatial Relations BACK/FRONT/LEFT/RIGHT/TOP, Scripted Demonstration Policy

### Community 97 - "Side Threaded Camera"
Cohesion: 0.29
Nodes (6): Çalıştırma, Fare ve Klavye Kontrolleri, Gereksinimler, İçerik, Seçenekler, SO-100 (SO-ARM100) MuJoCo Simülasyonu

### Community 99 - "Quaternion Delta Tests"
Cohesion: 0.33
Nodes (5): Esleyici (matcher, LaBSE), HUM-TR insan yazimi Turkce test seti, Turkce LIBERO-Para (4.092 ifade), Nesne adlarinin korunmasi (ceviri basarisi), Esleyici reddetme sorunu (LangGap)

### Community 101 - "VQA Scenes 05-09"
Cohesion: 0.33
Nodes (6): Multi-shape tabletop VQA scene set (cube/cylinder/prism x red/green/blue, front camera), VQA scene 00: robot arm with blue cube, blue prism, green cylinder, VQA scene 01: robot arm with blue cylinder, green cylinder, red cube, red cylinder, VQA scene 02: robot arm with green prism, green cylinder, red cylinder, blue prism, blue cube, VQA scene 03: robot arm with green cylinder, green cube, blue cylinder, blue prism, red cube, VQA scene 04: robot arm with red prism, green prism, green cube, blue cube, green cylinder

### Community 102 - "SO-ARM100 Model README"
Cohesion: 0.33
Nodes (6): VQA scene 05: robot arm with green cylinder, red pyramid, green prism, Rendered tabletop scene set for VQA (shapes x colors), VQA scene 06: robot arm with green cube, green prism, blue prism, VQA scene 07: robot arm with green cylinder, blue cube, red prism, VQA scene 08: robot arm with five shapes (blue, green, red), VQA scene 09: robot arm with green cube, green cylinder, blue cube, blue prism

### Community 103 - "Voice Pipeline Plan"
Cohesion: 0.33
Nodes (5): Changelog, License, Overview, Standard Open Arm-100 5DOF - Version 1.3 Description (MJCF), URDF → MJCF derivation steps

### Community 104 - "Phone FastAPI App"
Cohesion: 0.70
Nodes (5): AudioRecorder, CommandParser, Türkçe sesli komut çözücü planı, STTEngine (faster-whisper), VoiceCommander

### Community 108 - "Multi-Shape Env Prompt"
Cohesion: 0.50
Nodes (5): Measuring Language Transfer: Greek to Cosmos3 VLA (2609.07470), Literature: Turkish / multilingual / speech VLA, Beyond English (arXiv 2606.15714), Advisor presentation notes (2026-11-27), When Does Language Matter? (ACL 2026)

### Community 109 - "Data_Model Handoff Docs"
Cohesion: 0.50
Nodes (4): Çok şekilli ortam orijinal isteği, multi_shape_task ortamı, Üçgen prizma mesh üretici, shape_objects 9 nesne fabrikası

### Community 110 - "Project Spec Docs"
Cohesion: 0.50
Nodes (3): Data_Model devir prompt, Data_Model README, Eğitim devir kılavuzu

### Community 111 - "Hardware Info"
Cohesion: 0.50
Nodes (4): VLA veri toplama prompt, PROJECT spec (9 shape-color), Multi-shape relational placement task, Phone WebXR teleop page

### Community 112 - "Turkish Fuzzy Stemming"
Cohesion: 0.50
Nodes (4): Donanım bilgileri, ESP32-S3-N16R8, Feetech FT5330M servo, Real-Sim hatırlatıcı

### Community 114 - "Paper para_runs Script"
Cohesion: 0.50
Nodes (4): Eval arms K0/K1/K2/K9/empty, Asama 1: training-free arms, patch_instruction (env-side instruction swap), Three VLA candidates alongside SmolVLA

### Community 115 - "Paper run_arms Script"
Cohesion: 0.50
Nodes (3): LIBERO_CONFIG_PATH, MUJOCO_GL, para_runs.sh script

### Community 116 - "Variant run_sim Script"
Cohesion: 0.50
Nodes (3): LIBERO_CONFIG_PATH, MUJOCO_GL, run_arms.sh script

### Community 117 - "SO-ARM100 Changelog"
Cohesion: 0.50
Nodes (3): LIBERO_CONFIG_PATH, MUJOCO_GL, run_sim.sh script

### Community 118 - "Modal Training Prompt"
Cohesion: 0.50
Nodes (3): [2024-11-25], [2025-06-09], Changelog – Standard Open Arm-100 5DOF - Version 1.3 Description

### Community 119 - "New Arm Prompts"
Cohesion: 0.67
Nodes (3): Modal eğitim prompt, Modal training pipeline, SmolVLA training config

## Knowledge Gaps
- **138 isolated node(s):** `LIBERO_CONFIG_PATH`, `MUJOCO_GL`, `LIBERO_CONFIG_PATH`, `MUJOCO_GL`, `lerobot_robot_mahut` (+133 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 836 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **60 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CommandParser` connect `Command Parser Core` to `Command Schema`, `Command Parser Tests`, `Commands Package`, `Modal Entry Points`, `Modal App`, `Parser Fuzzy Tests`, `Paper Stage-1 Arms`, `Gripper Servo Controller`, `MahutRobot Agent`, `Findings Report Overview`, `ActionSource Interface`, `Teleop Package Init`?**
  _High betweenness centrality (0.058) - this node is a cross-community bridge._
- **What connects `LIBERO_CONFIG_PATH`, `MUJOCO_GL`, `LIBERO_CONFIG_PATH` to the rest of the system?**
  _138 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Turkish Instruction Matcher` be split into smaller, more focused modules?**
  _Cohesion score 0.051360842844600525 - nodes in this community are weakly interconnected._
- **Why does `VoiceCommander` connect `Modal App` to `Audio Recorder`, `Modal Entry Points`, `Voice Commander Tests`, `Parser Fuzzy Tests`, `STT Engine`, `Gripper Servo Controller`, `Command Parser Core`, `ActionSource Interface`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Should `Shape Object Factory` be split into smaller, more focused modules?**
  _Cohesion score 0.07364114552893045 - nodes in this community are weakly interconnected._
- **Why does `TestFuzzyCommandParser` connect `MahutRobot Agent` to `Command Parser Core`, `Findings Report Overview`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Should `Cloud Training Tests` be split into smaller, more focused modules?**
  _Cohesion score 0.06662770309760374 - nodes in this community are weakly interconnected._