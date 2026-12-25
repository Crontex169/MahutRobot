# Refactor plan

Phase 1 (discovery) written 2026-12-25 on branch `feat/yeni-kol` at `b0fad93`. Line numbers in sections 7 and 8 are those after Phase 2.
Phase 2 approved on 2026-12-25: all 20 steps in `Main_project`; `Paper/`, `Real-Sim/` and `half presentation/` stay untouched.

Goal: a developer seeing the project for the first time can read it comfortably. Behavior must not change.

## 1. What the project does

MahutKol is a custom 5-joint robot arm with a two-finger gripper. The repository simulates the arm, records
demonstrations of "put object A next to / on top of object B", trains vision-language-action models on them, and
measures how well the trained models do. Side lines connect the real arm and test Turkish instructions on the
public LIBERO benchmark.

| Folder | What it is |
|---|---|
| `Main_project/` | Main line: Python package `mahut_kol`, training tools (`cloud/`), checks (`scripts/`), tests |
| `Real-Sim/` | ESP32-S3 firmware (MicroPython) and a LeRobot driver for the real arm |
| `Paper/` | Turkish-instruction experiments on LIBERO; does not import `mahut_kol`, except `make_vqa_set.py` |
| `half presentation/` | Two-cube Turkish demo built on top of `mahut_kol`; active experiment |

### How the modules connect (`Main_project`)

```
speech (Turkish voice/text -> parser JSON)
   -> commands (Command, instruction text, balanced queue, held-out list, one-hot)
        -> envs (scene, target, success rule) <- robots (arm model, forward/inverse kinematics)
teleop (phone, gamepad, keyboard) or envs/scripted_policy (automatic)
   -> recording/session (episode loop) -> recording/writer (LeRobot dataset + mahut_episodes.jsonl)
        -> recording/validate, recording/act_dataset
             -> cloud (training on Modal or Colab, handover between people) -> evaluation
```

### Entry points

| Command | Code |
|---|---|
| `mahut-record` | `recording/record_teleop.py` |
| `mahut-generate` | `recording/record_scripted.py` |
| `mahut-validate` | `recording/validate.py` |
| `mahut-act-dataset` | `recording/act_dataset.py` |
| `mahut-eval` | `evaluation.py` |
| `python cloud/mahut_cloud.py`, `python cloud/devir.py` | Upload/train/download; training handover |
| `cloud/train_entry.py`, `cloud/modal_app.py` | Run inside the training machine |
| `python scripts/<name>.py`, `python -m mahut_kol.envs.prism_mesh` | Stand-alone checks and generators |
| `Paper/scripts/real/*.sh`, `*.py`; `Paper/structral_change_test/*` | LIBERO experiments |
| `half presentation/{iki_kup,egitim,hizala,degerlendir}.py` | Demo recording, training, alignment, evaluation |

### Hidden dependency to respect

`half presentation/iki_kup.py` changes and uses internals of the package: `shape_objects.OBJECT_COLORS`,
`OBJECT_IDS`, `schema.COLORS`, `FRONT_CAMERA_*`, `WRIST_CAMERA_*`, `kinematics.DEFAULT_IK_SEEDS` (by position),
`scripted_policy.GRASP_DZ` / `PLACE_DZ`, `MultiShapeScriptedPolicy._state` / `_build`, the attributes `plan`, `phases`,
`plan_error`, `tilt`, `i`, the phase names, and `run_episode`. `degerlendir.py` uses `LeRobotPolicy` and
`ScriptedOraclePolicy`. `scripts/arm_capacity.py` uses `_DEFAULT_URDF`, `_axis_angle`, `_parse_urdf`.
**These names and their call signatures stay as they are.**

## 2. How to run and test

```bash
cd Main_project
pip install -r requirements.txt && pip install -e .     # Python >= 3.10
~/.venvs/lerobot/bin/python -m pytest tests/            # the lerobot venv is needed for recording/evaluation tests
```

Result on 2026-12-25: **224 passed, 0 failed**, lerobot venv, RTX 4060. Run as five parallel groups in about 2.5 minutes;
`test_scripted_pipeline.py` alone takes that long, the rest under 20 seconds each. The formal baseline is recorded at the
start of Phase 2.

- `ruff` and `black` are named in `CLAUDE.md` but not installed here. The code is not in black's default style, so
  running `black` would rewrite most files. It is not part of this plan.
- Not covered by any automated test: everything in `Main_project/scripts/`, `cloud/modal_app.py`, the gamepad/keyboard
  reading in `teleop_ps4.py`, and all of `Paper/`, `Real-Sim/` and `half presentation/`.
  Several of these need Modal credit, a large GPU, model downloads or the real arm.

## 3. What must not change

- Commands and their options, exit codes, names exported from each package's `__init__.py`.
- Simulation results for a given seed. In the environment this includes the **order of random calls**.
- Dataset schema, `mahut_episodes.jsonl`, `command_queue_state.json`, `scripted_generation_report.jsonl`,
  tar and manifest format, `launch.json`, `attempts.jsonl`, CSV/JSON results, YAML config keys.
- Phone WebSocket messages, ESP32 serial protocol, environment ids, Modal app and volume names.
- `Side_project/` is not touched. Generated files (URDF, meshes, `graphify-out/`) are not edited by hand.

## 4. Files

Risk = chance that a readability change alters behavior without anyone noticing.

### `Main_project/src/mahut_kol/`

| File | Purpose | Readability problems | Risk |
|---|---|---|---|
| `__init__.py`, `commands/__init__.py`, `envs/__init__.py`, `recording/__init__.py`, `robots/__init__.py`, `speech/__init__.py`, `teleop/__init__.py` | Package exports | None | low |
| `commands/schema.py` | `Command`, instruction templates, slots | None worth changing | low |
| `commands/queue.py` | Balanced, resumable command queue | Terse `cell_m`, `cell_r` | medium |
| `commands/sources.py` | Commands from queue, text or voice | None | low |
| `commands/onehot.py` | 17-value command encoding for ACT | Docstring names the old `eval_policy.py` | low |
| `envs/multi_shape_task.py` | Scene, targets, success rule, cameras | 81-line `_initialize_episode`; `"?"` placeholders in `_choose_command`; layout check repeated in `evaluation.py`; workspace comment contradicts current grasp tilts | high |
| `envs/scripted_policy.py` | Automatic demonstration policy | 93-line `_build`; unnamed step counts and distances; `TILT_ORDER_DEG` repeats `GRASP_TILTS_DEG` | high |
| `envs/shape_objects.py` | Builds the nine objects | None worth changing | low |
| `envs/prism_mesh.py` | Generates the prism mesh | None | low |
| `robots/kinematics.py` | Forward/inverse kinematics, table clearance | One-letter names; axis-rotation math written twice | high |
| `robots/mahut_robot.py` | Robot and servo model for ManiSkill | URDF path and joint list repeated from `kinematics.py` | medium |
| `evaluation.py` | Closed-loop evaluation | 119-line `main` does three test phases plus the report; vague `run`, `rate`, `by`; nested `language_variants` | medium |
| `recording/act_dataset.py` | Derives the ACT dataset | Long `build`; `SLOTS_KEY` repeated | medium |
| `recording/record_scripted.py` | Automatic recording command | 103-line `main`; report name defined as `.json`, then replaced by `.jsonl`; hand-written pi | medium |
| `recording/record_teleop.py` | Teleop recording command | 110-line `main`; constant between imports; unnamed seed multipliers | medium |
| `recording/session.py` | Shared episode loop | Repeated `ui.update(...)` branches; dense info conversion | medium |
| `recording/ui.py` | Recording window and goal marker | `224` repeated; short names | low |
| `recording/validate.py` | Dataset checks and coverage report | 145-line `validate`; sections numbered 1, 2, 3, 5, 4, 6, 7 | medium |
| `recording/writer.py` | LeRobot dataset writer | Long constructor; patches `Path.mkdir` (documented workaround, keep) | high |
| `speech/audio_recorder.py` | Microphone recording | Unused `max_total_chunks`; empty `if status: pass` | low |
| `speech/command_parser.py` | Turkish command parser | Three functions of 64–95 lines; unused `best_start`; comments repeat the code | high |
| `speech/stt_engine.py` | Speech to text | Same result dictionary written three times; repeated model construction | medium |
| `speech/voice_commander.py` | Joins recorder, STT, parser | None worth changing | low |
| `teleop/action_source.py` | Device-independent action interface | None worth changing | low |
| `teleop/phone_server.py` | Phone WebSocket server and state | None worth changing | medium |
| `teleop/phone_webxr.py` | Phone motion to joint commands | Config comments sit on the wrong keys; 89-line `step` with one-letter names; empty section heading | high |
| `teleop/teleop_ps4.py` | Gamepad and keyboard reader | Unnamed button numbers and trigger threshold; several statements per line | medium |
| `teleop/web/index.html` | Phone page | Readable, leave | medium |

### `Main_project/cloud/`, `configs/`, packaging

| File | Purpose | Readability problems | Risk |
|---|---|---|---|
| `cloud/devir.py` | Training handover command | Alias `L`; long `cmd_kur`, `cmd_devam`, `cmd_paketle`; repeated error handling; unused `dvol`; packed argument definitions | high |
| `cloud/devir_lib.py` | Handover logic: safe tar, forks, budget | Chunked hashing loop written three times; unused `size`; function that only returns a constant | high |
| `cloud/mahut_cloud.py` | Upload/train/download command | Packed argument definitions; variable `l` | medium |
| `cloud/modal_app.py` | Modal functions | 78-line `train`; cannot be checked without spending credit | high |
| `cloud/modal_yardim.py` | Shared Modal helpers | None | low |
| `cloud/train_entry.py` | Starts and resumes a training run | Many locals on one line, including unused `steps`; `on_tick` is never passed | medium |
| `cloud/colab_train.ipynb` | Colab alternative | Version pins repeated from `modal_app.py`, leave | medium |
| `configs/training/act.yaml`, `smolvla.yaml` | Run settings | None, leave | low |
| `pyproject.toml`, `requirements.txt` | Packaging | None, leave | low |

### `Main_project/scripts/`

| File | Purpose | Readability problems | Risk |
|---|---|---|---|
| `arm_capacity.py` | Torque and payload study | Works at import time; one-letter names; repeated constants; text says simulation gravity is off, now it is on | medium |
| `check_robot_control.py` | Step response and grasp check | Grasp sequence nearly the same as `grasp_benchmark.py` | medium |
| `check_urdf.py` | URDF checks | None worth changing | low |
| `compute_workspace.py` | Reachable-area map | Redundant first `grids`; `0.0045` repeats `GRASP_DZ` | medium |
| `grasp_benchmark.py` | Grasp success table | See `check_robot_control.py`; `0.0045` repeated | medium |
| `make_heldout_split.py` | One-time held-out list | None | low |
| `mjcf_to_urdf.py` | Builds URDF and meshes from CAD export | 168-line `main`, nested lambdas; input not in git; output is a generated asset | high |
| `open_loop_check.py` | Memorization check | One long `main`; model loading repeated from `evaluation.py` | medium |
| `reach_benchmark.py` | Reach table | Very terse names, packed lines | medium |
| `render_task_cameras.py` | Camera images with targets | 85-line `main`; `224` repeated | low |
| `teleop_maniskill_ps4.py`, `test_ps4.py` | Live driving; gamepad test | None worth changing | low |
| `test_voice_command.py` | Voice command demo | Unused `HEADER`, `UNDERLINE` colors | low |
| `view_multi_shape.py` | Scene viewer | Environment id repeated | low |

### `Main_project/tests/`

| File | Purpose | Readability problems | Risk |
|---|---|---|---|
| `test_audio_recorder.py` | WAV and voice detection | Unused `sr` | low |
| `test_cloud_train_entry.py` | Run/resume rules | None | low |
| `test_command_parser.py` | Exact and fuzzy parsing | None | low |
| `test_commands.py` | Schema, queue, held-out, sources | None | low |
| `test_devir_cli.py` | Handover command | `test_timeout_and_steps_checked_before_launch` only calls the library, so it proves less than its name says | low |
| `test_devir_lib.py` | Tar safety, forks, budget | Checkpoint builder repeated in three test files | low |
| `test_evaluation.py` | Small trained policy end to end | None | low |
| `test_mahut_cloud.py` | Upload/train guards | None | low |
| `test_make_act_dataset.py` | ACT dataset | None | low |
| `test_multi_shape_task.py` | Environment basics | Unused imports; old "Milestone 3" heading | low |
| `test_onehot.py` | One-hot encoding | None | low |
| `test_phone_teleop.py` | Phone protocol and mapping | `unittest.main()` in the middle hides later classes when run directly (pytest runs all) | low |
| `test_prism.py` | Prism mesh | None | low |
| `test_recording.py` | Dataset writer, overlay | Same misplaced `unittest.main()`; repeated imports | low |
| `test_scripted_pipeline.py` | Record, generate, validate end to end | Blank block, imports inside functions | low |
| `test_shape_objects.py` | Object physics | None | low |
| `test_stt_engine.py` | Speech to text | None | low |
| `test_teleop.py` | Gamepad math | Leftover "Add src to path" comment | low |
| `test_vla_env_rules.py` | Task rules, kinematics | Unused `u`, `K` | low |
| `test_voice_commander.py` | Voice pipeline | Unneeded `cmd_action :=` | low |

### `Real-Sim/`

| File | Purpose | Readability problems | Risk |
|---|---|---|---|
| `firmware/main.py` | Servo and sensor firmware | Short names in `handle`; only testable on the board | high |
| `lerobot_robot_mahut/.../mahut_kol.py` | LeRobot driver | Docstring says closed gripper = pi, simulation uses 2.094 rad | high |
| `lerobot_robot_mahut/.../config_mahut_kol.py`, `__init__.py`, `pyproject.toml` | Driver settings, packaging | None | low |
| `blink.py`, `pot_test.py` | Board and sensor tests | None | low |

### `Paper/`

| File | Purpose | Readability problems | Risk |
|---|---|---|---|
| `scripts/real/libero_eval.py` | LIBERO evaluation with replaced instructions | 70-line `patch_model`, terse names; nested conditional for the mapping, repeated in `vla_adapter_eval.py` | high |
| `scripts/real/vla_adapter_eval.py` | Same for VLA-Adapter | 89-line `main` | high |
| `scripts/real/modal_libero.py` | LIBERO on Modal | Packed lines; costs credit to check | high |
| `scripts/real/matcher.py` | Turkish command to known task | Dense `summary` | medium |
| `scripts/real/translate_compare.py` | Compares translators | Long `score` | medium |
| `scripts/real/translate_tr2en.py` | Turkish to English files | None worth changing | low |
| `scripts/real/para_tr.py` | Turkish LIBERO-Para | Batch loop written twice | medium |
| `scripts/real/para_sample.py`, `para_arms.py` | Fixed sample; repair arms | Same small JSON writer in both | low |
| `scripts/real/langgap_tr.py` | LangGap translation | Fixed absolute path | low |
| `scripts/real/summarize_results.py` | Result table | `wilson` also in `sim_summary.py` | low |
| `scripts/real/run_all.sh`, `run_arms.sh`, `para_runs.sh` | Batch runs | Long lines; argument bug, see below | medium |
| `scripts/other/arxiv_html_to_text.py` | Paper text extraction | None | low |
| `scripts/other/backbone_pretest.py`, `make_vqa_set.py` | Backbone pretest | None worth changing | low |
| `structral_change_test/generate_variants.py`, `make_sim_arms.py` | One-word variants | Repeated mean expression | low |
| `structral_change_test/test_variants.py` | Offline shift measurement | Baseline list in the docstring is split by an unrelated line; the file is a script, not a test | medium |
| `structral_change_test/sim_summary.py`, `run_sim.sh` | Closed-loop summary and run | Repeated `wilson` | low |

### `half presentation/`

| File | Purpose | Readability problems | Risk |
|---|---|---|---|
| `iki_kup.py` | Two-cube scene and recording | Import-time changes to the package; nested functions sharing a dictionary | high |
| `egitim.py` | X-VLA training | Runs at import; replaces `LeRobotDataset.__getitem__` | high |
| `hizala.py` | Turkish alignment | Runs at import; one-letter names | high |
| `degerlendir.py` | Evaluation | Dense `kos`; comment says the main package still uses 7 action values, it now uses 6 | medium |

## 5. Files not read, and why

| Files | Why |
|---|---|
| `Paper/results/**`, `Paper/data/**` (406 files) | Result and data files |
| `Paper/structral_change_test/{results,sim}/**`, `variants.csv` | Result and data files |
| `graphify-out/**`, `Fikirler/**` (237 files) | Generated graph (only the start of its report was read); notes, not source |
| `mahut_kol.urdf`, `*.stl`, `*.obj` | Generated geometry |
| `heldout_commands.json`, `gorevler.json` | Data |
| `docs/workspace_map.txt`, `docs/yeni_kol/*.txt` | Script output (only the start of the first was read) |
| `half presentation/*.zip`, `*.gif`, `*.png` | Archives (only file lists viewed) and images |
| `.gitignore` files, `paylasim_haric.txt` | Read; exclusion lists, not source, nothing to change |
| Markdown documents | Not source. Read for run instructions only: the README files, parts of `PROJE_REHBERI.md`, `HATIRLATICI.md`, `TASARIM.md` |
| `Side_project/`, `Yeni_model/`, `Data_Model/*` | Not in git; `Side_project/` is also off limits |

## 6. Steps, lowest to highest risk

Each step is one commit. After every step, run the related tests, then the full suite before the commit.
"Snapshot" means a comparison against output saved in step 1.

### Preparation

- [x] **0.** Create branch `refactor/okunabilirlik` from `feat/yeni-kol`, run the full suite, record the baseline here.
  Baseline at `b0fad93`: 224 passed, 0 failed (five parallel groups, 88 s).
- [x] **1.** Add characterization tests for code the current tests do not pin down: scripted plan and environment
  layouts for fixed seeds, kinematics outputs, parser output for a list of sentences, phone mapper trajectory,
  validator report including broken data, gamepad/keyboard readings. They compare small saved values, no new dependency.
  Added `tests/test_behavior_snapshots.py` (6 sections) plus a bitwise comparison of 4000 sentences, 2880 phone steps, 16 plans and 120 layouts kept outside the repository.

### Low risk

- [x] **2.** Tests: remove unused imports and variables, move `unittest.main()` to the end, drop outdated headings.
- [x] **3.** Correct misleading comments and docstrings: `onehot.py`, `phone_webxr.py` config, `validate.py` section
  numbers, `arm_capacity.py` gravity text. Remove comments that only repeat the code.
  The section numbers in `validate.py` follow its help text, so they are handled in step 8. Printed text was not changed (see bug 19).
- [x] **4.** Delete confirmed dead code (each name searched across the project): `max_total_chunks`, `if status: pass`,
  `best_start`, unused `dvol`, `size`, `steps`, `HEADER`, `UNDERLINE`, and the never-used `on_tick` / `tick_s`.
  `next_iteration_number` in `devir_lib.py` is used only by tests, so it stays (it is tested).
- [x] **5.** Replace repeated constants with the existing one: `SLOTS_KEY`, URDF path, `ENV_ID`, `GRASP_DZ`, image size
  224, report file name, hand-written pi. `TILT_ORDER_DEG` keeps its name and points to `GRASP_TILTS_DEG`.
  `ENV_ID` now lives in `envs/multi_shape_task.py`. Tests keep the literal id on purpose. Output of 11 scripts and 3 rendered images was identical before and after.

### Medium risk

- [x] **6.** `stt_engine.py`, `session.py`, `ui.py`: merge repeated result and `ui.update` branches, clearer names.
  Window pixels, key events and speech-to-text results (fake model) were identical before and after.
- [x] **7.** `teleop_ps4.py`: name button numbers and the trigger threshold, one statement per line.
  All 8192 key combinations and 3000 random gamepad states gave identical actions before and after.
- [x] **8.** `validate.py`: one function per check, same messages in the same order.
  Printed and JSON reports were identical on two real datasets and five damaged copies, including the crash in bug 7 (left as it is).
- [x] **9.** `record_scripted.py` and `record_teleop.py`: split `main` into setup, one episode, and report.
  Printed output, queue state, sidecar, report and every recorded state/action were identical in a scripted run and a simulated teleop session (reset, discard, failure, save, quit).
- [x] **10.** `act_dataset.py` and `evaluation.py`: split `build` and `main`; flatten `language_variants`.
  Evaluation reports were identical (training, held-out and language parts); derived dataset files were identical byte for byte.
- [x] **11.** `mahut_cloud.py` and `train_entry.py`: readable argument definitions and local names.
  Compared with a fake Modal volume and a fake trainer: help texts, refusals, resume, downloads and written files were identical. No real Modal job was started.
- [x] **12.** `scripts/`: share the grasp sequence, split long `main` functions, clearer names in `reach_benchmark.py`
  and `arm_capacity.py`. Compare printed output before and after. `mjcf_to_urdf.py` is left for step 18.
  Output of all runnable scripts and the rendered images was identical (shortened grids). `open_loop_check.py` was compared with a fake policy on real data, because there is no local checkpoint. The live-window scripts `teleop_maniskill_ps4.py` and `test_ps4.py` were readable enough and left alone.

### High risk

- [x] **13.** `command_parser.py`: split the three long functions; snapshot over the sentence list.
  13,000 random sentences and every single-word match gave identical results. The 0.8 confidence value was removed because no valid command could reach it.
- [x] **14.** `phone_webxr.py`: split `PhoneTeleopMapper.step` into position, tilt/roll and joint-limit parts; snapshot.
  2,880 recorded steps (both control frames, normal and wide limits, including failed and rejected steps) were identical bit for bit.
- [x] **15.** `devir_lib.py` and `devir.py`: one chunked-read helper, split long commands. All tar safety checks stay.
  Checked by running the whole handover (kur, basla, paketle, devam, temizle, durum, forks, damaged tars) on a fake Modal volume: output, uploads and tar contents were identical. The only difference is that `durum` asks Modal for the profile once instead of twice. No real Modal job was run.
- [x] **16.** `kinematics.py`: one axis-rotation helper, descriptive names; results must be numerically identical.
  Joint poses, Jacobians, IK results and finger heights are identical bit for bit; the script outputs that use them match too. The URDF argument of `_finger_hulls` was removed: nobody passed it, and it was ignored after the first call anyway.
- [x] **17.** `scripted_policy.py` and `multi_shape_task.py`: name step counts and distances, split `_build` and
  `_initialize_episode` without changing the order of random calls; snapshot must be identical.
  Identical bit for bit in all scene checks, 111 command, layout and error cases, 36 random plans (19 of them unreachable) and end-to-end recordings; the planner in `half presentation/iki_kup.py` still gives the same plans.
- [x] **18.** `mjcf_to_urdf.py`: split `main`, only if the regenerated URDF and meshes, written to a temporary folder,
  are byte-identical to today's output from the same input. Otherwise leave it.
  Regenerated into a temporary folder from the same input: the URDF, all 19 meshes and the printed gripper table are byte-identical to the old generator's output and to the files in the repository.

### Finish

- [x] **19.** Update file references in `CLAUDE.md` / `PROJE_REHBERI.md` if any changed, run everything once more, report.
  No file moved and no documented name was removed, so `CLAUDE.md` and `PROJE_REHBERI.md` needed no change. The final run covered all 233 tests and every old-against-new comparison above.

### Left alone by default

- `half presentation/`: a new training round is prepared (`TASARIM.md`) and copies of these files live on Drive/Colab.
- `Real-Sim/`: cannot be checked without the board and arm.
- `modal_app.py`: a real check costs Modal credit.
- `Paper/`: produced the published numbers and has no tests.
- `writer.py`, `phone_server.py`, `index.html`, configs, the notebook, the folder name `structral_change_test`.

## 7. Bugs found

Not fixed here. "Reproduced" means shown by running it in isolation; "read" means seen in the code only.

| # | Where | Problem | Evidence |
|---|---|---|---|
| 1 | `Paper/scripts/real/run_arms.sh:9` | With one argument, `shift 2` does nothing, so `run_arms.sh 3` runs an arm called `3` instead of the defaults | Reproduced (argument lines only) |
| 2 | `cloud/train_entry.py` | `--dry-run` creates the run folder; the same run name is then refused | Reproduced |
| 3 | `cloud/devir.py` `cmd_durum` | One unreadable tar is reported as a warning, then the command still stops before showing the budget | Reproduced |
| 4 | `Paper/scripts/real/matcher.py` `summary` | The text promises at least 95% refusal on the calibration set; the threshold gives 93.3% (28 of 30) for e5 and LaBSE | Confirmed in `summary.csv` |
| 5 | `Paper/scripts/other/backbone_pretest.py` `normalize` | A capital `İ` splits the word (`İki` becomes `i ki`), so a right Turkish answer can count as wrong | Reproduced; effect on saved results not checked |
| 6 | `robots/kinematics.py` `_finger_hulls` | The cache ignored the URDF path given. The unused argument was removed in step 16, so this one is gone | Reproduced |
| 7 | `recording/validate.py` | A sidecar row without a valid `command` is reported, but the later coverage and held-out checks read it again and crash (`KeyError: 'command'`) | Reproduced |
| 8 | `teleop/teleop_ps4.py:160` | Key A sends the opposite sign to pushing the stick left, D the opposite of right | Read; intended direction unknown |
| 9 | `Real-Sim/.../mahut_kol.py:193` | The gripper is limited to pi, while the simulation closes at 2.094 rad, so a command could go past closed | Read; depends on the real gripper |
| 10 | `scripts/open_loop_check.py:80` | The last valid window of each episode is skipped | Read |
| 11 | `teleop/phone_webxr.py:243` | After a partial step, position and tilt are re-synchronized but roll is not | Read; may be intended |
| 12 | `recording/record_teleop.py:156` | The comment says scene seeds never repeat between sessions; the formula can repeat them | Read; needs many retries |
| 13 | `cloud/train_entry.py` | Without `--launch-id`, `launch.json` gets a generated id but `attempts.jsonl` records none | Read |
| 14 | `cloud/modal_app.py` `_gpu_key` | GPU names such as `A10G` do not match the price table; only the cost estimate is affected | Read |
| 15 | `scripts/mjcf_to_urdf.py:262` | Deletes every `*.stl` in the output's `meshes` folder, also with a custom `--out` | Read |
| 16 | `scripts/arm_capacity.py` | Temporary URDF files are left behind | Read |
| 17 | `recording/act_dataset.py` | A failure midway leaves a partial output folder, which then blocks a retry | Read |
| 18 | `Paper/scripts/real/modal_libero.py` | The `SC_*` arms are accepted, but their files are not copied into the image | Read |
| 19 | `scripts/arm_capacity.py` `dyn_report` | Printed labels call gravity-off the "sim varsayılanı", but `MahutRobot` simulates with gravity on | Read |

## 8. Questions

1. **Scope:** is it right to leave `half presentation/`, `Real-Sim/`, `Paper/` and `modal_app.py` alone, as in section 6?
2. **Workspace comment** (`multi_shape_task.py:95`): it says the area was computed for 40–55° grasps, but grasps are now
   0–30°. Was the area recomputed for the new arm? Until answered, the comment stays.
3. **Keyboard A/D** (bug 8) and **gripper limit** (bug 9): which behavior is intended? Neither will be changed here.
