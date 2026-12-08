# Plug insertion policies (trained 2026-11-06/07)

16 policies: 4 model families × 2 datasets × 2 camera sets. All were trained on GPULab for 100k steps, and the
checkpoints are in `outputs/train/plugs/<run>/`. Settings below come from the GPULab job commands and the stored
checkpoint configs.

## Grid

| Family | Run prefix | Checkpoint |
|---|---|---|
| LeRobot Diffusion Policy (UNet) | `plugs_light_umi_rel[_seat]_wrist[_scene]` | `checkpoints/100000/pretrained_model` |
| DiT pooled | `dit_pooled_{rel,seat}_wrist[_scene]` | `policy_step100000.ckpt` |
| DiT tokens | `dit_tokens_{rel,seat}_wrist[_scene]` | `policy_step100000.ckpt` |
| DiT DINO | `dit_dino_{rel,seat}_wrist[_scene]` | `policy_step100000.ckpt` |
| LeRobot DP, sim+real mix (2026-11-13) | `dp_{rel,seat}_wrist_scene_sim50`, `dp_rel_wrist_scene_sim90` | `checkpoints/{025000,050000,075000,100000}/pretrained_model` |
| DiT DINO + attention pool + colour aug (2026-11-13) | `dit_dino_ast_apool_aug_seat_wrist_scene` (only this one) | `policy_step{25000,50000,75000,100000}.ckpt` |

The `dit_dino_ast_apool_aug_seat_wrist_scene` run (GPULab job 733ad425) used:

```bash
start_plugs_training.sh dit --architecture tokens --vision-encoder dinov3 --audio-encoder ast --pooling attention \
  --ema --time-sampling logit_normal --bf16 --image-transforms \
  --dataset-root /project_ghent/plugs/datasets/plugs_light_umi_rel_seat --relative-actions \
  --reference-key observation.eef_pose --use-imagenet-pretrained --image-size 0 --steps 100000 \
  --save-every-steps 25000 --num-workers 8 \
  --image-keys observation.images.wrist_image observation.images.scene_image observation.audio.spectogram_values \
  --output-dir /project_ghent/plugs/outputs/train/plugs/dit_dino_ast_apool_aug_seat_wrist_scene
```

The defaults are 8 queries per pool, all encoder layers pooled. The model has 197 M parameters (68.3 M at LR 3e-4,
128.7 M encoder parameters at 3e-5). It trained on an RTX 4090 to a final train loss of 0.015.

Each family is trained with every combination of:

- **Dataset**
  - `rel` = `plugs_light_umi_rel`, 11 demos, 10-dim action `[xyz, rot6d, gripper]`.
  - `seat` = `plugs_light_umi_rel_seat`, the same 11 demos plus an 11th action element `seated` (0/1 label).
- **Cameras**
  - `wrist` = wrist camera + audio spectrogram.
  - `wrist_scene` = wrist + scene camera + audio spectrogram.

Every input image is 320×180 (spectrogram: 3×298×128).

Shared by all 16 runs:

- 21-dim state (`observation.state`).
- UMI relative actions: each action chunk is expressed in the frame of `observation.eef_pose`.
- A 16-step horizon, of which the first 8 actions are executed before replanning.
- Pretrained encoders, each fine-tuned.
- One separate encoder per input.

## Architectures

| | LeRobot DP | DiT pooled | DiT tokens | DiT DINO |
|---|---|---|---|---|
| Policy | `diffusion_audio` (lerobot fork), 1D conv UNet, FiLM conditioning | `DiTPolicy` (`baseline/dit_policy.py`) | `DiTTokenPolicy` | `DiTTokenPolicy` |
| Generative model | DDPM training (100 steps, epsilon), 100 DDIM sampling steps (`num_inference_steps` unset) | flow matching, 10 Euler steps | flow matching, 10 Euler steps | flow matching, 10 Euler steps |
| Camera encoder | ResNet18 (ImageNet, BatchNorm), global average pool (`image_pooling: "avg"`; the `spatial_softmax_num_keypoints` setting is unused) → 512-dim vector | ResNet18 (ImageNet, BatchNorm), global average pool → 1 vector | ResNet18 (ImageNet, GroupNorm), no pooling → grid of tokens (stride 32) | DINOv3 ViT-S/16 (LVD-1689M) → patch tokens (stride 16) |
| Audio encoder | AST (AudioSet), fine-tuned, embedding, concat fusion | ResNet18 on the spectrogram as an image (pooled) | ResNet18 on the spectrogram as an image (tokens) | AST (AudioSet) |
| Fusion of observations | all features concatenated → FiLM in every UNet block | features + proprio + flow time → one vector → adaLN-Zero in every block | transformer encoder over image/audio/proprio tokens; decoder block *i* conditioned on mean of encoder layer *i* | same as tokens |
| Size | UNet `down_dims [512, 1024, 2048]`, kernel 5 | hidden 256, 4 blocks, 4 heads | 6 encoder + 6 decoder blocks, hidden 512, 8 heads, FF 2048, dropout 0.1 | same as tokens |
| Observation history | 2 steps | 1 step | 1 step | 1 step |
| Parameters (wrist runs) | 419 M | 28 M | 71 M | 156 M |
| LR / encoder LR | 1e-4 (all weights) | 1e-4 / 1e-4 | 3e-4 / 3e-4 | 3e-4 / 3e-5 (`--encoder-lr-scale 0.1`) for DINO and AST (the tokens default is now 1e-4, see below) |
| Batch size | 32 | 64 | 64 | 64 |
| Image crop | random 162×288 (0.9) | random crop 0.9, native resolution (`--image-size 0`) | same as pooled | same as pooled |
| Extras | — | — | — | `--ema`, `--time-sampling logit_normal`, `--bf16` |

The DiT tokens and DINO architecture follows DiT-Block Policy (Dasari et al.). The LeRobot DP parameter count
includes the AST encoder.

**Learning rate (2026-11-27):** the tokens DiT default is now 1e-4 (encoders 1e-5), not DiT-Block Policy's 3e-4. That
paper tuned 3e-4 for a ResNet18 encoder at batch 150. With DINOv3 + AST, batch 64 and 50 % sim data
(`--mix-dataset-root`), 3e-4 diverged twice: the grad norm jumped to about 1e10 at step ~7.8k. The same run at 1e-4
trained cleanly to a loss of 0.018 (`dit_dino_ast_apool_aug_seat_wrist_scene_sim50_lr1e-4`, wandb
`rtalwar/lerobot/fpn3unup`). The real-only runs in the table above were trained at 3e-4.

| Augmentation | LeRobot DP | DiT (all, runs so far) |
|---|---|---|
| Random crop | 162×288 | 0.9 of height and width |
| Colour (brightness 0.8–1.2, contrast 0.8–1.2, saturation 0.5–1.5, hue ±0.05, sharpness 0.5–1.5; up to 3 per frame, random order) | yes, on the cameras **and the spectrogram** (lerobot treats every video key as a camera) | no; available since 2026-11-13 as `--image-transforms` (cameras only) |

## New DiT options (2026-11-13; trained once, as `dit_dino_ast_apool_aug_seat_wrist_scene`)

- `--image-transforms`: the colour augmentation of the LeRobot DP configs (table above), applied to the cameras
  before the random crop, not to the spectrogram.
- `--pooling attention` (tokens only): decoder block *i* is conditioned on an attention pool of encoder layer *i*
  instead of the mean of its tokens. `--pool-queries` (default 8) learned queries cross-attend to the layer's
  tokens, and their outputs are flattened and projected back to the hidden size. `--pool-layers all|last`: every
  encoder layer, or only the last one (the other layers keep the mean). About 3.2 M parameters per pooled layer at
  hidden 512 with 8 queries. The attention starts close to uniform. `lerobot_dataset/plot_attention_maps.py` plots
  where each query looks. Checkpoints without the pooling keys load as mean pooling.

### Confounds to keep in mind

- **DINO vs tokens is not a vision-only comparison.** The DINO runs also change:
  - the audio encoder (AST instead of ResNet18);
  - EMA weights;
  - logit-normal flow-time sampling;
  - bf16;
  - a 10× lower LR for the pretrained encoders.
- **DINO fine-tuning is mild.** After 100k steps the DINO weights moved 3.8–4.4 % (relative L2 distance) away from
  the pretrained DINOv3.
- **LeRobot DP vs DiT.** These differ in nearly everything: UNet vs transformer, DDPM vs flow matching, observation
  history 2 vs 1, AST vs ResNet audio, and batch size.
- To isolate the vision encoder, retrain `--vision-encoder dinov3 --audio-encoder resnet` without `--ema`,
  `--time-sampling logit_normal` and `--bf16`.

## Training commands

All runs go through `start_plugs_training.sh` on GPULab (`~/.claude/skills/gpulab/plugs/`).

```bash
# LeRobot DP: full TrainPipelineConfig, e.g. configs/plugs-light-umi-rel-wrist-scene-diffusion-audio-config.json
start_plugs_training.sh lerobot <config.json>

# DiT, shared args
start_plugs_training.sh dit --dataset-root <plugs_light_umi_rel | plugs_light_umi_rel_seat> \
  --relative-actions --reference-key observation.eef_pose --use-imagenet-pretrained --image-size 0 \
  --steps 100000 --save-every-steps 25000 --num-workers 8 \
  --image-keys observation.images.wrist_image [observation.images.scene_image] observation.audio.spectogram_values \
  --output-dir outputs/train/plugs/<run> \
  <family args>

# family args
#   pooled: --architecture pooled
#   tokens: --architecture tokens
#   DINO:   --architecture tokens --vision-encoder dinov3 --audio-encoder ast --ema --time-sampling logit_normal --bf16
```

## Results so far (2026-11-12)

Offline (open loop) on training episode 0 of `plugs_light_umi_rel_seat`, from
`lerobot_dataset/offline_policy_eval.py`. Figures are in
`outputs/plugs/offline_eval/<run>/plugs_light_umi_rel_seat/episode_000.png`.

All policies were trained on this episode, so the numbers measure how well each model fits its training data,
not how well it generalises.

| Family | Position error, mean (worst) | Gripper error | Seated first predicted (label 55.6 s) |
|---|---|---|---|
| DiT pooled | 0.2 mm (≤ 1.7 mm) | 0.1 mm | 55.6 s |
| DiT tokens | 0.3 mm (≤ 4.3 mm) | 0.1–0.15 mm | 55.6 s |
| LeRobot DP | 0.4–0.5 mm (≤ 2.7 mm) | 0.1 mm | 55.4–55.7 s |
| DiT DINO | 0.3–0.8 mm (up to 19 mm) | 0.1–0.2 mm; off around the gripper open/close at 11–15 s | 55.6 s |

For scale, holding the current pose would give 2.4 mm mean error.

Live rollouts (`datasets/eval_plugs/`, 105 s timeout):

| Run | Episodes | Outcome |
|---|---|---|
| `lerobot_rel_wrist_scene` | 10 | 4 partial, 6 fail |
| `lerobot_seat_wrist_scene` | 10 | 6 partial, 4 fail |
| `dit_dino_rel_wrist_scene` | 2 | 2 fail |
| `dp_seat_wrist_scene_sim50` 75k (2026-11-16, `--seated-steps 10`) | 10 | 6 seated, 1 partial, 3 fail |
| `dp_rel_wrist_scene_sim50` 75k (2026-11-16) | 10 | 1 partial, 9 fail |
| `dp_rel_wrist_scene_sim90` 75k (2026-11-16) | 10 | 10 fail (3 plug shot away by an early gripper close) |

The 2026-11-16 analysis is in `outputs/plugs/live_eval_2026-11-16/REPORT.md`. sim90 pushes at half the force because
the twin's contact is about 2x stiffer than the real one. Seat sim50 reproduces the demos' tilted, sustained push. Its
advantage is confounded by a two-cluster hole registration (H: 5/5 seated) and one training seed per arm.

In both DINO failures the gripper released at the wrong time:

- **Episode 0:** it opened at about 10 cm above the hole.
- **Episode 1:** it never released.

### Validation action error (held-out other-lighting demos)

Open loop, all 11 episodes of each set, mean over episodes (2026-11-13, `lerobot_dataset/offline_policy_eval.py`):

- **Training (T):** `plugs_light_umi_rel_seat`.
- **Validation (V):** `plugs_otherlight_umi_rel`, 11 demos under different lighting, with no seated labels.

Per-run metrics are in `outputs/plugs/offline_eval/<run>/<dataset>/metrics.json` (log:
`outputs/plugs/validation/lerobot_validation.log`). Holding the current pose gives a mean position error of
2.47 mm (T) and 2.25 mm (V).

| Checkpoint | Position mean T / V (mm) | Position p90 T / V (mm) | z T / V (mm) | Rotation T / V (°) | Gripper T / V (mm) | Seated acc. (T) | Live (10 rollouts) |
|---|---|---|---|---|---|---|---|
| `plugs_light_umi_rel_wrist` | 0.42 / 4.27 | 0.77 / 8.52 | 0.28 / 2.96 | 0.13 / 1.11 | 0.08 / 16.4 | — | not run |
| `plugs_light_umi_rel_wrist_scene` | 0.41 / 5.03 | 0.75 / 9.65 | 0.27 / 3.84 | 0.13 / 1.09 | 0.08 / 16.8 | — | 4 partial, 6 fail |
| `plugs_light_umi_rel_seat_wrist` | 0.45 / 4.79 | 0.82 / 9.55 | 0.30 / 3.55 | 0.14 / 1.14 | 0.09 / 15.2 | 1.00 | not run |
| `plugs_light_umi_rel_seat_wrist_scene` | 0.44 / 4.61 | 0.80 / 9.00 | 0.28 / 3.30 | 0.14 / 1.11 | 0.09 / 14.9 | 1.00 | 6 partial, 4 fail |
| `dit_dino_rel_wrist` (old, deleted) | 0.7 / 5.4 | | | | 0.26 / 4.6 | | |
| `dit_dino_rel_wrist_scene` (old) | 0.3 / 5.1 | | | | 0.21 / 3.3 | | 2 fail (2 rollouts) |
| `dit_dino_seat_wrist` (old) | 0.3 / 5.6 | | | | 0.11 / 5.5 | | |
| `dit_dino_seat_wrist_scene` (old) | 0.3 / 5.1 | | | | 0.11 / 3.0 | | |

The DINO rows were measured before those checkpoints were deleted. Only the position mean and gripper error were
kept for them.

Interpretation:

- All four LeRobot DP checkpoints fit their training demos almost exactly but have about 10× that error on the
  other-lighting demos. At 4.3–5.0 mm they are about twice as bad as holding the current pose (2.25 mm), so they
  generalise no better to new lighting than the old DINO DiTs did, despite their colour augmentation.
- The gripper is the clearest failure. On the validation demos the DP keeps predicting a half-open gripper
  (~15–30 mm) while the demo holds it closed (0 mm): only 4–7 % of the closed frames get a prediction below 5 mm.
  Its 15–17 mm gripper error is 3–5× that of the old DINO models.
- The differences between the four DP checkpoints on validation (4.3–5.0 mm) are small next to the
  training→validation gap. The wrist-only `rel` run is best there.
- Only two of these checkpoints have live results. The seat run, with 6 partial insertions, has the lower validation
  error (4.61 vs 5.03 mm), the direction abc.bot predicts. But two points cannot test a correlation.
- No run failed and there are no NaNs. The seat checkpoints predict `seated` > 0.5 somewhere in 8/11 (wrist) and
  11/11 (wrist + scene) validation episodes. This is unscored because the set has no labels.

### Training vs validation error per checkpoint (2026-11-14)

Open loop, all episodes, mean over episodes:

- **T:** `plugs_light_umi_rel_seat`, the training demos.
- **VL:** `plugs_val_light_umi_rel`, 3 held-out demos under the same lighting. This is the main validation set.
- **VO:** `plugs_otherlight_umi_rel`, 11 held-out demos under other lighting.

Holding the current pose gives 2.47 / 3.60 / 2.25 mm on T / VL / VO. Details and per-episode numbers are in
`outputs/plugs/validation/REPORT.md`.

| Checkpoint | Position mean T / VL / VO (mm) | Gripper T / VL / VO (mm) |
|---|---|---|
| `dit_dino_ast_apool_aug_seat_wrist_scene` 25k | 3.25 / **6.30** / 6.85 | 2.09 / 3.20 / 4.74 |
| ″ 50k | 2.22 / 6.64 / 7.74 | 1.15 / 2.64 / 6.12 |
| ″ 75k | 1.42 / 6.51 / 7.61 | 0.66 / 2.45 / 6.00 |
| ″ 100k | 1.18 / 6.65 / 7.76 | 0.55 / 2.53 / 6.26 |
| LeRobot DP, 4 runs (100k) | 0.41–0.45 / 5.41–5.70 / 4.27–5.03 | 0.08–0.09 / 1.4–2.0 / 14.9–16.8 |
| old DINO DiTs (deleted) | 0.3–0.7 / — / 5.1–5.6 | 0.11–0.26 / — / 3.0–5.5 |

- **Best checkpoint.** 25k has the lowest validation error (VL 6.30 mm). The spread between checkpoints, 0.35 mm,
  is within the noise of 3 episodes. VL error is flat while T error keeps falling.
- **Comparison with the other policies.** The new DiT is worse than the LeRobot DP and than holding the pose on
  both held-out sets. Its VO gripper error is much lower than the DP's: the colour augmentation may help there, but
  this is not isolated.
- **The encoder collapses (see REPORT.md).** The attention maps show spatially uniform attention: uniform in encoder layers 1–5 (exactly in 3–5;
  layers 1–2 are near-uniform only in the first ~12 s of the episode), and flat within each camera even in layer 0. All observation tokens become identical by
  layer 2–3 (rank collapse). The pooled conditioning depends almost only on proprio: swapping the images and audio
  for those of another frame changes it by 0.3 %, swapping the proprio by 58 %. So the attention pooling had
  nothing to select, and this checkpoint effectively ignores the cameras and the spectrogram. Check this on any
  future tokens DiT before a live eval.

### Sim+real mixed LeRobot DPs (2026-11-16)

These are the same `diffusion_audio` configs as the real-only `*_wrist_scene` runs, trained on a mix of the real
demos and 268 MuJoCo twin episodes:

- **sim50:** 50 % sim frames (real ×29).
- **sim90:** 90 % sim frames (real ×3).

`dp_seat_wrist_scene_sim90` died on GPULab and left no checkpoints. Full tables, the direction cosines and an
image-swap test are in `outputs/plugs/validation/REPORT.md`.

| Checkpoint | Position mean T / VL / VO (mm) | Gripper T / VL / VO (mm) | Direction cos VL |
|---|---|---|---|
| `dp_rel_wrist_scene_sim50`, best VL at 75k (100k for T) | 0.78 / 5.51 / 4.21 | 0.13 / 1.00 / 3.83 | -0.05 (100k) |
| `dp_seat_wrist_scene_sim50` 75k (100k for T) | 0.81 / 5.20 / 3.91 | 0.14 / 1.25 / 3.10 | +0.08 |
| `dp_rel_wrist_scene_sim90` 75k (100k for T) | 1.28 / **5.16** / 4.10 | 0.19 / 1.20 / 2.20 | +0.04 |
| real-only LeRobot DP `*_wrist_scene` (100k) | 0.41–0.44 / 5.59–5.70 / 4.61–5.03 | 0.08–0.09 / 1.4–1.5 / 14.9–16.8 | -0.05 to -0.09 |
| hold the current pose | 2.47 / 3.60 / 2.25 | | |

- **Real validation position: hardly better.** It is 5.2 vs 5.6–5.7 mm, within the noise of 3 VL episodes. The
  motion direction is still uncorrelated with the demos (cosine about 0), and all runs are worse than holding the
  pose. sim50 and sim90 are not distinguishable.
- **Robustness to lighting: clearly better.** The other-lighting gripper error falls from about 15 to 2–4 mm, and
  VO position from 4.6–5.0 to 3.9–4.2 mm.
- **The DP uses the cameras, unlike the collapsed DiT.** Swapping the wrist image of VL frame 300 for that of frame
  30 moves the predicted chunk by 13–16 mm and opens the gripper by about 23 mm. Swapping the state changes it by
  only 1.6–3.7 mm, against 1.5 mm of sampler noise.
- **Live eval (2026-11-16):** `dp_seat_wrist_scene_sim50` 75k seated 6/10 (see Results). Compared against the real-only seat run
  (6 partial / 4 fail). The command is in REPORT.md.
