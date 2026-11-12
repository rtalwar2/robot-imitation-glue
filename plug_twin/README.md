# plug_twin: does instrumentation make agentic real2sim work with few demos?

Plan (approved 2026-11-07): `~/.claude/plans/composed-leaping-pike.md` (M0 real score spread, M1 oracle kill test, M2
agentic calibration A vs B, M3 cross-evaluation, M4 real2sim2real + ablations). CPU sim code; data =
`datasets/plugs_big_round_black_2026-11-06_sensors_light` (12 raw demos, 10 Hz).

NOTE for the A-arm sandbox: this README and `out/` are NOT given to tuning agents (they are written by the
experimenter, who has seen the scene camera).

## Log

### 2026-11-07, M1 ingredients from robot signals (`tracking.py`, `contact_stiffness.py`)
- The UR is effectively rigid in contact: measured TCP z is within 0.02 mm (median) of the 300 ms-lagged servo target
  while pushing (apparent stiffness ~700 N/mm); free air 0.0 +- 0.5 mm. => the twin drives the TCP kinematically
  along the MEASURED pose; all contact compliance lives in the plug / sheet / mount.
- 56 pushes in 12 demos, all with closed (empty) fingers on the released plug: contact onset at TCP z ~90-92 mm,
  ~8 mm travel per push (median), peak Fz median 52 N (max 97 N), loading stiffness 5.2 N/mm (IQR 4.1-6.4).
  0.2 mm/N is far softer than the rubber alone should be: the 2 mm sheet / its mount deflects too. Robot signals
  cannot split plug vs sheet compliance -- a candidate place where the scene camera (which sees the sheet move)
  adds information.

### 2026-11-07, M1 pre-registration (written BEFORE any fit)
- Split of the 12 raw demos: fit = episodes 0, 2, 4, 6, 8, 10; held-out = 1, 3, 5, 9, 11; ep7 (dropped plug,
  recovered) = stress case, reported separately. Same split for every later twin (A, B, oracle).
- M1a, reduced-order oracle physics (`oracle_reduced.py`, numpy, driven by the MEASURED TCP pose and gripper):
  - force: Fz = k * max(0, z_c - z_tcp) (plug + sheet compliance; the UR is rigid in contact, see above)
  - insertion: a lip of N = 8 segments around the hole; during a push the force is shared over the segments with an
    off-centre lever: F_i = F/N * max(0, 1 + lam * (d . u_i) / R), d = TCP xy - plug centre, R = 10 mm (hole radius);
    plug centre = gripper xy at the release + a fitted constant bias; a segment snaps through once F_i > f_snap,
    for good. Partially in = first segment through, seated = all through.
  - parameters: k, z_c, lam, f_snap, bias (2). Fit (oracle: uses the seat labels) on the fit episodes.
- Kill criterion (fixed now): on the 5 held-out demos, Fz RMSE <= 30 % of the real peak Fz AND |seat frame error|
  <= 10 frames on >= 4/5. If the oracle fails, M2 (A vs B) is moot; report it.

### 2026-11-07, M1a oracle v1 result (`oracle_reduced.py`, `out/oracle_reduced.json`)
- Fit (DE, 6 params): k = 5.6 N/mm, z_c = 90.4 mm, lam = 0.40, f_snap = 6.4 N/segment, plug-centre bias (-12.4, 0.7) mm.
- Held-out: Fz RMSE 8-12 % of peak on 5/5 (passes the 30 % bar easily) but seat frame within +-10 frames on only
  1/5 (3/5 never seat in the model, ep5 63 frames early) => v1 FAILS the kill criterion.
- The held-out set has now been seen once. Protocol from here (so the held-out test stays honest): further oracle
  STRUCTURES are compared by leave-one-out CV on the 6 fit episodes only; exactly one final oracle is then evaluated
  once on the held-out set, and that result is the M1 verdict. Every variant tried is listed here.

### 2026-11-07, M1 VERDICT: the reduced oracle FAILS the pre-registered kill criterion
- LOO-CV on the 6 fit episodes (`oracle_variants.py`, `out/oracle_variants.log`), seat within +-10 frames:
  v1 base 0/6, v2 re-centre 0/6, v3 tilt 2/6, v4 fatigue 1/6, v5 re-centre+fatigue 0/6, v6 all 0/6; force RMSE
  10-13 % of peak in every variant.
- Final oracle = v3 (TCP-tilt lever), fitted on the 6 fit episodes, ONE held-out evaluation (`final_oracle.py`,
  `out/final_oracle.json`): force RMSE 8-12 % of peak on 5/5 (pass); seat within +-10 frames 1/5 (ep5 -4; eps 1, 3,
  9, 11 never seat in the model) => FAIL. The fit episodes are matched almost exactly (4/6 within 2 frames):
  the model memorises, it does not predict.
- What the model CAN predict on held-out: the first partial insertion (346 vs 345, 369 vs 376, 510 vs 513; 548 vs
  576) and the force profile. What it cannot: which later push completes the seating.
- Scene-camera resting offset (`scene_offset.py`): the plug resting on the hole looks centred from below (< 0.1 mm)
  in every episode -- the dark disk at rest is the hole, so this measurement gives the twin nothing; the release vs
  tag-hole offset only shows the known tag bias (~(-10, -9) mm).
- Interpretation (not yet decided -- user's call, the gate is pre-registered):
  1. as specified (deterministic replay, +-10 frames) the plug twin is not reachable with a reduced model driven by
     robot signals, even with the labels in the fit => M2 as designed is moot;
  2. seating looks stochastic given the robot trajectory: a stochastic twin (a per-push seating hazard) judged on
     distributional calibration (likelihood / Brier of seating per push, seat-push index) is the natural
     reformulation -- a CHANGE of the M1 criterion that must be pre-registered anew;
  3. a full MuJoCo snap-fit with the real plug shape might predict more, at much higher cost, with no evidence yet.

### 2026-11-08, M1 re-registered with the user (written BEFORE any new fit)
Why: the goal is a twin that responds to pushing like reality, not one that predicts which push seats the plug (the
demos are not optimal: early pushes often did nothing, and segments that snapped could pop back out -- visible in the
labels as "passing partials", ep0 561-567, ep7 1110-1119, ep10 584-590, which oracle v1 ignored by making snaps
permanent).
- Model change (oracle v2): reversible lip segments -- a segment that snapped through can pop back out (e.g. when the
  opposite side is loaded / the plug rocks, or on unloading while only partly in); stochastic thresholds allowed.
- New M1 criterion on the 5 held-out demos (same split), replaying the real motions (for a stochastic twin: the
  majority outcome over 20 seeds):
  1. force: Fz RMSE <= 30 % of the real peak (as before);
  2. ends seated: the twin's plug is seated at the end of the replay on >= 4/5 (reality: 5/5);
  3. not too easy: the twin does not seat before the real first partial insertion (or, without one, before the real
     seat - 50 frames) on >= 4/5;
  4. order: partly in before fully in wherever the real plug was partly in first.
  "Pushes needed" is NOT a criterion (non-expert demos). The demos only contain successes, so they cannot show
  the twin fails when reality fails: the M0 real rollouts (with failures) are the second check once they exist.

### 2026-11-08, setup of the A vs B build (user decision)
- Twin A: built by a FRESH agent the user starts in ~/plug_twin_A (empty memory), from `BRIEF.md` (neutral: no scene
  camera, no seat labels, none of this log) and `data/plugs_big_round_black_2026-11-06_no_scene` = the 6 fit
  episodes (0, 2, 4, 6, 8, 10) without scene_image (videos, features, stats removed; loads with LeRobotDataset).
  Same deliverable interface as B: twin.simulate(robot_pose, gripper_state) -> fz, plug_state, plug_pose;
  twin.render_wrist(...). Its session transcript is audited afterwards for reads outside ~/plug_twin_A.
- Twin B: built here (with everything: scene camera, seat labels, the user's strategy notes), fitted on the same 6
  fit episodes; the 5 held-out episodes score both.
- B1 (`camera.py`, `out/camera_check.png`): the wrist camera model (fx = 931/4 at 320x180, hand-eye pose from
  camera_pose_left_wrist.json) projects the tag-estimated hole rim onto the real target hole in the hover, high and
  final frames, a few mm off (the known tag error) -> usable for back-projecting a photo texture of the sheet.
- B2 (`hole_register.py`, `out/hole_register.png`): per-episode hole centre from the FIRST wrist frame (the see-through
  hole is the bright opening nearest the projected tag estimate; its centroid's camera ray intersected with the
  tag's sheet plane). Sits on the opening in 12/12 episodes; the projected 10 mm rim matches the opening's size
  (confirms fx). The tag estimate is off by (-3..-18, -2.5..-6) mm, mean ~(-10, -4) mm: a consistent bias plus a few
  mm per episode. Uses only per-recording inputs (robot pose, first wrist frame, tag), so it is legal for any twin.

### 2026-11-08, M1 (re-registered) verdict for the reversible oracle (`oracle_reversible.py`, `out/oracle_reversible.json`)
- Held-out: force 5/5, not too easy 5/5, order 5/5, ENDS SEATED 2/5 (eps 1, 3, 9 never seat: too hard) -> FAIL
  (needs >= 4/5). Stress ep7 (dropped plug) seats at 1118 vs 1120 real. Fit: 6/6 seated, ep0 too early.
- Fitted: k 5.9 N/mm, z_c 90.2 mm, lam 0.19, tilt lever -1.3, thresholds lognormal mu 1.53 (4.6 N/segment) with
  sigma -> 0 (the fit removed the randomness), f_rock 55 N, p_pop 0.63; plug centre = release point + (-21, +13) mm.
- Likely cause: the plug centre. The constant offset from the release point stands in for the hole position, which
  B2 shows varies by up to 15 mm between episodes. Next (fit episodes only, LOO): plug centre = the registered hole
  centre (B2, from the first wrist frame -- legal for any twin).
- B3b (`train_splat.py`, ~/tools/splat_env: torch 2.7.1+cu126, gsplat 1.5.3 prebuilt): Gaussian splat of the cell from
  the 678 pre-release wrist frames of the 6 fit episodes, directly in the robot base frame (the sheet is static:
  registered hole xy std 1.6 / 0.2 mm), plug + fingers masked. 7000 steps on the 4090 (~few min), 206k Gaussians.
  Held-back frames (every 10th, n=74): mean |err| 7.7/255 (the flat texture: 11-33). It reproduces the formed panel
  (the fold, scratches, the second hole, the collar, lamp highlights) -- `out/splat/val_grid.png`. Artefacts: blobs in
  the never-seen masked bottom centre (to prune), speckle at the top border.
- B3c (`prune_splat.py`): pruned 47k Gaussians whose centre never lands in an unmasked training pixel + 53k nearly
  transparent ones (107k kept); val err 8.0/255. The grey blobs are gone; a dark smudge remains below the hole in some
  views -- most likely the gripper's moving SHADOW (and view-dependent lamp highlights) that a view-independent
  (colour-only) splat can only explain with floaters. A temporal-variance mask did NOT isolate the gripper (dark
  sheet regions are also static); dropped. To do later: view-dependent colour (SH degree 3), shadow handling.
  Next: render plug + fingers (they cover that region) and composite over the splat.
- B4a (`gripper_sprites.py`): the gripper is rigid in the camera frame, so it is a photo sprite: foreground =
  |real - splat background| > 0.12, colour = per-pixel median, alpha = foreground frequency. "held" (plug between the
  fingers, 348 hover frames): clean -- the black ribbed plug with its highlight and both grey fingers
  (`out/sprites/held.png`). "closed" (empty fingers): the lift frames are poorly covered by the splat, so background
  leaks in; a brightness segmentation of the fingers in the held sprite also failed (mid-grey, shaded). To do: finger
  outlines placed by hand on the held sprite, shifted inward by ~21 px (12 mm per finger at ~13 cm).
- Plug-centre LOO on the fit episodes (`oracle_reversible_loo.py`): release+offset: ends seated 2/6, not too easy
  5/6, both 1/6; registered hole: ends seated 4/6, not too easy 4/6, both 2/6 -> the hole-centred structure is the
  final one; ONE held-out evaluation (`final_reversible.py`). Note: the held-out set was looked at for v1 and the
  first reversible version, so this is its third use; no further structures will be tried on it.
- B4b (`closed_sprite.py`): closed fingers = the held sprite's two finger regions (hand-placed boxes, plug pixels
  removed) shifted 22 px (12 mm) inward each; they meet at the image centre like the real closed fingers.
- B5 (`hole_triangulate.py`): hole centre triangulated from 119 rays (the see-through opening tracked during the
  descent of the fit episodes; median ray miss 0.38 mm): (353.1, 208.3, 104.6) mm, bootstrap std over episodes
  (0.6, 0.1, 2.7) mm. Agrees with the ArUco tag estimates (mean z ~101 mm). The splat's depth was NOT usable (a plane
  fit to it came out nearly vertical, 7 cm off; narrow baseline) -- dropped.
  Consequence: every push starts at TCP z ~90 mm, i.e. ~15 mm BELOW the sheet, so the recorded TCP is not the
  fingertips: it sits ~2 cm beyond them (as if set at the tip of a held object). The twin carries a fitted
  TCP-to-fingertip offset along tool z; rendering is unaffected (the hand-eye pose is relative to the same TCP).
- B6 (`twin_b/render.py`): the wrist renderer = splat background + released plug (dark rubber Gaussian disk at
  plug_pose; the splat's see-through-hole light inside the hole cylinder is removed under it) + gripper sprite (held,
  or the fingers shifted by the gripper width). `out/twin_b_render_check.png` (real above sim; held / pushing /
  seated): held matches; pushing/seated now show the dark plug under the closed fingers like real, but the sim plug
  is a bit small / high, has a warm highlight remnant at its edge, and lacks the dark collar ring -- next: fit the
  plug's size, height and shading to the push frames of the fit episodes.

### 2026-11-08, M1 FINAL verdict (re-registered criterion): FAIL
`final_reversible.py` (reversible oracle, plug centre = registered hole; chosen by LOO on the fit episodes), ONE
held-out evaluation: force 5/5, not too easy 5/5, order 5/5, ENDS SEATED 2/5 (ep3 and ep9 never seat, ep11 in 25 %
of the seeds; ep1 seats ~100 frames early, ep5 on time). Fit episodes 6/6 seated. Stress ep7 seats too early (0.9).
Over the three oracle structures the pattern is the same: force, order and "not too easy" generalise; WHETHER a
held-out push sequence seats the plug does not -- a reduced model driven by the TCP trajectory (+ the registered hole)
does not capture what makes the plug go in, even with the scene-camera labels in the fit. No further structures are
evaluated on the held-out episodes (used three times now).
Open (user's decision): report as negative / richer physics (MuJoCo snap-fit with the plug's real shape, the
TCP-to-fingertip offset, contact patch) judged on NEW held-out data (the M0 real rollouts) / continue B for its
visual realism and treat seating as a calibrated stochastic event.
- B7 (`state_splats.py`, user feedback 2026-11-08: "plug, fingers and hole can be much better; the sim still shows the
  light through the hole while the plug is on it"): per-state splats fine-tuned from the empty-cell splat on the fit
  episodes' frames of that state (scene-camera labels: "on_hole" = release..first push, "seated" = seat..end incl.
  the lift), fingers + jaw area masked. The plug on the hole, the hole's collar and the closed hole now come from
  the real frames: val err 4.6 (on_hole) / 7.5 (seated) per 255; no back-light; the lifted views' shadow smudge
  is gone. The renderer picks the background splat by plug state (0 empty / 1 on the hole or partly in / 2 seated).
- B8 (`finger_sprites.py`): finger sprites per width bin (closed, 2-10, 10-20, open) cut from the real frames
  against the state splats; light-grey fingers + part of the dark jaws. Twin frames now closely match real ones
  (`out/show/fingers_check.png`, incl. held-out ep3). Remaining: speckle at the top border in some views; partially
  inserted / tilted plug poses are not represented yet (they use the on_hole splat).
- B9 (`twin_b/physics.py`): simulate() of the shared interface on the reversible model (plug state per frame, plug
  pose -- resting 6 mm above seated, partly in tilted 8 deg towards the inserted side -- and snap / pop events).
  With the registered-hole parameters it seated only 2/6 fit episodes, because the twin uses ONE triangulated hole
  (static cell); refitting with that convention (`fit_twin_physics.py`, fit episodes; it also prints held-out numbers,
  informational only -- the M1 verdict stands).
- B10 (`twin_b/audio.py`): spectrogram from the REAL recordings: 3546 blocks of new rows (median 11 per frame) with
  context (plug state, Fz, gripper / TCP speed) + 18 seat-snap and 12 partial-snap blocks; the twin appends the
  nearest-context block per frame (its own snap events take real snap blocks). Replay of fit ep10 with the real
  states: newest-rows loudness tracks the real one (corr 0.79, mean 165 vs 166), at the seat 185.5 vs 188.6 real.
- SAM 3 (user offer): supported by transformers 5.22.2, but facebook/sam3 is gated (no access for ramen-noodels yet).
- B11: physics refit with the twin's convention (one triangulated hole; `fit_twin_physics.py` ->
  out/final_reversible_tri.json): fit 5/6 seated (seat within 2-10 frames), held-out (informational) 2/5 -- unchanged
  verdict. Full replays (`twin_b/replay_video.py`: physics -> plug state -> render + audio): fit ep4 twin seat 305 vs
  real 303; held-out ep3 first partial 351 (real ~345), more segments at 410-414 (real seat 415) but the last does
  not snap -> not seated.
- B12, from looking at the replays: (a) the partial splat added floaters far from the hole (speckle at the top
  border) -> state splats are now fine-tuned LOCALLY (Gaussians > 6 cm from the hole frozen at the empty cell, no
  densification there; splicing after the fact left a dark seam); (b) every lip segment emitted a "partial_snap" and
  pulled in a real snap block -> too many clicks; now only the 0 -> partly-in transition is a click event.
- B13: state splats fine-tuned with the far Gaussians (> 6 cm from the hole) kept in place and never densified, but
  free to adapt colour / opacity / scale: val err on_hole 4.47, partial 4.83, seated 7.36 per 255 (fully freezing
  them gave 9.1 / 13.3 / 16.1; unconstrained 4.6 / 4.7 / 7.5 but speckle floaters). Replays re-rendered: no speckle,
  no seam; one partial click + the seat click in the twin audio. Remaining visual nits: a small white spot in the
  open-finger sprite, a few dark specks (SAM 3 masks would clean the sprites; access requested from the user).
- B14 audio (user: "distinct blocks" in the twin spectrogram, many differences): independent 11-row blocks from
  different recordings jumped in level / texture at every seam. Now concatenative: keep playing the real continuation
  while its context is within 0.05 of the best match (max 1 s per run), else switch with a 4-row cross-fade; snap
  events insert the loudest block of one real snap, un-faded. Sweep on fit eps (margin x run): margin 0.05 + run 10
  -> row-to-row jump 1.92 vs real 1.97 (no seams; was 2.19), loudness corr 0.91 (was 0.79). Seat click 181-189 vs
  real 175-189 (fit ep0/10, held-out ep3). A subagent is reviewing further audio improvements.
- SAM 3 (access granted): "black rubber plug" finds the plug in wrist frames, "metal jaw" the fingers + dark jaws
  (the "gripper finger" prompts found nothing). `sam3_masks.py` masks all fit frames -> exact sprites + splat masks.
- B15 scene render (`twin_b/scene.py`): the fixed scene camera cannot be splatted, so it is retrieved from the
  fit episodes' real scene frames by context (plug stage, Fz, push offset from the hole, TCP tilt) with continuity;
  frames aligned on the hole (the camera drifted a few px between episodes; hole_geom.json). Held-out (aligned):
  mean |twin - real| ep3 4.1 / ep5 5.1 vs a per-stage median image 4.4 / 4.8 -- about level; frame-to-frame change
  1.2-1.4 vs real 0.7-0.8 (retrieval switches flicker). Not yet better than the stage median; to improve together
  with the audio advice (blending at switches, better context).
- Memory note: indexing an np.load()ed npz per frame (z["scene"][f]) decompresses the whole array every time; that
  (plus float64 medians over thousands of frames) got two analysis runs OOM-killed. Arrays are loaded once now.

### 2026-11-09, SAM 3 sprites + splat masks, audio review port, scene cross-fade
- B16 SAM 3 (`sam3_masks.py`, all fit frames; "metal jaw" = fingers + dark jaws, "black rubber plug"): the gripper mask
  is valid in 2358 / 3552 frames (area 300-6000 px and touching the bottom edge; it sometimes takes the whole sheet,
  or misses the fingers over a seated plug). `finger_sprites.py` now cuts the sprites from these masks instead of
  |real - splat| > thresh: the jaw trapezoids are whole, no stray spots, the held plug has no hole-ring halo.
  `state_splats.py` masks each frame's own SAM 3 gripper (+ sprite, dilated) out of the loss; val err unchanged
  (4.47 / 4.84 / 7.35: only the gripper area changed). Plug size from the SAM 3 plug masks of the seated frames:
  cap radius 17.5 mm (Ø~35 mm; 6 fit episodes 16.7-17.9), checked against the projected hole.
- B17 audio (`twin_b/audio.py`), from a review subagent (scratchpad audio_advice/, its metrics.compare):
  - BUG fixed: physics plug_state 0 = "on the hole, not in" was fed to the audio library where 0 = "held, before the
    release", so pushes before the first partial snap retrieved arm-transport sound (full-twin loudness corr 0.42).
  - the library blocks were the NEWEST rows of each stored window, which on the frames between AV1 keyframes (g=2)
    are a flat codec smear; blocks are now read at the next keyframe (AST probe "pushing" 0.74 -> 0.81).
  - context + signed dFz, contact-release flag, gripper-motion features; real seat / partial clicks mixed in the
    power domain (inaudible real partials stay silent; pops click); no reuse of a block within 50 frames.
  - full twin (reduced physics -> audio), loudness corr held-out 0.84 (was 0.45), fit eps leave-one-out 0.82;
    transient recall 0.56 (was 0.27). Remaining: the twin's seat click is only where the PHYSICS seats.
  - side finding (real data): the stored training spectrograms carry the same codec smear in their newest rows on
    inter frames, while a live policy sees clean ones -- a small train/deploy mismatch (strong clicks survive 84 %).
- B18 scene render: a 6-frame cross-fade from the old recording's continuation at each retrieval switch
  (`eval_scene.py --sweep`): |twin - real| ep3 4.04 / ep5 4.71 vs the per-stage median 4.44 / 4.76, flicker
  1.0-1.1 (was 1.2-1.4; real 0.75). Caveat: the 6 settings were compared on held-out eps 3 and 5.
- B19 render fixes (user review of the page):
  - far views in a not-seated state were broken (black smear, white blob, floaters; held-out ep3 after the lift,
    where the reduced physics never seated): the on-hole / partly-in splats were trained only on close push views
    (a real demo never lifts away before the seat). They are now used only within 15-40 mm of their training cameras
    and blend into the seated splat beyond (`render.view_support`).
  - the black fingertips (silicone pads on them) vanished in the open-finger sprite: SAM 3's "metal jaw" misses them
    in many open frames, and a wide width bin smears them below the alpha cut. Fingers are now the closed sprite
    (800+ frames) with each finger shifted sideways by 0.88 px per mm of gripper width (measured on the pads).
  - tried and dropped: one exposure per twin rollout for the scene retrieval (per-recording channel gains). Flicker
    unchanged (0.99 / 1.07 vs 0.98 / 1.10), so the visible switches are content, not exposure; the fix is a layered
    scene render driven by the MuJoCo plug pose.
- Wrist-view check of the push compliance: rendering push frames with the camera shifted by Fz / 6.3 N/mm (the sheet
  taking all the travel) is worse than no shift (ep4 7.88 vs 7.13, ep2 11.09 vs 10.79); ~15 N/mm is marginally best.
  So most of the ~8 mm push travel is NOT the sheet moving: MuJoCo puts it in the plug body (k_dome).

### 2026-11-09, notes from a related-work review (session b5: RoboSimStudio, arXiv 2610.18835)
- Closest prior work: agents (Claude Code / Codex) build a twin in NVIDIA Newton (MuJoCo-Warp + cloth + FEM soft
  bodies) from a phone video; sim-real agreement judged qualitatively, one task, policy reads sim state. Our A vs B
  design measured against real data is the step its limitations name as missing -- cite it.
- M2: give the twin-building agents a per-push feedback table (push index, frames, real vs sim peak Fz, sim plug
  state, snap / pop events, TCP offset from the hole; arm B also the scene-camera label) built from
  fit_mj_physics.criteria. It must be identical for both arms apart from that one column.
- M0 real rollouts are now worth more than another physics structure: fresh held-out data (the current held-out set
  has been used three times) and the first real FAILURES to check the twin against.
- A deforming FEM plug in Newton is the route to a real snap-fit, but only after M0: the current fit already shows
  overfitting signs with 6 fit demos (sigma_in -> 0, rest_h 6.6 mm vs the 2.5 mm start, d_tip 28 vs ~24 mm).
- The GPU fit's EPA-horizon warnings (~2 per generation of ~1e9 collision calls) are benign; final LOO scores are
  the CPU reference anyway, and constraint overflow (which would matter) is now flagged per world.

### 2026-11-09, MuJoCo twin LOO (GPU, fit_mj_physics_warp.py; fit episodes only, held-out untouched)
- Model: plug as a rigid body (flange Ø35, dome Ø24 on a spring k_dome, stem) on a 24-box ring hole in a sprung
  sheet; kinematic fingers along the measured TCP; snap-fit lip = 8 latch forces (out / transit / in, pop-back).
  Two-stage fit (force: k_dome 7.0 N/mm, d_tip; snap: k_lip, thresholds, f_out, d_pop, rest_h, hole bias), loss as
  oracle_reversible + early-partial penalty, SEAT_PULL 3. GPU batch = CPU reference within 0-2 frames, Fz 0.3-1.6 N.
- LOO (6 folds x 60 DE generations, ~5 h on the 4090; left-out scored with the CPU reference, 10 seeds):
  force 6/6 (RMSE 12-24 % of peak; reduced model 9-14 %), ends seated 3/6 (reduced 4/6), not too easy 4/6 (4/6),
  both 1/6 (2/6), seat within +-10 frames 1/6 (1/6; ep4 305 vs 303), order 6/6.
- => the MuJoCo structure does NOT predict held-out seating better than the reduced model. The parameters are not
  identifiable from 6 demos: rest_h 2.5-7.0 mm, k_lip 3.5-10, hole bias at its +-5 mm bound in 2 folds, sigma_in -> 0
  in 5/6 folds (a deterministic threshold always wins the fit). Same conclusion as M1: whether a push sequence seats
  the plug is not determined by the robot trajectory as these models see it. The MuJoCo twin's value is elsewhere:
  closed-loop contact geometry for policy rollouts, a plug pose for the renderer (posed plug: no jumps at state
  changes), and the path to a soft-body plug -- which should wait for M0 real rollouts (new held-out data, failures).
- Render (B20): plug posed by the MuJoCo pose, on each state's plug-free splat cross-faded at state changes: frame
  change at the partial snap 2.2 (state switching 7.3; real 1.8-3.3), |twin-real| 7.82 vs 7.68 (ep4). Removes a
  sim-only cue (an image jump exactly at the simulated state change) a policy could learn.

### 2026-11-10, M1-S: stochastic snap-fit model, PRE-REGISTRATION (written BEFORE any fit)
Why (user, 2026-11-10): seating is not determined by the trajectory as our models see it, so the twin should give a
calibrated DISTRIBUTION over outcomes per push sequence, not hit the exact seating push. Rendering goes back to plain
MuJoCo raster (ABC-style low fidelity) meanwhile; photorealism later.
Demo technique (user): push the released plug with the closed fingers; after a half-seated cue (wrist view or a
partial snap in the audio) push the OPPOSITE, unseated side; repeat until seated. The model must therefore respond to
WHERE a push lands relative to the segments still out.
- Model (`stochastic_snap.py`): the reversible lip of oracle_reversible (8 segments, off-centre lever lam + tilt lever,
  plug centre = registered hole + a fitted correction in +-5 mm, rock-over pop f_rock, pop at unloading p_pop), but the
  segment thresholds are REDRAWN at every push (lognormal mu, sigma; sigma >= 0.05 so the model stays stochastic) and
  the fit is maximum likelihood of the observed push-level outcomes: a particle filter (K = 256) over the pushes of an
  episode, likelihood factor per push = P(state at the end of the push = real state | the real states so far), state
  from the seat labels (0 out / 1 partly in from partially_in_frame / 2 seated from seated_frame; transient partials
  that sprang back count as 0). Force part (k, z_c) as before.
- Baseline it must beat: a constant per-push hazard (P(0->1), P(1->2), P(0->2) fitted as frequencies over the fit
  pushes, no physics).
- Selection on the fit episodes only (LOO over 0, 2, 4, 6, 8, 10). Then ONE evaluation on held-out 1, 3, 5, 9, 11
  (their fourth use), reported whichever way it goes; stress ep7 separately. Replaying the real motions, K = 256 samples:
  1. calibration: per-push Brier score of P(seated by the end of push j) on the held-out pushes LOWER than the
     baseline's, and held-out log-likelihood per push higher than the baseline's (both reported with the numbers);
  2. seat push inside the 80 % predictive interval of the seat-push index (mass beyond the last real push counts as
     "later") on >= 4/5;
  3. ends seated: P(seated by the end of the replay) >= 0.5 on >= 4/5;
  4. not too easy: P(seated before the real first partial, or before seat - 50 frames without one) <= 0.5 on >= 4/5;
  5. order: P(partly in before seated) > 0.5 wherever the real plug was partly in first;
  6. force: Fz RMSE <= 30 % of the real peak on 5/5.
  PASS = 1 and 6 and >= 4/5 on each of 2-5. Also reported: reliability table (predicted vs observed seat per push,
  pooled fit LOO + held-out), the distribution of pushes-to-seat vs real.
- Caveat stated up front: the demos stop once seated, so later pushes are censored; and every demo succeeds, so
  failures are only testable on the M0 real rollouts.

### 2026-11-10, M1-S structure selection (LOO on the fit episodes only; held-out untouched)
`stochastic_snap.py loo <structure>`, out/stochastic_snap_loo_<structure>.json; baseline = constant per-push hazard
(Brier 0.207, log-lik -0.894 / push).
| structure | Brier | log-lik / push | in 80 % | ends seated | not too easy | order | force |
|---|---|---|---|---|---|---|---|
| lip (reversible lip, thresholds redrawn per push, ML via particle filter) | 0.275 | -1.717 | 2/6 | 3/6 | 4/6 | 4/4 | 6/6 |
| h1 (per-push hazard: state + peak force) | **0.178** | **-0.862** | 6/6 | 5/6 | 4/6 | 0/4 | 6/6 |
| h2 (h1 + TCP offset from the hole when partly in) | 0.202 | -0.995 | 5/6 | 5/6 | 4/6 | 0/4 | 6/6 |
- lip: the ML fit again drives sigma to its floor (0.05-0.11) and p_pop -> 1: an overconfident, wrong model, worse
  than the baseline. The lever structure does not express what the push-level data show: out -> partly in happens on
  strong pushes (peak 64-97 N vs 44 N mean for no change), near the centre; partly in -> seated on the next pushes,
  15-19 mm off-centre (the user's opposite-side push), at moderate force.
- h2: the offset as a magnitude does not help (the side relative to the inserted part is not observed in the labels).
- Selected: h1 (the only structure better than the baseline on the primary criterion). Known weakness: order 0/4 on
  LOO (it seats directly from "out" in about half its samples; reality: partly in first in 4/6), so criterion 5 is
  expected to fail on held-out too. Next: the ONE held-out evaluation of h1.

### 2026-11-10, M1-S held-out verdict (h1, ONE evaluation; fourth use of the held-out set): FAIL (2 of 6 criteria)
`stochastic_snap.py final h1`, out/stochastic_snap_final.json. Fitted: a0 0.71, b0 2.14 (per 10 N), q -0.64
(P(direct to seated | advance) 0.35), a1 1.86, b1 1.24; force k 5.8 N/mm, z_c 90.4 mm.
1. calibration PASS: Brier 0.091 vs baseline 0.154; log-lik -0.524 vs -0.743 per push (fit: 0.130 vs 0.193).
2. seat push inside the 80 % interval PASS 5/5.
3. ends seated FAIL 2/5 (P = 0.62, 0.12, 0.68, 0.43, 0.49: two just under 0.5, ep3 0.12 -- its pushes are weak).
4. not too easy PASS 5/5.  5. order FAIL 3/5 (as expected from LOO: direct out -> seated too often).  6. force PASS 5/5.
Stress ep7: calibrated (Brier 0.20 vs 0.28) but too easy (P 0.70 before the real first partial).
Reading: a per-push hazard on (state, peak force) is a clearly better-calibrated description of seating than the
no-physics baseline on unseen demos, but it is somewhat too hard at the end of a sequence and seats directly from
"out" too often. No further structure is scored on these held-out episodes.

### 2026-11-12, M1-L: push LOCATION in the hazard, PRE-REGISTRATION (written BEFORE any fit)
Motivation: the real policy evaluations (2026-11-10/12, 31 labelled rollouts, 0 seated) repeatedly leave the plug
partly in and keep pushing the same spot at 30-75 N without seating; h1 gives such pushes P(seat) ~0.87 each, so a
twin with h1 would be far too easy for these policies. The demos cannot show it (the operator always switched sides).
- Structure h3 = h1 + c1 * (dist - 15) / 5 in the partly-in -> seated logit, where dist (mm) = the xy distance between
  this push's TCP position (at its model-force peak) and that of the push that made the plug partly in. No hole
  position is needed (the station's hole estimate is off by 3-18 mm vs the registered one, so offsets from the hole are
  unusable on the eval rollouts).
- Data: (a) the 6 fit demos (push-level outcomes from the seat labels, as M1-S); (b) the labelled real policy
  rollouts in datasets/eval_plugs/* and eval_plugs_big_round_black_2026-11-10 (labels from rollout_labels.jsonl;
  unlabelled episodes excluded). For (b) only the final label is known (n = still out, p = partly in, s = seated);
  its likelihood is computed exactly by a forward pass over the pushes, summing over which push made the plug partly in.
  Pushes, force model (k, z_c) and prior exactly as M1-S. The held-out demos are NOT used (already used 4 times).
- Evaluation: 5-fold cross-validation over the rollouts (folds fixed by rollout order, seed 0), each fold fitted on
  the 6 fit demos + the other rollouts; the score is the held-out rollouts' final-label log-likelihood. Compared:
  h1 (same data) vs h3. Also reported: h1 fitted on the demos only, scored on all rollouts (how well a demo-only twin
  predicts policy outcomes).
- Decision: h3 replaces h1 in the twin if (1) its CV log-lik per rollout beats h1's, and (2) its fitted c1 > 0 (pushing
  elsewhere helps) in at least 4 of 5 folds. Otherwise h1 stays, refitted on demos + rollouts, and this is reported.

### 2026-11-12, M1-L verdict: h3 ADOPTED (both pre-registered conditions met)
`push_location.py`, out/push_location.json. 31 labelled policy rollouts (17 not in, 14 partly in, 0 seated; 3.3
pushes per rollout by the M1-S push definition: continuous pressing is one push) + the 6 fit demos.
- 5-fold CV log-lik per held-out rollout: h1 -0.959, **h3 -0.854**; c1 > 0 in 5/5 folds (1.86-2.06 per 5 mm).
- Fitted on all (h3): a0 -1.04, b0 0.50, q -2.08, a1 1.87, b1 0.78, c1 2.09. At 60 N, partly in -> seated:
  same spot (dist 0) P ~ 0.01, dist 15 mm 0.87, 30 mm ~ 1.0. Out -> advance at 60 N: 0.26 (harder than the demo-only
  fit: the policies' weak pushes rarely get the plug in), direct to seated 0.11 of that (fixes M1-S's "order" failure).
- The demos alone are far too optimistic about the policies: h1 fitted on the demos predicts 54 % of the rollouts end
  seated (observed 0 %), log-lik -2.91 per rollout.
- Not a criterion, reported: neither model beats predicting the label frequencies (-0.69 per rollout, in-sample), so
  rollout OUTCOMES are still poorly predicted from (force, location) of the pushes alone.
Twin: mj_physics.HazardSnap uses h3 (the partly-in push's TCP xy is remembered; dist from it at each later push).
Sim demos regenerated with it (out/sim_demos_h3, 300 episodes, expert pushes OPPOSITE_MM = 16 mm from the plug
centre opposite the side that went in; depth capped on the model force at 95 N): 267/299 seat.
