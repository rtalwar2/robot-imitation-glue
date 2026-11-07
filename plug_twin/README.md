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
