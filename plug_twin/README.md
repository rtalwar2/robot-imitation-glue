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
