"""B7: per-plug-state splats of the cell, so the released plug, the hole's collar and the closed hole look like the
real frames (instead of a hand-made dark disk with the hole's back-light leaking past it).

Starting from the empty-cell splat (splat_pruned.pt), fine-tune one copy per state on the FIT episodes' frames of that
state (states from the scene-camera labels -- B uses the instrumentation):
  "on_hole": from the release (+3) until the first push (Fz > 5 N): the plug rests on the hole, not inserted
  "partial": from the labelled partial insertion (+2) until the seat (-1): one side of the lip through
  "seated":  from the seated frame (+3) to the end of the episode (incl. the lift: many views of the seated plug)
Only the gripper is masked out of the loss: the frame's own SAM 3 gripper mask (sam3_masks.py; fingers + jaws) where
SAM 3 found it, together with the finger sprite at the frame's width (twin_b/render), dilated; frames without a valid
SAM 3 mask fall back to the sprite + the jaw box.
Runs in ~/tools/splat_env. Outputs out/splat/state_{on_hole,seated}.pt + val renders.
"""

import json
import sys

import cv2
import numpy as np
import torch
from gsplat import DefaultStrategy

sys.path.insert(0, "plug_twin")
sys.path.insert(0, "plug_twin/twin_b")
import camera  # noqa: E402
import finger_sprites  # noqa: E402
import render  # noqa: E402
import train_splat as ts  # noqa: E402

STATES = [s for s in sys.argv[1:]] or ["on_hole", "seated"]

LABELS = "outputs/plugs/seat_labels/seat_labels.json"
LOCAL_RADIUS_M = 0.06
STEPS = 4000


def state_frames(z, ep, state, labels):
    grip, fz = z["grip"] * 1000, z["wrench"][:, 2]
    release = int(np.argmax(grip > np.median(grip[:40]) + 3))
    if state == "on_hole":
        first_push = release + int(np.argmax(fz[release:] > 5.0))
        return list(range(release + 3, first_push))
    seat = labels[str(ep)]["seated_frame"]
    if state == "partial":
        partial = labels[str(ep)]["partially_in_frame"]
        return [] if partial is None else list(range(partial + 2, seat - 1))
    return list(range(seat + 3, len(fz)))


JAW_BOX = (118, 212, 155)  # x0, x1, y0: the dark jaws beside the fingers at the bottom edge (rigid in the camera)


def finger_mask(width_m, sam3_gripper=None):
    """1 = supervise: everything except the gripper (SAM 3 mask of this frame if valid, else the jaw area, + the
    finger sprite at this width), dilated."""
    sprite = render._finger_sprite(float(width_m) * 1000)
    m = (sprite[..., 3] > 0).astype(np.uint8)
    if sam3_gripper is not None:
        m |= sam3_gripper.astype(np.uint8)
    else:
        x0, x1, y0 = JAW_BOX
        m[y0:, x0:x1] = 1
    m = cv2.dilate(m, np.ones((7, 7), np.uint8))
    return (1 - m).astype(np.float32)


def main():
    labels = json.load(open(LABELS))
    dev = "cuda"
    base = torch.load("plug_twin/out/splat/splat_pruned.pt")
    K = torch.tensor(camera.K, dtype=torch.float32, device=dev)
    T_tcp_cam = camera.tcp_T_camera()
    for state in STATES:
        imgs, vms, masks, val = [], [], [], []
        for ep in ts.FIT:
            z = np.load(f"{ts.CACHE}/ep{ep}.npz")
            gm, valid = finger_sprites.gripper_masks(ep)
            for f in state_frames(z, ep, state, labels):
                imgs.append(z["wrist"][f].astype(np.float32) / 255)
                vms.append(np.linalg.inv(camera.base_T_tcp(z["pose"][f].astype(float)) @ T_tcp_cam))
                masks.append(finger_mask(z["grip"][f], gm[f] if valid[f] else None))
                val.append(f % 10 == 5)
        imgs, vms, masks, val = map(np.stack, (imgs, vms, masks, val))
        params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.clone().to(dev)) for k, v in base.items()})
        hole_t = torch.tensor(
            json.load(open("plug_twin/out/hole_triangulated.json"))["hole_centre"], dtype=torch.float32, device=dev
        )
        lrs = {"means": 5e-5, "scales": 3e-3, "quats": 1e-3, "opacities": 3e-2, "colors": 2.5e-3}
        opts = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
        strategy = DefaultStrategy(
            refine_start_iter=200, refine_stop_iter=int(STEPS * 0.7), reset_every=10**9, verbose=False
        )
        strategy.check_sanity(params, opts)
        st = strategy.initialize_state(scene_scale=0.3)
        I, V, M = (torch.tensor(a, device=dev) for a in (imgs, vms.astype(np.float32), masks))
        train = np.flatnonzero(~val)
        rng = np.random.default_rng(0)
        for step in range(STEPS):
            i = int(rng.choice(train))
            image, alpha, info = ts.render(params, V[i], K)
            strategy.step_pre_backward(params, opts, st, step, info)
            m = M[i][..., None]
            l1 = (torch.abs(image - I[i]) * m).sum() / (m.sum() * 3)
            loss = 0.8 * l1 + 0.2 * (
                1 - ts.ssim((image * m).permute(2, 0, 1)[None], (I[i] * m).permute(2, 0, 1)[None])
            )
            loss.backward()
            # mostly-local fine-tuning: a plug state changes the geometry only near the hole. Gaussians farther than
            # LOCAL_RADIUS_M keep their position and are not densified (densification there made speckle floaters),
            # but may still adapt colour / opacity / scale (fully freezing them also froze the empty cell's own flaws,
            # e.g. the shadow smudge in the lifted views: val error 9-16 instead of 5-8)
            far = torch.linalg.norm(params["means"] - hole_t, dim=1) >= LOCAL_RADIUS_M
            if params["means"].grad is not None:
                params["means"].grad[far] = 0.0  # far Gaussians do not move (colour / opacity / scale still adapt)
            if info.get("means2d") is not None and info["means2d"].grad is not None:
                info["means2d"].grad[..., far, :] = 0.0  # ... and are never split / cloned: no new floaters there
            strategy.step_post_backward(params, opts, st, step, info)
            for o in opts.values():
                o.step()
                o.zero_grad(set_to_none=True)
        errs, tiles = [], []
        with torch.no_grad():
            for n, i in enumerate(np.flatnonzero(val)):
                img = ts.render(params, V[i], K)[0].clamp(0, 1).cpu().numpy()
                m = masks[i][..., None]
                errs.append(float((np.abs(img - imgs[i]) * m).sum() / (m.sum() * 3) * 255))
                if n % 9 == 0 and len(tiles) < 4:
                    tiles.append(np.hstack([imgs[i], img]))
        cv2.imwrite(
            f"plug_twin/out/splat/state_{state}_val.png",
            cv2.cvtColor((np.vstack(tiles) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
        )
        torch.save({k: v.detach().cpu() for k, v in params.items()}, f"plug_twin/out/splat/state_{state}.pt")
        print(
            state,
            "frames",
            len(imgs),
            "val err",
            round(float(np.mean(errs)), 2),
            "gaussians",
            len(params["means"]),
            flush=True,
        )


if __name__ == "__main__":
    main()
