"""Hold-vote card for the dashboard: verdict banner + one tile per sensor (BGR image, drawn with OpenCV).

Shown in the "Hold vote" view at every grasp (dashboard.hold_vote); made to be readable from a distance at events."""

import cv2
import numpy as np

W, H = 1200, 560
BG = (24, 20, 20)
TILE = (40, 34, 34)
GREEN = (113, 204, 46)
RED = (60, 76, 231)
GREY = (120, 120, 120)
WHITE = (240, 240, 240)
DIM = (165, 160, 160)
FONT = cv2.FONT_HERSHEY_DUPLEX


def _text(img, s, org, scale, color, thick=1, center=False):
    if center:
        (w, _), _ = cv2.getTextSize(s, FONT, scale, thick)
        org = (org[0] - w // 2, org[1])
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def _badge(img, c, r, vote):
    """Filled circle with a check (yes), a cross (no) or a dash (no data)."""
    color = GREY if vote is None else GREEN if vote else RED
    cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
    x, y = c
    t = max(3, r // 6)
    if vote is None:
        cv2.line(img, (x - r // 2, y), (x + r // 2, y), WHITE, t, cv2.LINE_AA)
    elif vote:
        pts = np.array([(x - r // 2, y), (x - r // 8, y + r // 3), (x + r // 2, y - r // 3)], np.int32)
        cv2.polylines(img, [pts], False, WHITE, t, cv2.LINE_AA)
    else:
        d = r // 3
        cv2.line(img, (x - d, y - d), (x + d, y + d), WHITE, t, cv2.LINE_AA)
        cv2.line(img, (x - d, y + d), (x + d, y - d), WHITE, t, cv2.LINE_AA)


def _gauge(img, x0, y0, w, h, value, threshold, vote):
    """Bar up to 2x the threshold, a marker at the threshold."""
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (60, 52, 52), -1)
    if value is not None:
        frac = float(np.clip(value / (2 * threshold), 0, 1))
        cv2.rectangle(img, (x0, y0), (x0 + int(frac * w), y0 + h), GREEN if vote else RED, -1)
    tx = x0 + w // 2
    cv2.line(img, (tx, y0 - 8), (tx, y0 + h + 8), WHITE, 2, cv2.LINE_AA)
    _text(img, "threshold", (tx, y0 + h + 30), 0.55, DIM, center=True)


def card(held, votes, taxel_change=None, mic_rms=None, camera_crop=None, taxel_threshold=500, mic_threshold=5500):
    """held: bool or None (still checking); votes: {"camera": bool, "taxels": bool, "mic": bool} (missing = no data)."""
    img = np.full((H, W, 3), BG, np.uint8)
    n_yes, n = sum(bool(v) for v in votes.values()), len(votes)
    if held is None:
        banner, title, sub = (70, 62, 62), "CHECKING THE GRASP...", "camera, touch and sound vote"
    elif held:
        banner, title, sub = GREEN, "PLUG HELD", f"{n_yes} of {n} sensors agree"
    else:
        banner, title, sub = RED, "NO PLUG", f"{n - n_yes} of {n} sensors agree"
    cv2.rectangle(img, (0, 0), (W, 120), banner, -1)
    _text(img, title, (40, 82), 2.0, WHITE, 3)
    _text(img, sub, (W - 40 - cv2.getTextSize(sub, FONT, 0.9, 1)[0][0], 75), 0.9, WHITE, 1)

    tiles = [
        ("WRIST CAMERA", "sees the plug", "camera"),
        ("FINGERTIP TOUCH", "taxels pressed", "taxels"),
        ("FINGERTIP SOUND", "grip makes noise", "mic"),
    ]
    tw, gap, top = (W - 4 * 30) // 3, 30, 145
    for i, (name, what, key) in enumerate(tiles):
        x0 = gap + i * (tw + gap)
        cv2.rectangle(img, (x0, top), (x0 + tw, H - 25), TILE, -1)
        vote = votes.get(key) if held is not None else None
        _text(img, name, (x0 + 22, top + 42), 0.85, WHITE, 1)
        _text(img, what, (x0 + 22, top + 72), 0.6, DIM)
        _badge(img, (x0 + tw - 48, top + 48), 30, vote)
        body = (x0 + 22, top + 105, tw - 44, H - 25 - 22 - (top + 105))
        if key == "camera":
            if camera_crop is not None:
                bx, by, bw, bh = body
                crop = camera_crop
                s = min(bw / crop.shape[1], bh / crop.shape[0])
                crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
                ox, oy = bx + (bw - crop.shape[1]) // 2, by + (bh - crop.shape[0]) // 2
                img[oy : oy + crop.shape[0], ox : ox + crop.shape[1]] = crop
                color = GREY if vote is None else GREEN if vote else RED
                cv2.rectangle(img, (ox - 3, oy - 3), (ox + crop.shape[1] + 2, oy + crop.shape[0] + 2), color, 3)
            else:
                _text(img, "...", (x0 + tw // 2, top + 250), 1.2, DIM, center=True)
        else:
            value, threshold = (taxel_change, taxel_threshold) if key == "taxels" else (mic_rms, mic_threshold)
            bx, by, bw, _ = body
            if value is None and held is not None and key not in votes:
                _text(img, "no data", (x0 + tw // 2, top + 230), 1.0, DIM, center=True)
                continue
            shown = "..." if value is None else f"{value:,.0f}"
            _text(img, shown, (x0 + tw // 2, top + 185), 1.6, WHITE, 2, center=True)
            _gauge(img, bx, top + 230, bw, 36, value, threshold, vote)
    return img
