"""
Put the scene camera back where it was during a recording: the live scene camera with a frame of a recorded
dataset's scene camera blended on top. Move the camera until the two images line up.

Only an operator at the station runs this (it opens the scene RealSense). Stop anything else that uses the scene
camera first (collect_plug_demos, eval_plug_policy).

    python -m robot_imitation_glue.ur5station.plugs.align_scene_camera
    python -m robot_imitation_glue.ur5station.plugs.align_scene_camera --dataset datasets/<name> --episode 3

The reference is the first frame of an episode (--frame to pick another) of DATASET, by default the training set
of the plug policies. Its scene image is the recorded SCENE_IMAGE_SIZE frame (320x180), upscaled to the window.

Keys (window focused):
    + / -   more / less of the recording (alpha)
    d       overlay / difference view (|live - recording|: aligned = dark, edges that do not match light up)
    n / p   next / previous episode as the reference
    q, Esc  quit
The title bar shows the mean absolute difference (0-255): lower is better aligned; compare it while moving.
"""

import argparse

import cv2
import numpy as np

from robot_imitation_glue.ur5station.plugs import collect_plug_demos as demos

DATASET = "datasets/plugs_light_umi_rel"  # the plug policies' training set
EPISODE = 0
FRAME = 0  # frame index within the episode (0: the start of the teleop takeover, the arm hovering)
ALPHA = 0.5  # weight of the recording in the overlay
ALPHA_STEP = 0.1
DISPLAY_SIZE = (960, 540)  # (width, height)
WINDOW = "scene camera alignment (live + recording)"


def scene_key(features):
    """The scene camera key of a raw (collect_plug_demos) or prepared (observation.images.*) dataset."""
    for key in ("scene_image", "observation.images.scene_image"):
        if key in features:
            return key
    raise KeyError(f"no scene camera in this dataset (features: {sorted(features)})")


def to_hwc_uint8(image):
    """A dataset image (CHW float 0..1 tensor or array) as HWC uint8 RGB."""
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if image.dtype != np.uint8:
        image = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    return image


def compose(live_rgb, reference_rgb, alpha, difference=False, size=DISPLAY_SIZE):
    """(display BGR image, mean absolute difference) of the live frame and the reference, both resized to `size`."""
    live = cv2.resize(live_rgb, size, interpolation=cv2.INTER_AREA)
    reference = cv2.resize(reference_rgb, size, interpolation=cv2.INTER_LINEAR)
    diff = cv2.absdiff(live, reference)
    score = float(diff.mean())
    shown = diff if difference else cv2.addWeighted(reference, alpha, live, 1.0 - alpha, 0.0)
    return cv2.cvtColor(shown, cv2.COLOR_RGB2BGR), score


class Reference:
    """Scene frames of a recorded dataset, by episode."""

    def __init__(self, root, frame):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.dataset = LeRobotDataset(repo_id="local", root=root)
        self.key = scene_key(self.dataset.features)
        self.frame = frame
        self.n_episodes = self.dataset.meta.total_episodes

    def image(self, episode):
        episode_meta = self.dataset.meta.episodes[episode]
        start, end = episode_meta["dataset_from_index"], episode_meta["dataset_to_index"]
        index = min(start + self.frame, end - 1)
        return to_hwc_uint8(self.dataset[index][self.key])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--episode", type=int, default=EPISODE)
    parser.add_argument("--frame", type=int, default=FRAME)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    args = parser.parse_args()

    reference = Reference(args.dataset, args.frame)
    episode = args.episode % reference.n_episodes
    reference_rgb = reference.image(episode)
    alpha, difference = args.alpha, False
    print(f"{args.dataset}: {reference.n_episodes} episodes, key {reference.key}; reference episode {episode}")

    camera = demos.create_scene_camera()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, *DISPLAY_SIZE)
    try:
        while True:
            camera.grab_images()
            live_rgb = camera.retrieve_rgb_image_as_int()
            shown, score = compose(live_rgb, reference_rgb, alpha, difference)
            mode = "difference" if difference else f"overlay alpha {alpha:.1f}"
            cv2.setWindowTitle(WINDOW, f"episode {episode}  {mode}  mean |diff| {score:.1f}")
            cv2.putText(
                shown,
                f"ep {episode}  {mode}  diff {score:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("+"), ord("=")):
                alpha = min(1.0, alpha + ALPHA_STEP)
            elif key in (ord("-"), ord("_")):
                alpha = max(0.0, alpha - ALPHA_STEP)
            elif key == ord("d"):
                difference = not difference
            elif key in (ord("n"), ord("p")):
                episode = (episode + (1 if key == ord("n") else -1)) % reference.n_episodes
                reference_rgb = reference.image(episode)
                print(f"reference episode {episode}")
            cv2.imshow(WINDOW, shown)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
