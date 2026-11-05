"""Non-blocking readers for the SensorCommDDS streams (~/SensorCommDDS/run_sensors.sh): the microphone's Kaldi
spectrogram and the plug puck's time-of-flight sensors.

Needs cyclonedds and the sensor_comm_dds package (`uv pip install --no-deps -e <path to SensorCommDDS>`), imported
lazily so this module can be imported without them. The DDS readers *take* samples: create one reader per topic per
process and read it from one place only (the recording loop), or samples get split between readers.
"""

import time

import numpy as np

# The spectrogram as stored in the bottle experiment (robot-imitation-glue bottle branch, hardware/ipc_mic.py):
# the raw Kaldi fbank (time x 128 mel, from the publisher in SensorCommDDS) rescaled to (fbank + 20) / 60 and
# repeated over 3 channels, recorded as an image (video). Its preparation renames it to
# observation.audio.spectogram_values and computes audio_norm_mean/std on these values; keep it identical so the
# bottle audio pipeline and the diffusion_audio policy apply to plug data unchanged.
SPECTROGRAM_TOPIC = "KaldiSpectrogram"
SPECTROGRAM_MIN, SPECTROGRAM_MAX = -20.0, 40.0
TOF_TOPIC = "TofPuck"
# the puck's three VL53L7CX boards by 7-bit I2C address; observations stack them in this order
TOF_SENSOR_ADDRESSES = (0x46, 0x4C, 0x7C)
TOF_ZONES = 64


def spectrogram_to_stored(fbank):
    """Raw Kaldi fbank (time, mel) -> the stored 3-channel float image (time, mel, 3) in bottle normalisation."""
    normalized = (np.asarray(fbank, dtype=np.float32) - SPECTROGRAM_MIN) / (SPECTROGRAM_MAX - SPECTROGRAM_MIN)
    return np.repeat(normalized[:, :, None], 3, axis=2)


def spectrogram_to_rgb(fbank):
    """A viridis RGB image (mel, time, 3) uint8 of the raw fbank, for viewing only."""
    from matplotlib import colormaps

    normalized = (np.asarray(fbank, dtype=np.float32) - SPECTROGRAM_MIN) / (SPECTROGRAM_MAX - SPECTROGRAM_MIN)
    colored = colormaps["viridis"](np.clip(normalized.T[::-1], 0.0, 1.0))
    return (colored[..., :3] * 255).astype(np.uint8)


def _reader(topic_name, data_type, depth):
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic

    participant = DomainParticipant()
    topic = Topic(participant, topic_name, data_type)
    qos = Qos(Policy.History.KeepLast(depth), Policy.Reliability.BestEffort)
    return participant, DataReader(participant, topic, qos)


class SpectrogramSubscriber:
    """Latest spectrogram from the SensorCommDDS publisher (topic KaldiSpectrogram)."""

    def __init__(self, topic_name=SPECTROGRAM_TOPIC):
        from sensor_comm_dds.communication.data_classes.sequence import Sequence

        self._participant, self._reader = _reader(topic_name, Sequence, depth=1)
        self.fbank = None  # (time, mel) float32, the raw Kaldi fbank
        self.received_at = None  # time.monotonic() of the latest sample

    def poll(self):
        """Take any new sample; returns True if there was one."""
        samples = self._reader.take()
        if not samples:
            return False
        values = samples[-1].values
        n_rows, n_cols = int(values[0]), int(values[1])
        self.fbank = np.asarray(values[2:], dtype=np.float32).reshape(n_rows, n_cols)
        self.received_at = time.monotonic()
        return True

    def age_s(self):
        return np.inf if self.received_at is None else time.monotonic() - self.received_at


class TofPuckSubscriber:
    """Latest 8x8 frame of each of the plug puck's three ToF sensors (topic TofPuck, one sample per sensor frame)."""

    def __init__(self, topic_name=TOF_TOPIC):
        from sensor_comm_dds.communication.data_classes.tof_zones import TofZones

        # one topic for all three sensors (not keyed): keep enough samples that none is overwritten between polls
        self._participant, self._reader = _reader(topic_name, TofZones, depth=64)
        self.frames = {}  # sensor address -> (distance_mm, target_status, nb_target), each (64,)
        self.received_at = {}

    def poll(self):
        samples = self._reader.take()
        now = time.monotonic()
        for sample in samples:
            self.frames[int(sample.sensor_addr)] = (
                np.asarray(sample.distance_mm, dtype=np.float32),
                np.asarray(sample.target_status, dtype=np.float32),
                np.asarray(sample.nb_target, dtype=np.float32),
            )
            self.received_at[int(sample.sensor_addr)] = now
        return bool(samples)

    def ages_s(self):
        now = time.monotonic()
        return np.array([now - self.received_at.get(a, -np.inf) for a in TOF_SENSOR_ADDRESSES], dtype=np.float32)

    def complete(self):
        return all(a in self.frames for a in TOF_SENSOR_ADDRESSES)


def tof_observation(frames, ages_s):
    """The puck's latest frames as flat vectors, sensors in TOF_SENSOR_ADDRESSES order (missing sensor: NaN)."""
    missing = np.full(TOF_ZONES, np.nan, dtype=np.float32)
    parts = [frames.get(a, (missing, missing, missing)) for a in TOF_SENSOR_ADDRESSES]
    return {
        "tof_distance_mm": np.concatenate([p[0] for p in parts]),
        "tof_target_status": np.concatenate([p[1] for p in parts]),
        "tof_nb_target": np.concatenate([p[2] for p in parts]),
        "tof_age_s": np.minimum(np.asarray(ages_s, dtype=np.float32), np.float32(1e3)),
    }


def wait_for_first(subscriber, ready, timeout_s, what):
    """Poll until ready() or raise with a hint to start run_sensors.sh."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        subscriber.poll()
        if ready():
            return
        time.sleep(0.05)
    raise RuntimeError(
        f"no {what} from SensorCommDDS within {timeout_s:.0f} s: is ~/SensorCommDDS/run_sensors.sh running?"
    )


if __name__ == "__main__":
    # live check, read-only: python -m robot_imitation_glue.hardware.sensor_comm_dds  (with run_sensors.sh running)
    spectrogram, tof = SpectrogramSubscriber(), TofPuckSubscriber()
    print("listening to KaldiSpectrogram and TofPuck for 10 s ...")
    n_spectrogram = n_tof = 0
    end = time.monotonic() + 10.0
    while time.monotonic() < end:
        n_spectrogram += spectrogram.poll()
        n_tof += tof.poll()
        time.sleep(0.05)
    if spectrogram.fbank is None:
        print("spectrogram: NOTHING received")
    else:
        fbank = spectrogram.fbank
        print(
            f"spectrogram: {n_spectrogram} updates, {fbank.shape} (time x mel), {fbank.min():.1f} .. {fbank.max():.1f}"
        )
    seen = [hex(a) for a in TOF_SENSOR_ADDRESSES if a in tof.frames]
    print(f"ToF puck: {n_tof} polls with data, sensors {seen or 'NONE'}, ages {np.round(tof.ages_s(), 2).tolist()} s")
