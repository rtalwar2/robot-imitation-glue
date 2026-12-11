"""Rolling spectrogram of a microphone channel: a numpy STFT and a colour map, rendered as JPEG for the kiosk page."""

import cv2
import numpy as np

NFFT, HOP = 1024, 256  # 62.5 columns per second of 16 kHz audio; 8 kHz = the top kept row


def frames(audio, nfft=NFFT, hop=HOP):
    """The sliding windows as a (columns, nfft) view (read-only: callers copy via the Hann multiply)."""
    n = (audio.size - nfft) // hop + 1
    if n <= 0:
        return np.zeros((0, nfft), audio.dtype)
    return np.lib.stride_tricks.as_strided(audio, (n, nfft), (audio.strides[0] * hop, audio.strides[0]))


def power_db(audio):
    """(freq bins x columns) power in dB of a 1-D float window; None while it is shorter than one window."""
    f = frames(audio)
    if f.shape[0] == 0:
        return None
    spec = np.abs(np.fft.rfft(f * np.hanning(NFFT), axis=1)).T.astype(np.float64)
    return 10.0 * np.log10(spec**2 + 1e-9)


def image(db, size=(480, 150), range_db=90.0, max_db=None):
    """dB matrix (bins x columns) -> BGR spectrogram (the top 8 kHz), normalised to a rolling maximum."""
    db = db[: NFFT // 2 + 1]
    cap = float(db.max()) if max_db is None else max_db
    norm = np.clip((db - (cap - range_db)) / range_db, 0.0, 1.0)[::-1]
    return cv2.resize(cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_MAGMA), size)


class Rolling:
    """Max with slow decay (the spectrogram brightness must not flicker with every frame)."""

    def __init__(self, decay=0.5):
        self.value, self.decay = None, decay

    def update(self, sample):
        self.value = sample if self.value is None else max(sample, self.value - self.decay)
        return self.value
