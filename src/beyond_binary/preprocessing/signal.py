import numpy as np
import noisereduce as nr
import pyloudnorm as pyln
import torch
from pyannote.audio import Pipeline
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 16000
TARGET_LOUDNESS = -23.0


def high_pass(audio, sr, cutoff, order):
    sos = butter(order, cutoff, "hp", fs=sr, output="sos")
    return sosfilt(sos, audio)


def denoise(audio, sr, prop_decrease):
    return nr.reduce_noise(y=audio, sr=sr, prop_decrease=prop_decrease)


def normalise_loudness(audio, sr, target=TARGET_LOUDNESS):
    meter = pyln.Meter(sr)
    return pyln.normalize.loudness(audio, meter.integrated_loudness(audio), target).astype(np.float32)


def load_diarization(token):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token).to(device)


def configure_diarization(pipeline, min_duration_off, threshold, min_cluster_size):
    pipeline.instantiate({
        "segmentation": {"min_duration_off": min_duration_off},
        "clustering": {"method": "centroid", "threshold": threshold, "min_cluster_size": min_cluster_size},
    })


def diarize(pipeline, audio, sr, num_speakers=None):
    wav = torch.from_numpy(audio).float()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    inputs = {"waveform": wav.to(pipeline.device), "sample_rate": sr}
    if num_speakers and num_speakers > 0:
        return pipeline(inputs, num_speakers=num_speakers)
    return pipeline(inputs)


def assign_roles(hypothesis, method):
    stats = {}
    for label in hypothesis.labels():
        timeline = hypothesis.label_timeline(label)
        if method == "composite":
            stats[label] = timeline.duration() * len(timeline)
        elif method == "turns":
            stats[label] = len(timeline)
        elif method == "duration":
            stats[label] = timeline.duration()
    ranked = sorted(stats.items(), key=lambda x: x[1], reverse=True)
    mapping = {}
    if len(ranked) > 0:
        mapping[ranked[0][0]] = "proband"
    if len(ranked) > 1:
        mapping[ranked[1][0]] = "interviewer"
    return hypothesis.rename_labels(mapping)


def prosody_stream(audio, sr, hypothesis):
    mask = np.zeros_like(audio)
    for segment, _, label in hypothesis.itertracks(yield_label=True):
        if label == "proband":
            mask[int(segment.start * sr):int(segment.end * sr)] = 1.0
    return audio * mask


def concatenated_stream(audio, sr, hypothesis, fade_ms=10):
    if audio is None or len(audio) == 0:
        return None
    audio = np.asarray(audio)
    n = audio.shape[0]
    segments = []
    for segment, _, label in hypothesis.itertracks(yield_label=True):
        if label != "proband":
            continue
        start = max(0, min(int(round(segment.start * sr)), n))
        end = max(0, min(int(round(segment.end * sr)), n))
        if end > start:
            segments.append(audio[start:end].astype(np.float32, copy=False))
    if not segments:
        return None
    fade = int(round(fade_ms * sr / 1000.0))
    if fade <= 0:
        return np.concatenate(segments, axis=0)
    out = segments[0].copy()
    for nxt in segments[1:]:
        f = min(fade, len(out), len(nxt))
        if f <= 0:
            out = np.concatenate([out, nxt], axis=0)
            continue
        fade_out = np.linspace(1.0, 0.0, f, dtype=np.float32)
        fade_in = np.linspace(0.0, 1.0, f, dtype=np.float32)
        out = np.concatenate([out[:-f], out[-f:] * fade_out + nxt[:f] * fade_in, nxt[f:]], axis=0)
    return out
