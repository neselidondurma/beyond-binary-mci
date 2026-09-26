import argparse
import itertools
import math
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import tgt
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationCoverage, DiarizationErrorRate, DiarizationPurity, JaccardErrorRate

from beyond_binary.preprocessing.signal import (
    SAMPLE_RATE, assign_roles, configure_diarization, denoise, diarize, high_pass, load_diarization, normalise_loudness,
)
from beyond_binary.utils import hf_token, load_yaml, shard

COLLAR = 0.25
KEYS = ["hp_cutoff", "prop_decrease", "min_duration_off", "clustering_threshold", "min_cluster_size", "num_speakers", "order"]


def parameter_grid(conf):
    values = [
        conf["accoustic_prep"].get("hp_cutoff", [0]),
        conf["denoising"].get("prop_decrease", [0.0]),
        conf["diarization"].get("min_duration_off", [0.0]),
        conf["diarization"].get("threshold", [0.7]),
        conf["diarization"].get("min_cluster_size", [12]),
        conf["diarization"].get("num_speakers", [None]),
        conf["accoustic_prep"].get("order", [4]),
    ]
    values = [v if isinstance(v, list) else [v] for v in values]
    return [dict(zip(KEYS, p)) for p in itertools.product(*values)]


def matching_textgrid(wav_path, tg_dir):
    parts = Path(wav_path).name.split("_")
    if len(parts) < 4:
        return None
    date, pid, test = parts[0], parts[1], parts[3]
    for tg in Path(tg_dir).glob("*.TextGrid"):
        if date in tg.name and pid in tg.name and test in tg.name:
            return tg
    return None


def load_reference(tg_path, uri):
    tg = tgt.io.read_textgrid(str(tg_path))
    tier = next((tg.get_tier_by_name(n) for n in tg.get_tier_names() if "MASTER_REF" in n), None)
    if not tier:
        return None, None, None
    ref = Annotation(uri=uri)
    gaps, silences = [], []
    for interval in tier.intervals:
        label = interval.text.strip().lower()
        start, end = interval.start_time, interval.end_time
        if end <= start:
            continue
        if "gap" in label:
            gaps.append(Segment(start, end))
        elif any(x in label for x in ["silence", "stille"]):
            silences.append(Segment(start, end))
        elif any(x in label for x in ["proband", "rhinozeros", "schlange"]):
            ref[Segment(start, end)] = "proband"
        elif any(x in label for x in ["interviewer", "untersucher"]):
            ref[Segment(start, end)] = "interviewer"
        elif "beide" in label:
            ref[Segment(start, end), 0] = "proband"
            ref[Segment(start, end), 1] = "interviewer"
    full = Timeline([Segment(0, tg.end_time)])
    uem_strict = full.extrude(Timeline(gaps).support())
    uem_clinical = full.extrude(Timeline(gaps + silences).support())
    return ref, uem_strict, uem_clinical


def metric_set():
    return {
        "der": DiarizationErrorRate(collar=COLLAR, skip_overlap=False),
        "jer": JaccardErrorRate(collar=COLLAR),
        "pur": DiarizationPurity(collar=COLLAR),
        "cov": DiarizationCoverage(collar=COLLAR),
    }


def evaluate(metrics, ref, hyp, uem, suffix):
    comp = metrics["der"].compute_components(ref, hyp, uem=uem)
    total = comp["total"]
    return {
        f"DER_{suffix}": float(metrics["der"](ref, hyp, uem=uem)),
        f"Miss_{suffix}": comp["missed detection"] / total if total > 0 else 0,
        f"FA_{suffix}": comp["false alarm"] / total if total > 0 else 0,
        f"Conf_{suffix}": comp["confusion"] / total if total > 0 else 0,
        f"JER_{suffix}": float(metrics["jer"](ref, hyp, uem=uem)),
        f"PUR_{suffix}": float(metrics["pur"](ref, hyp, uem=uem)),
        f"COV_{suffix}": float(metrics["cov"](ref, hyp, uem=uem)),
    }


def preprocess(path, p):
    y, sr = librosa.load(path, sr=SAMPLE_RATE)
    if p["hp_cutoff"] > 0:
        y = high_pass(np.asarray(y, dtype=np.float32), sr, p["hp_cutoff"], p["order"]).astype(np.float32)
    y = denoise(y, sr, p["prop_decrease"])
    return normalise_loudness(y, sr), sr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav-dir", required=True)
    parser.add_argument("--textgrid-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    conf = load_yaml(args.config)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid = parameter_grid(conf)
    task_id, num_tasks = shard()
    chunk = math.ceil(len(grid) / num_tasks)
    grid = grid[task_id * chunk:(task_id + 1) * chunk]
    heuristics = conf["diarization"].get("heuristics", ["duration"])
    wav_files = sorted(Path(args.wav_dir).glob("*.wav"))
    print(f"Shard {task_id}/{num_tasks}: {len(grid)} configurations, {len(wav_files)} files")

    pipeline = load_diarization(hf_token())
    rows = []
    for p in grid:
        configure_diarization(pipeline, p["min_duration_off"], p["clustering_threshold"], p["min_cluster_size"])
        metrics = {h: {"strict": metric_set(), "clinical": metric_set()} for h in heuristics}
        for wav in wav_files:
            tg = matching_textgrid(wav, args.textgrid_dir)
            if not tg:
                continue
            ref, uem_strict, uem_clinical = load_reference(tg, wav.stem)
            if not ref:
                continue
            try:
                y, sr = preprocess(wav, p)
                raw = diarize(pipeline, y, sr, num_speakers=p["num_speakers"])
            except Exception as e:
                print(f"Failed {wav.name}: {e}")
                continue
            raw.uri = wav.stem
            for h in heuristics:
                hyp = assign_roles(raw, h)
                hyp.uri = wav.stem
                rows.append({
                    **p, "wav_id": wav.stem, "heuristic": h,
                    **evaluate(metrics[h]["strict"], ref, hyp, uem_strict, "strict"),
                    **evaluate(metrics[h]["clinical"], ref, hyp, uem_clinical, "clinical"),
                })
    pd.DataFrame(rows).to_csv(out / f"grid_search_results_task{task_id}.csv", index=False)


if __name__ == "__main__":
    main()
