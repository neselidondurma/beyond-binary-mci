import argparse
from pathlib import Path

import librosa
import soundfile as sf

from beyond_binary.preprocessing.signal import (
    SAMPLE_RATE, assign_roles, concatenated_stream, configure_diarization, denoise, diarize, high_pass,
    load_diarization, normalise_loudness, prosody_stream,
)
from beyond_binary.utils import hf_token, load_yaml, shard


def first(conf, section, key, default):
    value = conf.get(section, {}).get(key, default)
    return value[0] if isinstance(value, list) else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    conf = load_yaml(args.config)
    p = {
        "hp_cutoff": first(conf, "accoustic_prep", "hp_cutoff", 0),
        "order": first(conf, "accoustic_prep", "order", 4),
        "prop_decrease": first(conf, "denoising", "prop_decrease", 0.0),
        "min_duration_off": first(conf, "diarization", "min_duration_off", 0.0),
        "threshold": first(conf, "diarization", "threshold", 0.7),
        "min_cluster_size": first(conf, "diarization", "min_cluster_size", 12),
        "num_speakers": first(conf, "diarization", "num_speakers", None),
        "heuristic": first(conf, "diarization", "heuristics", "duration"),
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    task_id, num_tasks = shard()
    wav_files = sorted(Path(args.input_dir).glob("*.wav"))[task_id::num_tasks]
    print(f"Shard {task_id}/{num_tasks}: {len(wav_files)} files, config {p}")

    pipeline = load_diarization(hf_token())
    configure_diarization(pipeline, p["min_duration_off"], p["threshold"], p["min_cluster_size"])
    for wav in wav_files:
        prosody_path, concat_path = out / f"{wav.stem}_prosody.wav", out / f"{wav.stem}_concat.wav"
        if prosody_path.exists() and concat_path.exists():
            continue
        try:
            y, sr = librosa.load(wav, sr=SAMPLE_RATE)
            y = high_pass(y, sr, p["hp_cutoff"], p["order"])
            y = denoise(y, sr, p["prop_decrease"])
            y = normalise_loudness(y, sr)
            hyp = assign_roles(diarize(pipeline, y, sr, num_speakers=p["num_speakers"]), p["heuristic"])
        except Exception as e:
            print(f"Failed {wav.name}: {e}")
            continue
        sf.write(prosody_path, prosody_stream(y, sr, hyp), sr)
        concat = concatenated_stream(y, sr, hyp)
        if concat is not None:
            sf.write(concat_path, concat, sr)


if __name__ == "__main__":
    main()
