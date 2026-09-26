import argparse
import random
from pathlib import Path

import librosa
import numpy as np
import opensmile
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, HubertModel, Wav2Vec2Model

from beyond_binary.utils import hf_token, load_yaml, shard


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class FeatureExtractor:
    def __init__(self, cfg, token=None):
        self.cfg = cfg
        self.sr = cfg["sample_rate"]
        self.device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
        self.smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
        self.ssl = {}
        for name, cls in [("wav2vec2", Wav2Vec2Model), ("hubert", HubertModel)]:
            model_id = cfg["models"][name]
            processor = AutoFeatureExtractor.from_pretrained(model_id, token=token)
            model = cls.from_pretrained(model_id, token=token).to(self.device).eval()
            self.ssl[name] = (processor, model)

    def egemaps(self, prosody_audio, concat_audio):
        df_p = self.smile.process_signal(prosody_audio, self.sr)
        df_v = self.smile.process_signal(concat_audio, self.sr)
        p_cols = [c for c in df_p.columns if any(k in c for k in self.cfg["egemaps"]["prosody_keywords"])]
        v_cols = [c for c in df_v.columns if any(k in c for k in self.cfg["egemaps"]["voice_quality_keywords"])]
        prosody = df_p[p_cols].reset_index(drop=True).add_prefix("prosody_")
        quality = df_v[v_cols].reset_index(drop=True).add_prefix("vq_")
        return prosody, quality, pd.concat([prosody, quality], axis=1)

    def embedding(self, name, audio):
        processor, model = self.ssl[name]
        inputs = processor(audio, sampling_rate=self.sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            pooled = torch.mean(model(**inputs).last_hidden_state, dim=1)
        return pd.DataFrame(pooled.cpu().numpy().reshape(1, -1)).rename(columns=str)

    def process(self, file_id, prosody_file, concat_file, out_dir):
        targets = {n: out_dir / f"{file_id}__{n}.parquet" for n in ["egemaps_prosody", "egemaps_voice_quality", "egemaps_all", "wav2vec2", "hubert"]}
        if all(p.exists() for p in targets.values()):
            return
        prosody_audio, _ = librosa.load(prosody_file, sr=self.sr)
        concat_audio, _ = librosa.load(concat_file, sr=self.sr)
        prosody, quality, combined = self.egemaps(prosody_audio, concat_audio)
        tables = {"egemaps_prosody": prosody, "egemaps_voice_quality": quality, "egemaps_all": combined}
        for name in self.ssl:
            tables[name] = self.embedding(name, prosody_audio)
        for name, table in tables.items():
            table.insert(0, "file_id", file_id)
            table.to_parquet(targets[name])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg.get("seed", 42))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    task_id, num_tasks = shard()
    files = sorted(Path(args.input_dir).glob("*_prosody.wav"))[task_id::num_tasks]
    print(f"Shard {task_id}/{num_tasks}: {len(files)} recordings")
    extractor = FeatureExtractor(cfg, hf_token())
    for prosody_file in files:
        file_id = prosody_file.name.replace("_prosody.wav", "")
        concat_file = prosody_file.parent / f"{file_id}_concat.wav"
        if not concat_file.exists():
            print(f"Missing concatenated stream for {file_id}")
            continue
        try:
            extractor.process(file_id, prosody_file, concat_file, out)
        except Exception as e:
            print(f"Failed {file_id}: {e}")


if __name__ == "__main__":
    main()
