import argparse
from pathlib import Path

import pandas as pd

FEATURE_SETS = ["egemaps_prosody", "egemaps_voice_quality", "egemaps_all", "wav2vec2", "hubert"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in FEATURE_SETS:
        files = sorted(Path(args.shard_dir).glob(f"*__{name}.parquet"))
        if not files:
            print(f"No shards for {name}")
            continue
        pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name}: {len(files)} recordings")


if __name__ == "__main__":
    main()
