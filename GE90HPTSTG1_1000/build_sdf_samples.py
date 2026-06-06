import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS_DIR))

import pipeline_common  # noqa: E402


pipeline_common.CONFIG_PATH = ROOT / "configs" / "dataset.yaml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = pipeline_common.load_config()
    rows = pipeline_common.process_all_samples(cfg, limit=args.limit)
    print("Wrote index with {} rows to {}".format(len(rows), pipeline_common.as_path(cfg["meridian_index_path"])))
