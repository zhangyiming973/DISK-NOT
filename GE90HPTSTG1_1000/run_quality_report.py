import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS_DIR))

import pipeline_common  # noqa: E402


pipeline_common.CONFIG_PATH = ROOT / "configs" / "dataset.yaml"


if __name__ == "__main__":
    cfg = pipeline_common.load_config()
    report_path = pipeline_common.run_quality_report(cfg)
    print("Wrote {}".format(report_path))
