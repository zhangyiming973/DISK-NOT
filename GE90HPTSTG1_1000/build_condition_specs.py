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
    pipeline_common.ensure_dirs(cfg)
    specs = pipeline_common.build_condition_specs(ROOT / "data" / "raw" / "param_table.csv", cfg)
    print("Wrote {} condition specs to {}".format(len(specs), pipeline_common.as_path(cfg["condition_specs_path"])))
