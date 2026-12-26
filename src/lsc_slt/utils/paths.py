"""Repository and cluster paths."""
from pathlib import Path

# Project root on the cluster: the default of every --base_dir (data/, models/, logs/ and reports/ live there).
BASE_DIR = "/home/usuaris.new/alex.bueno/stitching"
# LSC-UPF corpus (.eaf annotations + videos) on the cluster.
LSC_UPF_DIR = "/home/usuaris.new/alex.bueno/i2r/lsc-upf"
# Root of this checkout: src/lsc_slt/utils/paths.py -> 3 levels up (slurm/ is found from here).
REPO_ROOT = Path(__file__).resolve().parents[3]
