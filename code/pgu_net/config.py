"""Project paths and hyperparameters for PGU-net+ reproduction."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

_resolver = None


def resolve_path(path: Path) -> Path:
    """原路径存在则返回；否则到整个仓库里按后缀查找，避免漏掉已有权重。"""
    global _resolver
    path = Path(path)
    if path.exists():
        return path.resolve()
    if _resolver is None:
        import importlib.util
        import sys

        def _missing(p):
            return Path(p)

        _resolver = _missing
        for base in Path(__file__).resolve().parents:
            mod_path = base / "repo_paths.py"
            if mod_path.is_file() and (base / "cervical_cell_classify").is_dir():
                name = "repo_paths"
                if name in sys.modules:
                    _resolver = sys.modules[name].resolve_existing
                else:
                    spec = importlib.util.spec_from_file_location(name, mod_path)
                    if spec is not None and spec.loader is not None:
                        mod = importlib.util.module_from_spec(spec)
                        sys.modules[name] = mod
                        spec.loader.exec_module(mod)
                        _resolver = mod.resolve_existing
                break
    found = Path(_resolver(path))
    return found.resolve() if found.exists() else path


# 解压后与工程目录平级：data/Pdata、outputs/predictions、outputs/aux_seg_classid
DATA_ROOT = resolve_path(PROJECT_ROOT / "data" / "Pdata")
WEIGHTS_DIR = resolve_path(PROJECT_ROOT / "weights" / "train_PG_256")
PRED_DIR = resolve_path(PROJECT_ROOT / "outputs" / "predictions")
# Single-channel class-id masks for downstream classification (see predict.py --for-cls)
AUX_SEG_DIR = resolve_path(PROJECT_ROOT / "outputs" / "aux_seg_classid")

# PGU-net+ best method (paper Table 1)
N_CLASSES = 4
N_CHANNELS = 3
INPUT_SIZE = 256
BATCH_SIZE = 8  # reduce to 4 if CUDA OOM (UNet1 uses 512 channels)
LR = 3e-4
WEIGHT_DECAY = 1e-4
LR_DECAY = 0.95
DECAY_EVERY_N_EPOCHS = 40
EPOCHS_PER_STAGE = 40
TOTAL_EPOCHS = 160  # 4 stages x 40 epochs (paper setting)

CLASS_NAMES = ["background", "cytoplasm", "large_nucleus", "small_nucleus"]

# Herlev Part II CHAMP -d.bmp color legend (palette index -> meaning)
CHAMP_MASK_LEGEND = {
    4: ("background", (255, 0, 0)),       # red
    3: ("cytoplasm", (0, 0, 128)),        # dark blue
    2: ("nucleus", (0, 0, 255)),          # blue
    1: ("unknown", (128, 128, 128)),      # gray
    0: ("background", (0, 0, 0)),         # black
}
