"""项目路径与 Herlev 实验目录（表 A/B 流水线）。"""
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent
CODE_ROOT = _PKG_ROOT.parent
PROJECT_ROOT = CODE_ROOT.parent

# 代码在 code/。Herlev 图像放在 code/data/Herlev/images。
# 运行后生成的分类权重和分割缓存在仓库根目录。
# 缺文件时再在这两级目录里找。
HERLEV_IMAGES = CODE_ROOT / "data" / "Herlev" / "images"
HERLEV_SEG_DIR = PROJECT_ROOT / "seg_cache" / "expert"
HERLEV_SEG_PGU_DIR = PROJECT_ROOT / "seg_cache" / "pgu"

_REMOTE_ROOT = Path("/gxa2022016639/CSJ_MIDOG2025_Task2/New_Cervical_Cell_Classify")
REPO_ROOT = _REMOTE_ROOT if _REMOTE_ROOT.exists() else CODE_ROOT


def _repo_paths():
    import importlib.util
    import sys

    name = "repo_paths"
    if name in sys.modules:
        return sys.modules[name]
    mod_path = CODE_ROOT / "repo_paths.py"
    if not mod_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(name, mod_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def locate(path: Path | str) -> Path:
    """原路径存在则返回它；否则在整个仓库里按后缀查找。"""
    path = Path(path)
    if path.exists():
        return path.resolve()
    mod = _repo_paths()
    if mod is None:
        return path
    found = Path(mod.resolve_existing(path))
    return found if found.exists() else path


def locate_file(path: Path | str) -> Path:
    path = Path(path)
    if path.is_file():
        return path.resolve()
    mod = _repo_paths()
    if mod is None:
        return path
    found = Path(mod.locate_file(path))
    return found if found.is_file() else path


def relocate_args(args, *names: str) -> None:
    mod = _repo_paths()
    if mod is None:
        return
    mod.relocate_args(args, *names)


def _prefer(path: Path, *fallback: Path) -> Path:
    """当前布局优先；不在磁盘上时再查仓库其他位置和压缩包。"""
    if path.exists():
        return path.resolve()
    found = locate(path)
    if found.exists():
        return found
    for candidate in fallback:
        if candidate.exists():
            return candidate.resolve()
        found = locate(candidate)
        if found.exists():
            return found
    return path


HERLEV_DATA_ROOT = _prefer(
    HERLEV_IMAGES,
    _REMOTE_ROOT / "data" / "Herlev" / "images",
)
HERLEV_SEG_CACHE_ROOT = _prefer(
    HERLEV_SEG_DIR,
    _REMOTE_ROOT / "New_Cervical_Cell_Classify_v2" / "seg_cache_herlev",
)
HERLEV_SEG_CACHE_PGU_ROOT = _prefer(HERLEV_SEG_PGU_DIR)

HERLEV_CV_CHECKPOINTS_DIR = _prefer(PROJECT_ROOT / "checkpoints" / "expert")
HERLEV_CV_CHECKPOINTS_PGU_DIR = _prefer(PROJECT_ROOT / "checkpoints" / "pgu")
HERLEV_GRAY_FOLD_SWA_DIR = _prefer(PROJECT_ROOT / "checkpoints" / "expert_swa")
HERLEV_GRAY_FOLD_SWA_PGU_DIR = _prefer(PROJECT_ROOT / "checkpoints" / "pgu_swa")

# 兼容旧引用
HERLEV_CHECKPOINTS_DIR = HERLEV_CV_CHECKPOINTS_DIR
