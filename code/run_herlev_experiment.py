"""
Herlev 专家 GT vs PGU 分割 → 分类 → 对照实验 一条龙。

默认：--reuse-artifacts（有产物则跳过）。

轨道 --track（限定可执行步骤，from/to 仅在该轨道内解释）：
  expert   cache_gt → train_expert_cls → eval_expert_cls → eval_expert_swa
  pgu-seg  export_split → prepare_pgu → train_pgu → predict → cache_pgu
  pgu-cls  train_pgu_cls → eval_pgu_cls → eval_pgu_swa
  pgu      pgu-seg + pgu-cls
  all      上述全部 + compare（默认）

旧名兼容：train_cls=train_pgu_cls，eval_cls=eval_pgu_cls。

常用示例：
  # 全流程（能跳则跳）
  python run_herlev_experiment.py --track all

  # 仅重训专家 GT 分类（不会碰 PGU 分割/分类）
  python run_herlev_experiment.py --track expert --fresh-expert-run --no-reuse-artifacts

  # 从 PGU 分割完整重训（保留专家权重）
  python run_herlev_experiment.py --track pgu-seg --fresh-pgu-run --ensure-expert-gt-cache

  # 只重训 PGU 分类
  python run_herlev_experiment.py --track pgu-cls --fresh-pgu-cls-run --no-reuse-artifacts
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from cervical_cell_classify import config

CODE_ROOT = Path(__file__).resolve().parent


def _default_pgu_root() -> Path:
    """PGU 工程就在本仓库的 pgu_net。"""
    path = CODE_ROOT / "pgu_net"
    if (path / "train_PG.py").is_file():
        return path
    found = config.locate(path)
    if (found / "train_PG.py").is_file():
        return found
    return path


PGU_ROOT = _default_pgu_root()
PGU_DATA_DIR = PGU_ROOT / "data"
PGU_OUTPUT_DIR = PGU_ROOT / "outputs"

STEPS = (
    "cache_gt",
    "export_split",
    "prepare_pgu",
    "train_pgu",
    "predict",
    "cache_pgu",
    "train_expert_cls",
    "eval_expert_cls",
    "eval_expert_swa",
    "train_pgu_cls",
    "eval_pgu_cls",
    "eval_pgu_swa",
    "compare",
)

LEGACY_STEP_ALIASES = {
    "train_cls": "train_pgu_cls",
    "eval_cls": "eval_pgu_cls",
}

PGU_SEG_STEPS = frozenset(
    {"export_split", "prepare_pgu", "train_pgu", "predict", "cache_pgu"}
)
PGU_CLS_STEPS = frozenset({"train_pgu_cls", "eval_pgu_cls", "eval_pgu_swa"})
EXPERT_STEPS = frozenset(
    {"cache_gt", "train_expert_cls", "eval_expert_cls", "eval_expert_swa"}
)
COMPARE_STEPS = frozenset({"compare"})

TRACKS: dict[str, tuple[str, ...]] = {
    "expert": (
        "cache_gt",
        "train_expert_cls",
        "eval_expert_cls",
        "eval_expert_swa",
    ),
    "pgu-seg": (
        "export_split",
        "prepare_pgu",
        "train_pgu",
        "predict",
        "cache_pgu",
    ),
    "pgu-cls": (
        "train_pgu_cls",
        "eval_pgu_cls",
        "eval_pgu_swa",
    ),
    "pgu": (
        "export_split",
        "prepare_pgu",
        "train_pgu",
        "predict",
        "cache_pgu",
        "train_pgu_cls",
        "eval_pgu_cls",
        "eval_pgu_swa",
    ),
    "all": STEPS,
}


def _track_steps(track: str) -> tuple[str, ...]:
    if track not in TRACKS:
        raise ValueError(f"未知 track: {track}，可选: {', '.join(TRACKS)}")
    return TRACKS[track]


def _default_from_to(track: str) -> tuple[str, str]:
    steps = _track_steps(track)
    return steps[0], steps[-1]


def _normalize_step(name: str) -> str:
    return LEGACY_STEP_ALIASES.get(name, name)


def parse_args():
    p = argparse.ArgumentParser(
        description="Herlev 专家 GT vs PGU：分割/分类/对照一条龙",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root", type=str, default=str(config.HERLEV_DATA_ROOT))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument(
        "--methods",
        type=str,
        default="resnet_rgb,resnet_rgb_seg,resnet_rgb_seg_gray",
    )
    p.add_argument("--python", type=str, default=sys.executable)

    p.add_argument("--pgu-root", type=str, default=str(PGU_ROOT))
    p.add_argument(
        "--split-manifest",
        type=str,
        default=str(PGU_DATA_DIR / "classify_split_manifest.json"),
    )
    p.add_argument("--pdata-dir", type=str, default=str(PGU_DATA_DIR / "Pdata"))
    p.add_argument(
        "--pgu-weights",
        type=str,
        default=str(PGU_ROOT / "weights" / "train_PG_256" / "best_model.pth"),
    )
    p.add_argument(
        "--pgu-pred-root",
        type=str,
        default=str(PGU_OUTPUT_DIR / "aux_seg_classid"),
    )
    p.add_argument(
        "--pgu-seg-cache",
        type=str,
        default=str(config.HERLEV_SEG_CACHE_PGU_ROOT),
    )
    p.add_argument(
        "--expert-seg-cache",
        type=str,
        default=str(config.HERLEV_SEG_CACHE_ROOT),
    )
    p.add_argument(
        "--expert-ckpt-dir",
        type=str,
        default=str(config.HERLEV_CV_CHECKPOINTS_DIR),
    )
    p.add_argument(
        "--pgu-ckpt-dir",
        type=str,
        default=str(config.HERLEV_CV_CHECKPOINTS_PGU_DIR),
    )
    p.add_argument(
        "--expert-gray-swa-dir",
        type=str,
        default=str(config.HERLEV_GRAY_FOLD_SWA_DIR),
    )
    p.add_argument(
        "--pgu-gray-swa-dir",
        type=str,
        default=str(config.HERLEV_GRAY_FOLD_SWA_PGU_DIR),
    )

    p.add_argument("--pgu-epochs", type=int, default=160)
    p.add_argument("--pgu-batch-size", type=int, default=8)
    p.add_argument("--cls-epochs", type=int, default=100)
    p.add_argument("--cls-batch-size", type=int, default=32)
    p.add_argument("--swa-epochs", type=int, default=15)
    p.add_argument("--swa-lr", type=float, default=1e-5)
    p.add_argument("--device", type=str, default=None)

    p.add_argument(
        "--reuse-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--retrain-pgu",
        action="store_true",
        help="强制 train_pgu → predict → cache_pgu",
    )
    p.add_argument(
        "--retrain-expert-cls",
        action="store_true",
        help="强制 train_expert_cls → eval_expert_cls → eval_expert_swa",
    )
    p.add_argument(
        "--retrain-pgu-cls",
        action="store_true",
        help="强制 train_pgu_cls → eval_pgu_cls → eval_pgu_swa",
    )
    p.add_argument(
        "--retrain-cls",
        action="store_true",
        help="同 --retrain-pgu-cls（兼容旧参数）",
    )
    p.add_argument(
        "--retrain-eval",
        action="store_true",
        help="强制所有 eval_* 步骤 + compare",
    )
    p.add_argument("--retrain-all", action="store_true")
    p.add_argument(
        "--track",
        choices=tuple(TRACKS.keys()),
        default="all",
        help="执行轨道：expert / pgu-seg / pgu-cls / pgu / all",
    )
    step_choices = sorted(set(STEPS) | set(LEGACY_STEP_ALIASES.keys()))
    p.add_argument(
        "--from-step",
        choices=step_choices,
        default=None,
        help="起始步骤（默认=当前 track 第一步）",
    )
    p.add_argument(
        "--to-step",
        choices=step_choices,
        default=None,
        help="结束步骤（默认=当前 track 最后一步）",
    )
    p.add_argument(
        "--ensure-expert-gt-cache",
        action="store_true",
        help="计划含 compare/PGU 分类且专家缓存缺失时自动 cache_gt",
    )
    p.add_argument(
        "--fresh-expert-run",
        action="store_true",
        help="清理专家 GT 缓存 + 专家分类 ckpt/SWA + 旧对照 JSON",
    )
    p.add_argument(
        "--fresh-expert-cls-run",
        action="store_true",
        help="仅清理专家分类 ckpt/SWA/评估 JSON（保留 seg_cache/expert）",
    )
    p.add_argument(
        "--fresh-pgu-run",
        action="store_true",
        help="清理 PGU 分割/预测/缓存/分类 + 旧对照 JSON（不动专家）",
    )
    p.add_argument(
        "--fresh-pgu-cls-run",
        action="store_true",
        help="仅清理 PGU 分类 ckpt/SWA/评估 JSON",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    return p.parse_args()


def _step_range(from_step: str, to_step: str, track: str) -> list[str]:
    steps = _track_steps(track)
    fs = _normalize_step(from_step)
    ts = _normalize_step(to_step)
    if fs not in steps:
        raise ValueError(
            f"--from-step ({from_step}) 不在 --track {track} 内；"
            f"可选: {' → '.join(steps)}"
        )
    if ts not in steps:
        raise ValueError(
            f"--to-step ({to_step}) 不在 --track {track} 内；"
            f"可选: {' → '.join(steps)}"
        )
    i0 = steps.index(fs)
    i1 = steps.index(ts)
    if i0 > i1:
        raise ValueError(f"--from-step ({from_step}) 不能晚于 --to-step ({to_step})")
    return list(steps[i0 : i1 + 1])


def _run(cmd: list[str], *, cwd: Path, dry_run: bool) -> int:
    printable = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"\n>>> [{cwd}]")
    print(f"$ {printable}")
    if dry_run:
        return 0
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(cwd))
    dt = time.time() - t0
    print(f"<<< exit={proc.returncode}  ({dt / 60.0:.1f} min)")
    return proc.returncode


def _count_pt(cache_root: Path) -> int:
    if not cache_root.is_dir():
        return 0
    return sum(1 for _ in cache_root.rglob("*.pt"))


def _rm_tree_contents(path: Path) -> None:
    if not path.exists():
        return
    if path.is_file():
        path.unlink()
        return
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _expert_eval_json_paths(args) -> list[tuple[str, Path]]:
    ckpt = Path(args.expert_ckpt_dir)
    swa = Path(args.expert_gray_swa_dir)
    return [
        ("专家 CV 汇总 JSON", ckpt / "cv_summary_herlev_5fold.json"),
        ("专家集成 JSON", ckpt / "ensemble_prob_avg.json"),
        ("专家 SWA 集成 JSON", swa / "gray_fold_swa_ensemble.json"),
    ]


def _compare_json_paths(args) -> list[tuple[str, Path]]:
    ckpt = Path(args.expert_ckpt_dir)
    return [
        ("对照汇总 JSON", ckpt / "compare_expert_vs_pgu_seg.json"),
        ("部署差距 JSON", ckpt / "deploy_gap_full.json"),
    ]


def clean_expert_artifacts(args, *, include_seg_cache: bool) -> None:
    pgu_ckpt = Path(args.pgu_ckpt_dir).resolve()
    pgu_swa = Path(args.pgu_gray_swa_dir).resolve()
    pgu_cache = Path(args.pgu_seg_cache).resolve()

    targets: list[tuple[str, Path]] = []
    if include_seg_cache:
        targets.append(("专家 GT 分割缓存", Path(args.expert_seg_cache)))
    targets.extend(
        [
            ("专家分类 ckpt", Path(args.expert_ckpt_dir)),
            ("专家 gray SWA ckpt", Path(args.expert_gray_swa_dir)),
            *_expert_eval_json_paths(args),
            *_compare_json_paths(args),
        ]
    )

    label = "fresh-expert-run" if include_seg_cache else "fresh-expert-cls-run"
    print("\n" + "=" * 72)
    print(f"清理专家侧旧产物（{label}）")
    print("=" * 72)
    for name, path in targets:
        resolved = path.resolve()
        if resolved in {pgu_ckpt, pgu_swa, pgu_cache}:
            raise RuntimeError(f"拒绝清理 PGU 路径: {resolved}")
        if not path.exists():
            print(f"[skip] {name}: 不存在 {path}")
            continue
        print(f"[clean] {name}: {path}")
        _rm_tree_contents(path)
    print("=" * 72 + "\n")


def clean_pgu_artifacts(args) -> None:
    expert_ckpt = Path(args.expert_ckpt_dir).resolve()
    expert_swa = Path(args.expert_gray_swa_dir).resolve()
    expert_cache = Path(args.expert_seg_cache).resolve()
    targets = [
        ("PGU 分割权重目录", Path(args.pgu_weights).parent),
        ("PGU 预测输出", Path(args.pgu_pred_root)),
        ("PGU 分割缓存", Path(args.pgu_seg_cache)),
        ("PGU 分类 ckpt", Path(args.pgu_ckpt_dir)),
        ("PGU gray SWA ckpt", Path(args.pgu_gray_swa_dir)),
        *_compare_json_paths(args),
    ]

    print("\n" + "=" * 72)
    print("清理 PGU 侧旧产物（fresh-pgu-run）")
    print("=" * 72)
    for label, path in targets:
        resolved = path.resolve()
        if resolved in {expert_ckpt, expert_swa, expert_cache}:
            raise RuntimeError(f"拒绝清理专家路径: {resolved}")
        if not path.exists():
            print(f"[skip] {label}: 不存在 {path}")
            continue
        print(f"[clean] {label}: {path}")
        _rm_tree_contents(path)
    print("=" * 72 + "\n")


def clean_pgu_cls_artifacts(args) -> None:
    ckpt_dir = Path(args.pgu_ckpt_dir)
    swa_dir = Path(args.pgu_gray_swa_dir)
    expert_ckpt = Path(args.expert_ckpt_dir).resolve()
    expert_swa = Path(args.expert_gray_swa_dir).resolve()
    targets = [
        ("PGU 分类 ckpt", ckpt_dir),
        ("PGU gray SWA ckpt", swa_dir),
        ("PGU CV 汇总 JSON", ckpt_dir / "cv_summary_herlev_5fold.json"),
        ("PGU 集成 JSON", ckpt_dir / "ensemble_prob_avg.json"),
        ("PGU SWA 集成 JSON", swa_dir / "gray_fold_swa_ensemble.json"),
    ]

    print("\n" + "=" * 72)
    print("清理 PGU 分类侧旧产物（fresh-pgu-cls-run）")
    print("=" * 72)
    for label, path in targets:
        resolved = path.resolve()
        if resolved in {expert_ckpt, expert_swa}:
            raise RuntimeError(f"拒绝清理专家路径: {resolved}")
        if not path.exists():
            print(f"[skip] {label}: 不存在 {path}")
            continue
        print(f"[clean] {label}: {path}")
        _rm_tree_contents(path)
    print("=" * 72 + "\n")


def maybe_ensure_expert_gt(args, plan: list[str]) -> int:
    if "cache_gt" in plan:
        return 0
    need = args.ensure_expert_gt_cache or bool(
        set(plan) & (PGU_CLS_STEPS | {"compare", "eval_expert_cls", "eval_expert_swa", "train_expert_cls"})
    )
    if not need:
        return 0
    n = _count_pt(Path(args.expert_seg_cache))
    if n > 0:
        print(f"[ok] 专家 GT 缓存已存在: {n} 个 .pt @ {args.expert_seg_cache}")
        return 0
    print("[warn] 专家 GT 缓存为空，自动运行 cache_gt …")
    cwd, cmd = build_commands(args)["cache_gt"]
    return _run(cmd, cwd=cwd, dry_run=args.dry_run)


def build_commands(args) -> dict[str, tuple[Path, list[str]]]:
    py = args.python
    pgu = Path(args.pgu_root)
    pdata = Path(args.pdata_dir)
    manifest = Path(args.split_manifest)
    pdata_index = pdata / "pdata_index.json"
    cmds: dict[str, tuple[Path, list[str]]] = {}

    cmds["cache_gt"] = (
        CODE_ROOT,
        [
            py,
            "-m",
            "cervical_cell_classify.precompute_gt_segmentation",
            "--data-root",
            args.data_root,
            "--cache-root",
            args.expert_seg_cache,
        ],
    )

    cmds["export_split"] = (
        CODE_ROOT,
        [
            py,
            "export_herlev_split.py",
            "--data-root",
            args.data_root,
            "--seed",
            str(args.seed),
            "--test-size",
            str(args.test_size),
            "--out",
            str(manifest),
        ],
    )

    cmds["prepare_pgu"] = (
        pgu,
        [
            py,
            "tools/prepare_herlev_data.py",
            "--raw-dir",
            args.data_root,
            "--output-dir",
            str(pdata),
            "--classify-split-manifest",
            str(manifest),
            "--seed",
            str(args.seed),
        ],
    )

    train_pgu = [
        py,
        "train_PG.py",
        "--data-dir",
        str(pdata),
        "--epochs",
        str(args.pgu_epochs),
        "--batch-size",
        str(args.pgu_batch_size),
        "--seed",
        str(args.seed),
    ]
    if args.device:
        train_pgu += ["--device", args.device]
    if _pgu_seg_from_scratch(args):
        train_pgu.append("--from-scratch")
    cmds["train_pgu"] = (pgu, train_pgu)

    predict = [
        py,
        "predict.py",
        "--weights",
        args.pgu_weights,
        "--data-dir",
        str(pdata),
        "--output-dir",
        args.pgu_pred_root,
        "--split",
        "all",
        "--for-cls",
    ]
    if args.device:
        predict += ["--device", args.device]
    cmds["predict"] = (pgu, predict)

    cmds["cache_pgu"] = (
        CODE_ROOT,
        [
            py,
            "-m",
            "cervical_cell_classify.precompute_pgu_segmentation",
            "--pred-root",
            args.pgu_pred_root,
            "--pdata-index",
            str(pdata_index),
            "--cache-root",
            args.pgu_seg_cache,
        ],
    )

    def _train_cls_cmd(seg_cache: str, ckpt_dir: str, *, from_scratch: bool) -> list[str]:
        cmd = [
            py,
            "train_herlev_cv.py",
            "--test-size",
            str(args.test_size),
            "--seed",
            str(args.seed),
            "--data-root",
            args.data_root,
            "--seg-cache",
            seg_cache,
            "--checkpoint-dir",
            ckpt_dir,
            "--methods",
            args.methods,
            "--epochs",
            str(args.cls_epochs),
            "--batch-size",
            str(args.cls_batch_size),
        ]
        if from_scratch:
            cmd.append("--from-scratch")
        return cmd

    def _eval_cls_cmd(seg_cache: str, ckpt_dir: str) -> list[str]:
        return [
            py,
            "eval_herlev_ensemble.py",
            "--seed",
            str(args.seed),
            "--test-size",
            str(args.test_size),
            "--data-root",
            args.data_root,
            "--seg-cache",
            seg_cache,
            "--checkpoint-dir",
            ckpt_dir,
            "--methods",
            args.methods,
        ]

    def _eval_swa_cmd(seg_cache: str, ckpt_dir: str, swa_dir: str, seg_source: str) -> list[str]:
        return [
            py,
            "eval_herlev_gray_fold_swa_ensemble.py",
            "--seed",
            str(args.seed),
            "--test-size",
            str(args.test_size),
            "--data-root",
            args.data_root,
            "--seg-cache",
            seg_cache,
            "--reuse-cv-dir",
            ckpt_dir,
            "--out-ckpt-dir",
            swa_dir,
            "--seg-source",
            seg_source,
            "--swa-epochs",
            str(args.swa_epochs),
            "--swa-lr",
            str(args.swa_lr),
            "--batch-size",
            str(args.cls_batch_size),
        ]

    cmds["train_expert_cls"] = (
        CODE_ROOT,
        _train_cls_cmd(
            args.expert_seg_cache,
            args.expert_ckpt_dir,
            from_scratch=_expert_cls_from_scratch(args),
        ),
    )
    cmds["eval_expert_cls"] = (CODE_ROOT, _eval_cls_cmd(args.expert_seg_cache, args.expert_ckpt_dir))
    cmds["eval_expert_swa"] = (
        CODE_ROOT,
        _eval_swa_cmd(
            args.expert_seg_cache,
            args.expert_ckpt_dir,
            args.expert_gray_swa_dir,
            "expert",
        ),
    )

    cmds["train_pgu_cls"] = (
        CODE_ROOT,
        _train_cls_cmd(
            args.pgu_seg_cache,
            args.pgu_ckpt_dir,
            from_scratch=_pgu_cls_from_scratch(args),
        ),
    )
    cmds["eval_pgu_cls"] = (CODE_ROOT, _eval_cls_cmd(args.pgu_seg_cache, args.pgu_ckpt_dir))
    cmds["eval_pgu_swa"] = (
        CODE_ROOT,
        _eval_swa_cmd(
            args.pgu_seg_cache,
            args.pgu_ckpt_dir,
            args.pgu_gray_swa_dir,
            "pgu",
        ),
    )

    cmds["compare"] = (
        CODE_ROOT,
        [
            py,
            "compare_expert_vs_pgu_seg.py",
            "--seed",
            str(args.seed),
            "--test-size",
            str(args.test_size),
            "--data-root",
            args.data_root,
            "--expert-seg-cache",
            args.expert_seg_cache,
            "--pgu-seg-cache",
            args.pgu_seg_cache,
            "--expert-ckpt-dir",
            args.expert_ckpt_dir,
            "--pgu-ckpt-dir",
            args.pgu_ckpt_dir,
            "--expert-gray-swa-dir",
            args.expert_gray_swa_dir,
            "--pgu-gray-swa-dir",
            args.pgu_gray_swa_dir,
            "--methods",
            args.methods,
            "--run-deploy-gap",
        ],
    )
    return cmds


def _ens_json(ckpt_dir: str, seed: int, test_size: float) -> Path:
    return Path(ckpt_dir) / "ensemble_prob_avg.json"


def _swa_json(swa_dir: str, seed: int, test_size: float) -> Path:
    return Path(swa_dir) / "gray_fold_swa_ensemble.json"


def _count_png(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(1 for _ in root.rglob("*.png"))


def _pgu_predictions_ready(args) -> bool:
    pred_root = Path(args.pgu_pred_root)
    if not (pred_root / "class_mapping.json").is_file():
        return False
    return all(_count_png(pred_root / split) > 0 for split in ("train", "val", "test"))


def _fold0_ckpt(ckpt_dir: str, methods: str, seed: int) -> Path:
    first = methods.split(",")[0].strip()
    return Path(ckpt_dir) / first / "fold0.pth"


def _forced_retrain_steps(args, plan: list[str]) -> set[str]:
    plan_set = set(plan)
    if args.retrain_all or not args.reuse_artifacts:
        return plan_set
    forced: set[str] = set()
    if args.retrain_pgu:
        forced |= PGU_SEG_STEPS & plan_set
    if args.retrain_expert_cls:
        forced |= EXPERT_STEPS & plan_set - {"cache_gt"}
    if args.retrain_pgu_cls or args.retrain_cls:
        forced |= PGU_CLS_STEPS & plan_set
    if args.retrain_eval:
        forced |= (
            {"eval_expert_cls", "eval_expert_swa", "eval_pgu_cls", "eval_pgu_swa", "compare"}
            & plan_set
        )
    return forced


def should_skip(step: str, args, plan: list[str]) -> str | None:
    if step not in plan:
        return None
    if step in _forced_retrain_steps(args, plan):
        return None
    if not args.reuse_artifacts:
        return None

    if step == "cache_gt":
        n = _count_pt(Path(args.expert_seg_cache))
        if n > 0:
            return f"已有 {n} 个 .pt @ {args.expert_seg_cache}"
    if step == "export_split":
        if Path(args.split_manifest).is_file():
            return f"已存在 {args.split_manifest}"
    if step == "prepare_pgu":
        idx = Path(args.pdata_dir) / "pdata_index.json"
        if idx.is_file():
            return f"已存在 {idx}"
    if step == "train_pgu":
        if Path(args.pgu_weights).is_file():
            return f"已存在权重 {args.pgu_weights}"
    if step == "predict":
        if Path(args.pgu_weights).is_file() and _pgu_predictions_ready(args):
            return f"PGU 预测已就绪 @ {args.pgu_pred_root}"
    if step == "cache_pgu":
        n = _count_pt(Path(args.pgu_seg_cache))
        if n > 0:
            return f"已有 {n} 个 .pt @ {args.pgu_seg_cache}"
    if step == "train_expert_cls":
        ckpt = _fold0_ckpt(args.expert_ckpt_dir, args.methods, args.seed)
        if ckpt.is_file():
            return f"已存在专家分类折权重 {ckpt}"
    if step == "eval_expert_cls":
        ens = _ens_json(args.expert_ckpt_dir, args.seed, args.test_size)
        if ens.is_file():
            return f"已存在 {ens}"
    if step == "eval_expert_swa":
        swa = _swa_json(args.expert_gray_swa_dir, args.seed, args.test_size)
        if swa.is_file():
            return f"已存在 {swa}"
    if step == "train_pgu_cls":
        ckpt = _fold0_ckpt(args.pgu_ckpt_dir, args.methods, args.seed)
        if ckpt.is_file():
            return f"已存在 PGU 分类折权重 {ckpt}"
    if step == "eval_pgu_cls":
        ens = _ens_json(args.pgu_ckpt_dir, args.seed, args.test_size)
        if ens.is_file():
            return f"已存在 {ens}"
    if step == "eval_pgu_swa":
        swa = _swa_json(args.pgu_gray_swa_dir, args.seed, args.test_size)
        if swa.is_file():
            return f"已存在 {swa}"
    if step == "compare":
        paths = _compare_json_paths(args)
        if all(p.is_file() for _, p in paths):
            return f"已存在 {paths[0][1]} 与 {paths[1][1]}"
    return None


def _expert_cls_from_scratch(args) -> bool:
    return bool(
        (not args.reuse_artifacts)
        or args.retrain_all
        or args.retrain_expert_cls
        or args.fresh_expert_run
        or args.fresh_expert_cls_run
    )


def _pgu_cls_from_scratch(args) -> bool:
    return bool(
        (not args.reuse_artifacts)
        or args.retrain_all
        or args.retrain_pgu_cls
        or args.retrain_cls
        or args.fresh_pgu_run
        or args.fresh_pgu_cls_run
    )


def _pgu_seg_from_scratch(args) -> bool:
    return bool(
        (not args.reuse_artifacts)
        or args.retrain_all
        or args.retrain_pgu
        or args.fresh_pgu_run
    )


def _relocate_runtime_paths(args) -> None:
    """命令行或旧默认路径对不上时，改到仓库里已经存在的权重/缓存。"""
    config.relocate_args(
        args,
        "data_root",
        "pgu_root",
        "split_manifest",
        "pdata_dir",
        "pgu_weights",
        "pgu_pred_root",
        "pgu_seg_cache",
        "expert_seg_cache",
        "expert_ckpt_dir",
        "pgu_ckpt_dir",
        "expert_gray_swa_dir",
        "pgu_gray_swa_dir",
    )
    pgu_root = Path(args.pgu_root)
    if not (pgu_root / "train_PG.py").is_file():
        found = config.locate(pgu_root)
        if (found / "train_PG.py").is_file():
            print(f"[path] pgu-root 改为: {found}")
            args.pgu_root = str(found)


def main() -> int:
    args = parse_args()
    _relocate_runtime_paths(args)
    if args.retrain_cls:
        args.retrain_pgu_cls = True
    if args.retrain_all:
        args.reuse_artifacts = False

    from_step, to_step = _default_from_to(args.track)
    if args.from_step is not None:
        from_step = _normalize_step(args.from_step)
    if args.to_step is not None:
        to_step = _normalize_step(args.to_step)

    try:
        plan = _step_range(from_step, to_step, args.track)
    except ValueError as exc:
        print(f"错误：{exc}")
        return 1

    if set(plan) & (PGU_SEG_STEPS | PGU_CLS_STEPS):
        pgu_root = Path(args.pgu_root)
        if not pgu_root.is_dir():
            print(f"错误：PGU 项目目录不存在: {pgu_root}")
            return 1
    if not Path(args.data_root).is_dir():
        print(f"错误：Herlev 图像目录不存在: {args.data_root}")
        return 1

    print("=" * 72)
    print("Herlev 专家 GT vs PGU 实验流水线")
    print("=" * 72)
    print(f"data-root       : {args.data_root}")
    print(f"expert-seg-cache: {args.expert_seg_cache}")
    print(f"expert-ckpt     : {args.expert_ckpt_dir}")
    print(f"pgu-seg-cache   : {args.pgu_seg_cache}")
    print(f"pgu-ckpt        : {args.pgu_ckpt_dir}")
    print(f"track           : {args.track}")
    print(f"steps           : {' → '.join(plan)}")
    print(f"reuse-artifacts : {args.reuse_artifacts}")
    print(f"fresh-expert    : {args.fresh_expert_run}")
    print(f"fresh-pgu       : {args.fresh_pgu_run}")
    print("=" * 72)

    if args.fresh_expert_run:
        if not args.dry_run:
            clean_expert_artifacts(args, include_seg_cache=True)
    elif args.fresh_expert_cls_run:
        if not args.dry_run:
            clean_expert_artifacts(args, include_seg_cache=False)

    if args.fresh_pgu_run:
        if not args.dry_run:
            clean_pgu_artifacts(args)
    elif args.fresh_pgu_cls_run:
        if not args.dry_run:
            clean_pgu_cls_artifacts(args)

    rc = maybe_ensure_expert_gt(args, plan)
    if rc != 0 and not args.continue_on_error:
        return rc

    cmds = build_commands(args)
    failed: list[str] = []

    for step in plan:
        print(f"\n{'#' * 72}\n# STEP: {step}\n{'#' * 72}")
        reason = should_skip(step, args, plan)
        if reason:
            print(f"[skip] {reason}")
            continue
        if step == "predict" and not args.dry_run and not Path(args.pgu_weights).is_file():
            print(f"错误：找不到 PGU 权重 {args.pgu_weights}，请先完成 train_pgu")
            failed.append(step)
            if not args.continue_on_error:
                return 1
            continue
        if step == "compare" and not args.dry_run:
            expert_fold = Path(args.expert_ckpt_dir) / "resnet_rgb_seg" / "fold0.pth"
            expert_swa = (
                Path(args.expert_gray_swa_dir)
                / "resnet_rgb_seg_gray"
                / "fold0_swa.pth"
            )
            if not expert_fold.is_file():
                print(f"[warn] 未找到专家折权重: {expert_fold}")
            if not expert_swa.is_file():
                print(f"[warn] 未找到专家 gray SWA 权重: {expert_swa}")

        cwd, cmd = cmds[step]
        rc = _run(cmd, cwd=cwd, dry_run=args.dry_run)
        if rc != 0:
            failed.append(step)
            print(f"[fail] step={step} exit={rc}")
            if not args.continue_on_error:
                return rc

    print("\n" + "=" * 72)
    if failed:
        print(f"完成（有失败）: {failed}")
        return 1
    print("全部步骤完成。")
    if set(plan) & EXPERT_STEPS:
        print(f"专家分类: {args.expert_ckpt_dir}")
    if set(plan) & PGU_CLS_STEPS:
        print(f"PGU 分类 : {args.pgu_ckpt_dir}")
    if "compare" in plan:
        print(
            f"对照 JSON: "
            f"{Path(args.expert_ckpt_dir) / 'compare_expert_vs_pgu_seg.json'}"
        )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    raise SystemExit(main())
