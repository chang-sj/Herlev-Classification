"""
导出与 train_herlev_cv / eval_herlev_ensemble 一致的 Herlev 划分清单。

用法（分类项目根目录）：
  python export_herlev_split.py --seed 42 --test-size 0.2
  python export_herlev_split.py --out pgu_net/data/classify_split_manifest.json
"""
from __future__ import annotations

import argparse

from cervical_cell_classify import config
from cervical_cell_classify.split_protocol import build_split_manifest, save_split_manifest


def parse_args():
    p = argparse.ArgumentParser(description="导出 Herlev 分类协议划分清单")
    p.add_argument("--data-root", type=str, default=str(config.HERLEV_DATA_ROOT))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv-pool-val-frac", type=float, default=0.25)
    p.add_argument(
        "--out",
        type=str,
        default=str(config.CODE_ROOT / "herlev_split_manifest.json"),
        help="输出 JSON 路径",
    )
    return p.parse_args()


def main():
    args = parse_args()
    config.relocate_args(args, "data_root")
    manifest = build_split_manifest(
        args.data_root,
        test_size=args.test_size,
        seed=args.seed,
        cv_pool_val_frac=args.cv_pool_val_frac,
    )
    out = save_split_manifest(manifest, args.out)
    print(
        f"已导出划分: total={manifest['n_total']} "
        f"train={manifest['n_train']} val={manifest['n_val']} "
        f"test={manifest['n_test']} cv_pool={manifest['n_cv_pool']}"
    )
    print(f"协议: {manifest['protocol']} | seed={manifest['seed']} | test_size={manifest['test_size']}")
    print(f"写入: {out.resolve()}")


if __name__ == "__main__":
    main()
