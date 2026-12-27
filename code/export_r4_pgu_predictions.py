"""Export original PGU-mask classifications from the archived classifiers."""
import argparse
from pathlib import Path
import export_herlev_revision_predictions as expert
from check_r4_results import COUNTS, R


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table',choices=('table10','table11','both'),default='both')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--data-root',type=Path,default=Path('data/Herlev/images'))
    parser.add_argument('--checkpoint-root',type=Path,default=Path('../checkpoints'))
    parser.add_argument('--seg-cache',type=Path,default=Path('../seg_cache/pgu'))
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--out-dir',type=Path,default=Path('revision_remaining/original_tables'))
    args=parser.parse_args()
    args.data_root=args.data_root.resolve(strict=True)
    args.seg_cache=args.seg_cache.resolve(strict=True)
    ids,paths,truth=expert.load_test_split(R/'splits/classify_split_manifest.json',args.data_root)
    expert.check_expert_cache(args.seg_cache,ids)
    for table,source in [('table10','pgu'),('table11','expert')]:
        if args.table not in ('both',table):
            continue
        args.checkpoint_dir=args.checkpoint_root/source
        args.swa_dir=args.checkpoint_root/(source+'_swa')
        scores={}
        for name,(model,is_swa,_) in expert.METHODS.items():
            if name=='rgb' and table=='table11':
                continue
            scores[name],counts=expert.infer(args,model,is_swa,paths,truth)
            print(table,name,'fold correct',counts)
        hits=[int((prob.argmax(1)==truth).sum()) for prob in scores.values()]
        if hits!=COUNTS[table]:
            raise ValueError(f'{table} got {hits}, expected {COUNTS[table]}. Check weights, split and masks.')
        args.out_dir.mkdir(exist_ok=True,parents=True)
        dest=args.out_dir/(table+'_predictions.csv')
        if dest.exists():
            raise FileExistsError(f'Choose a fresh --out-dir to preserve {dest}')
        expert.write_predictions(dest,ids,truth,scores)
        print(dest,hits)


if __name__=='__main__':
    main()
