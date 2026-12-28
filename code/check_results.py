"""Check the archived evaluation files without loading images or models."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results'
R = ROOT / 'evaluation'
CC = 'cccid_external_predictions.csv'
PGU = 'train_PG_256/best_model.pth'
COUNTS = {'table10': [159,161,165,168], 'table11': [160,167,167]}


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def compare(a,b,tag):
    if isinstance(b,dict):
        require(set(a)==set(b),tag)
        for k in b:
            compare(a[k],b[k],tag+'/'+k)
    elif isinstance(b,(tuple,list)):
        require(len(a)==len(b),tag)
        for i,x in enumerate(b):
            compare(a[i],x,tag+'/'+str(i))
    elif isinstance(b,(int,float)):
        require(np.isclose(a,b,rtol=0,atol=1e-9),f'{tag}: {a} vs {b}')
    else:
        require(a==b,tag)


def valid_row(row,labels,external=False):
    keys = ('p_normal','p_lsil','p_hsil_plus') if external else ('prob_normal','prob_lsil','prob_hsil_plus')
    scores = np.array([float(row[k]) for k in keys])
    require(np.all((scores>=0)&(scores<=1)) and abs(scores.sum()-1)<1e-5,'probability range or sum')
    require(row['prediction' if external else 'predicted_label']==labels[scores.argmax()],'argmax')


def external(candidate=None):
    ref=load(R/'cccid/cccid_external_summary.json')
    labels=['NILM','LSIL','HSIL']
    require(ref['pgu_checkpoint'].endswith(PGU) and ref['label_order']==labels and ref['focal_plane_index']==5,'CCCID protocol')
    for name,hits in zip(('rgb','one_hot','region_gray'),(495,533,491)):
        stats=ref['results'][name]
        cm=np.asarray(stats['confusion_matrix'])
        require(cm.trace()==hits and cm.sum(1).tolist()==[568,159,161],name+' confusion matrix')
        compare(stats['accuracy'],hits/888,name)
        compare(stats['macro_f1'],float((2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()),name)
    if candidate is None:
        return
    rows=read(candidate)
    require(len(rows)==2664,'expected 3 x 888 rows')
    identities=None
    for name,stats in ref['results'].items():
        seen={}
        cm=np.zeros((3,3),dtype=int)
        for row in rows:
            if row['method']!=name:
                continue
            valid_row(row,labels,True)
            key=row['archive_member']
            require(key and key not in seen,'duplicate or empty ID')
            seen[key]=row['true_label']
            cm[labels.index(row['true_label']),labels.index(row['prediction'])]+=1
        require(len(seen)==888 and (identities is None or identities==seen),'CCCID sample IDs')
        identities=seen
        require(cm.tolist()==stats['confusion_matrix'],f'{name} matrix differs, {cm.trace()} correct')
    meta=candidate.with_name('cccid_external_summary.json')
    if meta.exists():
        info=load(meta)
        require(info['pgu_checkpoint'].replace(chr(92),'/').endswith(PGU),'different checkpoint')
        compare(info['results'],ref['results'],'CCCID companion')
    return 'companion JSON matches' if meta.exists() else 'check checkpoint provenance manually'


def check():
    import export_herlev_revision_predictions as expert
    import run_herlev_matched_swa as matched
    import run_herlev_remaining_revision as other
    m=load(R/'splits/classify_split_manifest.json')
    ids=[x['rel_image'] for x in m['test']]
    y=np.array([x['merged_label'] for x in m['test']])
    pool={x['rel_image']:x['merged_label'] for x in m['cv_pool']}
    require(len(pool)==733 and len(set(ids))==len(ids)==184 and not set(ids)&pool.keys(),'test vs pool')
    require(np.bincount(y).tolist()==[49,36,99] and m['seed']==42,'holdout')
    require({x['rel_image']:x['merged_label'] for x in m['train']+m['val']}==pool and len(m['train'])==549 and len(m['val'])==184,'PGU split')
    folds=read(R/'splits/folds.csv')
    require([(x['image_id'],int(x['merged_label'])) for x in folds]==list(pool.items()),'CV IDs')
    require(sorted(np.bincount([int(x['validation_fold']) for x in folds]))==[146,146,147,147,147],'CV sizes')
    print('Split OK: 733 CV / 184 test')
    def predictions(p,names):
        rows=read(p)
        require(len(rows)==len(names)*184,p)
        for row in rows:
            valid_row(row,expert.CLASS_LABELS)
        return other.read_reference(p,ids,y,names)
    saved={}
    for p in sorted(R.rglob('*_statistics.json'))+sorted(R.rglob('statistics.json')):
        stats=load(p)
        csvpath=p.with_name(p.name.replace('statistics','predictions').replace('.json','.csv'))
        prob=predictions(csvpath,list(stats['methods']))
        if 'split_seed' in stats:
            result=expert.compute_statistics(y,prob,expert.archived_fold_counts(None,None))
        elif 'swa_minus_last' in stats:
            result=matched.summarize(y,prob)
        else:
            result=other.summarize(y,prob,[k.split('_vs_') for k in stats['comparisons']])
        compare(result,stats,str(p))
        saved[p.parent.name]=prob
        print('OK',p.parent.name,{k:v['correct'] for k,v in result['methods'].items()})
    multi=load(R/'revision_remaining/multiseed_summary.json')
    first={**saved['revision_expert_s42'],**saved['revision_swa_matched_s42']}
    for seed in [42,43,44]:
        stats=multi['by_seed'][str(seed)]
        probs=({k:first[k] for k in stats['methods']} if seed==42 else saved['seed'+str(seed)])
        compare(other.summarize(y,probs,[k.split('_vs_') for k in stats['comparisons']]),stats,'multi')
    for name,data in multi['mean_sd'].items():
        for metric,stat in data.items():
            vals=[multi['by_seed'][str(s)]['methods'][name][metric] for s in (42,43,44)]
            compare(dict(values_s42_s43_s44=vals,mean=np.mean(vals),sd=np.std(vals,ddof=1)),stat,metric)
    for folder in ['validation_check','pgu_original']:
        rows=read(R/folder/'pgu_overlap_per_image.csv')
        require([x['image_id'] for x in rows]==ids,folder)
        for k,stat in load(R/folder/'pgu_overlap_summary.json')['scores'].items():
            vals=[float(x[k]) for x in rows if x[k]]
            compare(dict(n=len(vals),both_masks_empty=184-len(vals),mean=np.mean(vals),sd=np.std(vals,ddof=1)),stat,k)
    print('Multi-seed summaries and both overlap files OK')
    a=load(ROOT/'pgu_ensemble.json')['methods']
    b=load(ROOT/'deploy_gap.json')['variants']
    t10=[a[k]['ensemble_test_acc'] for k in ('resnet_rgb','resnet_rgb_seg','resnet_rgb_seg_gray')]+[load(ROOT/'pgu_gray_swa.json')['ensemble_swa_test_acc']]
    t11=[b[k]['pgu_seg_test_acc'] for k in ('rgb_seg_fold','gray_fold','gray_swa')]
    for key,values in [('table10',t10),('table11',t11)]:
        compare(values,[n/184 for n in COUNTS[key]],key)
        p=R/'pgu_original'/(key+'_predictions.csv')
        if p.exists():
            scores=predictions(p,(['rgb'] if key=='table10' else [])+['one_hot','region_gray','original_swa'])
            require([int((a.argmax(1)==y).sum()) for a in scores.values()]==COUNTS[key],key)
        print(key, 'summary and CSV OK' if p.exists() else 'summary OK (no per-image classification CSV in archive)')
    external()
    path=R/'cccid'/CC
    print('Table 12 summary OK,',external(path) if path.exists() else 'no classification CSV in archive')
    timings=read(R/'timing/inference_times_per_image.csv')
    scenarios=load(R/'timing/inference_benchmark_summary.json')['scenarios']
    require(len(timings)==9*184 and len(scenarios)==9,'timing rows')
    for k,stats in scenarios.items():
        group=[x for x in timings if x['scenario']==k]
        require(len(group)==184 and set(x['image_id'] for x in group)==set(ids),k)
        vals=[float(x['latency_ms']) for x in group]
        compare([np.median(vals),np.quantile(vals,.95)],[stats['median_ms'],stats['p95_ms']],k)
    print('Timing OK: 9 x 184 observations')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--find-cccid',type=Path,help='Read-only search for matching CCCID predictions')
    folder=ap.parse_args().find_cccid
    if folder is None:
        check()
    else:
        require(folder.is_dir(),folder)
        hits=0
        for p in folder.rglob('cccid_external_predictions*.csv'):
            try:
                result=external(p)
            except (ValueError,KeyError,TypeError,IndexError,OSError,csv.Error) as err:
                print('SKIP',p,err)
            else:
                print('CANDIDATE',p,result)
                hits+=1
        print('Candidates:',hits)
        raise SystemExit(0 if hits else 1)
