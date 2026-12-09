"""Reproducible first AF baseline: fixed spatial and temporal holdouts."""
import argparse,csv,json,time,platform
from pathlib import Path
from collections import Counter
import numpy as np
from rasterio.warp import transform_bounds
from catboost import CatBoostClassifier, Pool
import catboost,scipy,rasterio
from af_core import read_chip,features,counts,select_threshold,metrics

def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def make_splits(rows):
    result=[]
    for r in rows:
        bounds=transform_bounds(f"EPSG:{int(float(r['epsg']))}",'EPSG:4326',
                                *[float(r[k]) for k in ['x_min','y_min','x_max','y_max']],densify_pts=41)
        spatial=('train' if bounds[3]<=49.0 else
                 'calibration' if bounds[1]>=49.05 and bounds[3]<=51.2 else
                 'holdout' if bounds[1]>=51.25 else 'buffer')
        year=int(r['acq_datetime'][:4])
        temporal='train' if year<=2022 else 'calibration' if year==2023 else 'holdout'
        result.append(dict(chip_id=r['chip_id'],spatial=spatial,temporal=temporal,
                           year=year,latitude_min=bounds[1],latitude_max=bounds[3]))
    return result

def sample_training_indices(x,y,seed):
    rng=np.random.default_rng(seed)
    positive=np.flatnonzero(y==1); negative=np.flatnonzero(y==0)
    uniform=rng.choice(negative,min(1536,len(negative)),replace=False)
    hard=[]
    # No labels from calibration/holdout are used for training or hard-negative selection.
    for column in [3,24]:
        # I4 and I4-I5; asserted feature order in main.
        score=np.nan_to_num(x[negative,column],nan=-np.inf)
        n=min(256,len(negative))
        hard.append(negative[np.argpartition(score,-n)[-n:]])
    selected=np.unique(np.concatenate([positive,uniform,*hard]))
    return selected

def sample_training(x,y,seed):
    selected=sample_training_indices(x,y,seed)
    return x[selected],y[selected]

def evaluate_set(model, rows, root, predictions, label):
    yy=[]; pp=[]; records=[]
    for i,r in enumerate(rows):
        cid=r['chip_id']; a,b,y=read_chip(root,cid)
        x,names=features(a,b)
        p=model.predict_proba(x,thread_count=8)[:,1].astype(np.float32).reshape(y.shape)
        np.savez_compressed(predictions/f'{cid}.npz',probability=p)
        yy.append(y.ravel()); pp.append(p.ravel())
        records.append({'chip_id':cid,'satellite':r['satellite'],
                        'night':bool(np.nanmedian(a[5])>=90),'n_fire':int(y.sum()),
                        'missing_thermal':~np.isfinite(a[3:5]).all(axis=0),
                        'invalid':a[7]<=0,'y':y,'p':p})
        if (i+1)%25==0: print(f'{label}: predicted {i+1}/{len(rows)}',flush=True)
    return np.concatenate(yy),np.concatenate(pp),records

def breakdown(records,threshold):
    result={}
    groups={'all':records,'day':[r for r in records if not r['night']],
            'night':[r for r in records if r['night']],
            **{s:[r for r in records if r['satellite']==s] for s in sorted(set(r['satellite'] for r in records))}}
    for name,items in groups.items():
        if not items: continue
        cs=[counts(r['y'],r['p']>=threshold) for r in items]
        result[name]={'chips':len(items),**metrics(*[sum(c[k] for c in cs) for k in ['tp','fp','fn']])}
    negatives=[r for r in records if r['n_fire']==0]
    result['negative_chips']={'chips':len(negatives),
         'false_positive_pixels':sum(int((r['p']>=threshold).sum()) for r in negatives),
         'chips_with_false_alarm':sum(bool((r['p']>=threshold).any()) for r in negatives)}
    for name in ['invalid','missing_thermal']:
        yy=np.concatenate([r['y'][r[name]] for r in records]); pp=np.concatenate([r['p'][r[name]] for r in records])
        result[name]={'pixels':len(yy),**counts(yy,pp>=threshold)}
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--experiment',choices=['all','spatial','temporal'],default='all')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); args.cache.mkdir(parents=True,exist_ok=True)
    with (args.data/'meta.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert len({r['chip_id'] for r in rows})==len(rows)
    splits=make_splits(rows); split_map={r['chip_id']:r for r in splits}
    with (args.output/'splits.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(splits[0]));writer.writeheader();writer.writerows(splits)
    save_json(args.output/'environment.json',{'python':platform.python_version(),'numpy':np.__version__,
        'catboost':catboost.__version__,'scipy':scipy.__version__,'rasterio':rasterio.__version__})
    summary={exp:{part:{'chips':sum(s[exp]==part for s in splits),
                        'positive_pixels':sum(int(float(r['n_fire_px'])) for r,s in zip(rows,splits) if s[exp]==part)}
                  for part in ['train','calibration','holdout','buffer']} for exp in ['spatial','temporal']}
    save_json(args.output/'split_summary.json',summary); print(json.dumps(summary),flush=True)
    experiments=['spatial','temporal'] if args.experiment=='all' else [args.experiment]
    for exp in experiments:
        start=time.monotonic(); out=args.output/exp;out.mkdir(exist_ok=True)
        sets={part:[r for r in rows if split_map[r['chip_id']][exp]==part] for part in ['train','calibration','holdout']}
        xx=[];yy=[]
        for i,r in enumerate(sets['train']):
            cache=args.cache/(r['chip_id']+'.npz')
            if cache.exists():
                with np.load(cache) as z: x=z['x']; y=z['y'];names=z['names'].tolist()
            else:
                a,b,mask=read_chip(args.data,r['chip_id']);full,names=features(a,b)
                assert names[3]=='I4' and names[24]=='I4_minus_I5',names
                x,y=sample_training(full,mask.ravel(),20260918+int(r['chip_id'].split('_')[-1]))
                np.savez_compressed(cache,x=x,y=y,names=np.array(names))
            xx.append(x);yy.append(y)
            if (i+1)%50==0: print(f'{exp}: sampled {i+1}/{len(sets["train"])}',flush=True)
        x=np.concatenate(xx);y=np.concatenate(yy);del xx,yy
        save_json(out/'features.json',names)
        config=dict(iterations=300,depth=6,learning_rate=0.08,loss_function='Logloss',
                    random_seed=20260918,thread_count=8,l2_leaf_reg=5,
                    nan_mode='Min',allow_writing_files=False,verbose=100)
        save_json(out/'training_config.json',{**config,'sample_pixels':len(y),'sample_positives':int(y.sum()),
                   'random_background_per_chip':1536,'hard_background_per_score':256,'class_weights':None})
        print(f'{exp}: fitting {x.shape}, positives={y.sum()}',flush=True)
        model=CatBoostClassifier(**config);model.fit(Pool(x,y,feature_names=names))
        model.save_model(str(out/'model.cbm'));del x,y
        save_json(out/'feature_importance.json',sorted(zip(names,model.feature_importances_.tolist()),key=lambda z:-z[1]))
        pred_dir=args.cache/(exp+'_predictions');pred_dir.mkdir(exist_ok=True)
        yc,pc,rc=evaluate_set(model,sets['calibration'],args.data,pred_dir,exp+' calibration')
        threshold=select_threshold(yc,pc)
        calibration=counts(yc,pc>=threshold)
        # Freeze threshold before evaluating holdout.
        save_json(out/'threshold.json',{'threshold':threshold,'selected_on':'calibration','calibration_metrics':calibration})
        del yc,pc
        yh,ph,rh=evaluate_set(model,sets['holdout'],args.data,pred_dir,exp+' holdout')
        result={'experiment':exp,'threshold':threshold,'calibration':calibration,
                'holdout':counts(yh,ph>=threshold),'breakdown':breakdown(rh,threshold),
                'elapsed_seconds':time.monotonic()-start,
                'scoring_policy':'All pixels included, including valid=0 and missing thermal values; no hard output gate.'}
        per_chip=[{'chip_id':r['chip_id'],'partition':part,'n_fire':r['n_fire'],
                   **counts(r['y'],r['p']>=threshold)} for part,recs in [('calibration',rc),('holdout',rh)] for r in recs]
        with (out/'per_chip_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(per_chip[0]));w.writeheader();w.writerows(per_chip)
        save_json(out/'metrics.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__': main()
