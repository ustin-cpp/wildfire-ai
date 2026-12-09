"""One prespecified comparison: original BS sampling vs four times more background."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from catboost import CatBoostClassifier,Pool
from bs_core import load,features,metric,confusion,threshold_cms

def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def samples(y,seed):
    rng=np.random.default_rng(seed);parts=[]
    for cls in range(4):
        ids=np.flatnonzero(y==cls);parts.append(rng.choice(ids,min(1024,len(ids)),replace=False))
    original=np.sort(np.concatenate(parts))
    available=np.flatnonzero(y==0);remaining=np.setdiff1d(available,parts[0],assume_unique=True)
    rng2=np.random.default_rng(seed+1000000);extra=rng2.choice(remaining,min(3072,len(remaining)),replace=False)
    expanded=np.sort(np.r_[original,extra]);is_base=np.isin(expanded,original)
    assert np.array_equal(expanded[is_base],original) and len(np.unique(expanded))==len(expanded)
    assert (y[expanded[~is_base]]==0).all()
    return expanded,is_base

def assignment(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r['date_post']].append(r)
    keys=list(grouped);rng=np.random.default_rng(20260922);rng.shuffle(keys);keys.sort(key=lambda k:-len(grouped[k]))
    totals=np.array([len(rows),*[sum(float(r[f'sev{k}_px']) for r in rows) for k in [1,2,3]]])
    loads=np.zeros((4,4));result={}
    for key in keys:
        rs=grouped[key];v=np.array([len(rs),*[sum(float(r[f'sev{k}_px']) for r in rs) for k in [1,2,3]]])
        costs=[]
        for fold in range(4):
            trial=loads.copy();trial[fold]+=v;costs.append(((trial/np.maximum(totals/4,1))**2).sum())
        fold=int(np.argmin(costs));loads[fold]+=v
        for r in rs:result[r['chip_id']]=(fold,key)
    return result

def extended(cm):
    result=metric(cm);cm=np.asarray(cm);tp=int(cm[1:,1:].sum());fp=int(cm[0,1:].sum());fn=int(cm[1:,0].sum())
    result.update({'burn_TP':tp,'burn_FP':fp,'burn_FN':fn,'true_area_ha':(tp+fn)*.04,'predicted_area_ha':(tp+fp)*.04,
                   'burn_precision':tp/(tp+fp) if tp+fp else 1.,'burn_recall':tp/(tp+fn) if tp+fn else 1.})
    return result

def main():
    p=argparse.ArgumentParser()
    for name in ['data','baseline','cache','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True);args.cache.mkdir(parents=True,exist_ok=True)
    with (args.baseline/'results/splits.csv').open() as f:prior=list(csv.DictReader(f))
    allowed={r['chip_id'] for r in prior if r['split']=='train'}
    with (args.data/'meta.csv').open(encoding='utf-8-sig') as f:rows=[r for r in csv.DictReader(f) if r['chip_id'] in allowed]
    assert len(rows)==124 and {r['chip_id'] for r in rows}==allowed
    mapping=assignment(rows)
    for event in {r['fire_event_id'] for r in rows}:assert len({mapping[r['chip_id']][0] for r in rows if r['fire_event_id']==event})==1
    manifest=[{'chip_id':r['chip_id'],'event':r['fire_event_id'],'post_date_group':mapping[r['chip_id']][1],'fold':mapping[r['chip_id']][0]} for r in rows]
    with (out/'inner_splits.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
    thresholds=np.arange(.05,1,.05,dtype=np.float32)
    config=dict(iterations=250,depth=6,learning_rate=.08,loss_function='MultiClass',random_seed=20260921,
                thread_count=8,l2_leaf_reg=5,nan_mode='Min',allow_writing_files=False,verbose=False)
    protocol={'data':'only 124 original BS training chips from 2019-2022; previous calibration/holdout and test excluded',
        'grouping':'same optical post date stays together; distinct events; not a geographic holdout',
        'group_count':len({v[1] for v in mapping.values()}),'rotations':'evaluate fold k; calibrate fold (k+1)%4; train remaining two',
        'variants':{'baseline':'up to 1024 pixels per class per training chip','more_background':'same pixels plus up to 3072 additional class-0 pixels per chip'},
        'features':'same 95 features; no changes to masks or cloud handling','model':config,
        'threshold_grid':thresholds.tolist(),'objective':'.35 IoU_burn + .30 mIoU_sev',
        'candidate_rule':'positive pooled objective delta; improvement >=3/4 rotations; paired post-date-group bootstrap CI95 lower bound >0',
        'limitation':'bootstrap conditional on trained models; nearby dates/areas may remain correlated'}
    save(out/'protocol.json',protocol)
    for i,r in enumerate(rows):
        cid=r['chip_id'];cached=args.cache/(cid+'.npz')
        if not cached.exists():
            d=load(args.data,cid);x,names=features(d);y=d['mask'][0].ravel();idx,is_base=samples(y,20260921+int(cid.split('_')[-1]))
            np.savez_compressed(cached,x=x[idx],y=y[idx],is_base=is_base,names=np.array(names))
        if (i+1)%30==0:print(f'Prepared paired samples {i+1}/124',flush=True)
    records=[];fold_results=[]
    for fold in range(4):
        cal=(fold+1)%4;sets={part:[r['chip_id'] for r in rows if (mapping[r['chip_id']][0] not in [fold,cal] if part=='train' else mapping[r['chip_id']][0]==(cal if part=='calibration' else fold))] for part in ['train','calibration','evaluation']}
        assert {mapping[c][1] for c in sets['train']}.isdisjoint(mapping[c][1] for c in sets['calibration']+sets['evaluation'])
        models={};folder=out/f'rotation_{fold}';folder.mkdir(exist_ok=True)
        for variant in ['baseline','more_background']:
            xx=[];yy=[]
            for cid in sets['train']:
                with np.load(args.cache/(cid+'.npz')) as z:
                    mask=z['is_base'] if variant=='baseline' else np.ones(len(z['y']),bool)
                    xx.append(z['x'][mask]);yy.append(z['y'][mask]);names=z['names'].tolist()
            x=np.concatenate(xx);y=np.concatenate(yy);del xx,yy
            target=folder/variant;target.mkdir(exist_ok=True)
            save(target/'training_summary.json',{'chips':len(sets['train']),'class_counts':np.bincount(y,minlength=4).tolist(),'features':len(names)})
            print(f'rotation {fold}: fit {variant}, {len(sets["train"])} chips, {len(y)} samples',flush=True)
            model=CatBoostClassifier(**config);model.fit(Pool(x,y,feature_names=names));assert np.array_equal(model.classes_,np.arange(4))
            models[variant]=model;model.save_model(str(target/'model.cbm'));save(target/'features.json',names);del x,y
        sums={v:np.zeros((len(thresholds),4,4),np.int64) for v in models}
        for cid in sets['calibration']:
            d=load(args.data,cid);x,fn=features(d);assert fn==names;y=d['mask'][0].ravel()
            for variant,model in models.items():
                prob=model.predict_proba(x,thread_count=8).astype(np.float32);sums[variant]+=threshold_cms(y,prob,thresholds)
        chosen={}
        for variant,cm in sums.items():
            best=int(np.argmax([metric(c)['BS_score_contribution'] for c in cm]));chosen[variant]=float(thresholds[best])
            save(folder/variant/'threshold.json',{'threshold':chosen[variant],'selected_on':'inner calibration','calibration':metric(cm[best])})
        local=[]
        for cid in sets['evaluation']:
            d=load(args.data,cid);x,_=features(d);y=d['mask'][0].ravel();rec={'chip_id':cid,'fold':fold,'group':mapping[cid][1]}
            for variant,model in models.items():
                prob=model.predict_proba(x,thread_count=8).astype(np.float32)
                pred=np.where(1-prob[:,0]>=chosen[variant],1+np.argmax(prob[:,1:],axis=1),0).astype(np.uint8)
                rec[variant]=confusion(y,pred).tolist()
            local.append(rec)
        result={'fold':fold,'split_sizes':{k:len(v) for k,v in sets.items()},'thresholds':chosen}
        for variant in models:result[variant]=extended(np.sum([r[variant] for r in local],axis=0))
        result['delta_objective']=result['more_background']['BS_score_contribution']-result['baseline']['BS_score_contribution']
        save(folder/'comparison.json',result);fold_results.append(result);records.extend(local);print(json.dumps(result),flush=True)
    assert len(records)==124 and {r['chip_id'] for r in records}==allowed
    save(out/'per_chip_confusions.json',records)
    result={'rotations':fold_results,'positive_rotations':sum(r['delta_objective']>0 for r in fold_results)}
    for variant in ['baseline','more_background']:result[variant]=extended(np.sum([r[variant] for r in records],axis=0))
    keys=sorted({r['group'] for r in records});arr=[]
    for group in keys:arr.append([np.sum([r[v] for r in records if r['group']==group],axis=0) for v in ['baseline','more_background']])
    arr=np.array(arr);rng=np.random.default_rng(20260922);draws=rng.integers(0,len(keys),(5000,len(keys)));sums=arr[draws].sum(axis=1)
    delta=np.array([metric(c[1])['BS_score_contribution']-metric(c[0])['BS_score_contribution'] for c in sums])
    result['delta_objective']=result['more_background']['BS_score_contribution']-result['baseline']['BS_score_contribution']
    result['delta_objective_ci95']=np.quantile(delta,[.025,.975]).tolist()
    result['candidate']=bool(result['delta_objective']>0 and result['positive_rotations']>=3 and result['delta_objective_ci95'][0]>0)
    save(out/'comparison.json',result);print('FINAL '+json.dumps({k:v for k,v in result.items() if k!='rotations'}),flush=True)

if __name__=='__main__':main()
