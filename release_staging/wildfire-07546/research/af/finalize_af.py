"""Final AF fit, grouped OOF threshold and automatic anonymized-test inference."""
import argparse,csv,json,hashlib,platform
from pathlib import Path
from collections import defaultdict
import numpy as np
from catboost import CatBoostClassifier,Pool
import catboost,rasterio,scipy
from af_core import read_chip,features,counts,metrics,encode_rle,decode_rle
from train_baseline import sample_training

CONFIG=dict(iterations=300,depth=6,learning_rate=.08,loss_function='Logloss',random_seed=20260918,
    thread_count=8,l2_leaf_reg=5,nan_mode='Min',allow_writing_files=False,verbose=False)
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def choose_threshold(y,p):
    # An F1 optimum occurs at a positive pixel's score. Avoid a 27M-row index sort.
    positive=np.sort(p[y==1]);assert len(positive)>0
    candidates=np.unique(positive)[::-1];all_scores=np.sort(p)
    tp=len(positive)-np.searchsorted(positive,candidates,side='left')
    predicted=len(p)-np.searchsorted(all_scores,candidates,side='left')
    f1=2*tp/(predicted+len(positive));best=int(np.argmax(f1))
    return float(candidates[best])

def assign(rows,night):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in ['epsg','x_min','y_min','x_max','y_max'])].append(r)
    keys=list(groups);rng=np.random.default_rng(20260920);rng.shuffle(keys);keys.sort(key=lambda k:-len(groups[k]))
    totals=np.array([len(rows),sum(float(r['n_fire_px']) for r in rows),sum(night.values())],float)
    loads=np.zeros((5,3));mapping={}
    for key in keys:
        rs=groups[key];v=np.array([len(rs),sum(float(r['n_fire_px']) for r in rs),sum(night[r['chip_id']] for r in rs)])
        costs=[]
        for fold in range(5):
            trial=loads.copy();trial[fold]+=v;costs.append(((trial/np.maximum(totals/5,1))**2).sum())
        fold=int(np.argmin(costs));loads[fold]+=v
        for r in rs: mapping[r['chip_id']]=(fold,'|'.join(key))
    return mapping

def main():
    p=argparse.ArgumentParser()
    for name in ['train','test','cache','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True);args.cache.mkdir(parents=True,exist_ok=True)
    rows=read_csv(args.train/'meta.csv');assert len(rows)==420 and all(r['kind']=='af' for r in rows)
    night={};names=None
    print('Preparing original training samples and day/night flags',flush=True)
    for i,r in enumerate(rows):
        cid=r['chip_id'];a,b,y=read_chip(args.train,cid);assert int(y.sum())==int(float(r['n_fire_px']))
        night[cid]=bool(np.nanmedian(a[5])>=90);cached=args.cache/(cid+'.npz')
        if not cached.exists():
            x,names=features(a,b);x,ys=sample_training(x,y.ravel(),20260918+int(cid.split('_')[-1]))
            np.savez_compressed(cached,x=x,y=ys,names=np.array(names))
        if (i+1)%100==0:print(f'Prepared {i+1}/420',flush=True)
    mapping=assign(rows,night)
    manifest=[{'chip_id':r['chip_id'],'fold':mapping[r['chip_id']][0],'tile_group':mapping[r['chip_id']][1],
              'night':night[r['chip_id']],'positive_pixels':int(float(r['n_fire_px']))} for r in rows]
    with (out/'oof_splits.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
    summary={str(f):{'chips':sum(r['fold']==f for r in manifest),'positive_pixels':sum(r['positive_pixels'] for r in manifest if r['fold']==f),
             'night_chips':sum(r['fold']==f and r['night'] for r in manifest)} for f in range(5)}
    protocol={'configuration_frozen':CONFIG,'features':'all 70; one global threshold; original background sampling; no HNM',
      'folds':summary,'groups':len({v[1] for v in mapping.values()}),'split_seed':20260920,
      'threshold':'maximize pooled OOF micro-F1; selected before test inference; test labels unavailable',
      'metric_warning':'OOF F1 tuned for threshold and uses all development data, not independent generalization estimate',
      'group_limit':'identical spatial tiles grouped; dates shared across groups and adjacent/overlapping tiles may remain dependent',
      'score_transfer_limit':'OOF models train on 4/5 groups; full-fit score calibration can differ'}
    save(out/'protocol.json',protocol);print(json.dumps(summary),flush=True)
    save(out/'environment.json',{'python':platform.python_version(),'catboost':catboost.__version__,'numpy':np.__version__,'rasterio':rasterio.__version__,'scipy':scipy.__version__})
    def fit(rs):
        xx=[];yy=[];feature_names=None
        for r in rs:
            with np.load(args.cache/(r['chip_id']+'.npz')) as z:
                x=z['x'];y=z['y'];current=z['names'].tolist()
                if feature_names is None:feature_names=current
                assert current==feature_names and x.shape[1]==70
                xx.append(x);yy.append(y)
        x=np.concatenate(xx);y=np.concatenate(yy);del xx,yy
        model=CatBoostClassifier(**CONFIG);model.fit(Pool(x,y,feature_names=feature_names))
        return model,feature_names,{'sample_pixels':len(y),'positive_pixels':int(y.sum())}
    pred_dir=args.cache/'final_oof';pred_dir.mkdir(exist_ok=True)
    all_y=[];all_p=[];chip_order=[]
    for fold in range(5):
        tr=[r for r in rows if mapping[r['chip_id']][0]!=fold];val=[r for r in rows if mapping[r['chip_id']][0]==fold]
        assert {mapping[r['chip_id']][1] for r in tr}.isdisjoint(mapping[r['chip_id']][1] for r in val)
        print(f'OOF {fold+1}/5: fit {len(tr)}, predict {len(val)} chips',flush=True)
        model,names,info=fit(tr);folder=out/'oof_models';folder.mkdir(exist_ok=True);model.save_model(str(folder/f'fold_{fold}.cbm'))
        for r in val:
            cid=r['chip_id'];a,b,y=read_chip(args.train,cid);x,fn=features(a,b);assert fn==names
            scores=model.predict_proba(x,thread_count=8)[:,1].astype(np.float32)
            np.savez_compressed(pred_dir/(cid+'.npz'),probability=scores.reshape(y.shape))
            all_y.append(y.ravel());all_p.append(scores);chip_order.append(cid)
    assert len(set(chip_order))==420
    yy=np.concatenate(all_y);pp=np.concatenate(all_p);del all_y,all_p
    threshold=choose_threshold(yy,pp);oof=counts(yy,pp>=threshold)
    save(out/'threshold.json',{'threshold':threshold,'selected_on':'5-fold grouped OOF over all 420 train chips','oof_metrics_threshold_tuned':oof})
    records=[];offset=0
    for cid in chip_order:
        size=256*256;record={'chip_id':cid,'fold':mapping[cid][0],'night':night[cid],**counts(yy[offset:offset+size],pp[offset:offset+size]>=threshold)}
        records.append(record);offset+=size
    assert offset==len(yy) and sum(r['tp']+r['fn'] for r in records)==9725
    with (out/'oof_per_chip_metrics.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    def aggregate(rs):return {'chips':len(rs),**metrics(*[sum(r[k] for r in rs) for k in ['tp','fp','fn']])}
    save(out/'oof_metrics.json',{'all':oof,'day':aggregate([r for r in records if not r['night']]),'night':aggregate([r for r in records if r['night']]),
                              'folds':{str(f):aggregate([r for r in records if r['fold']==f]) for f in range(5)},'threshold':threshold})
    print('OOF threshold fixed: '+json.dumps({'threshold':threshold,'metrics':oof}),flush=True);del yy,pp
    print('Fitting final model on all 420 chips',flush=True)
    model,names,info=fit(rows);assert info['positive_pixels']==9725
    model.save_model(str(out/'model.cbm'));save(out/'features.json',names);save(out/'training_config.json',{**CONFIG,**info,'chips':420})
    loaded=CatBoostClassifier();loaded.load_model(str(out/'model.cbm'))
    a,b,_=read_chip(args.train,rows[0]['chip_id']);x,_=features(a,b)
    assert np.array_equal(model.predict_proba(x,thread_count=8),loaded.predict_proba(x,thread_count=8))
    # Only anonymized test metadata and supplied raster channels; no coordinate/date extraction.
    test_rows=[r for r in read_csv(args.test/'meta.csv') if r['kind']=='af'];assert len(test_rows)==180
    ids={r['chip_id'] for r in test_rows};assert len(ids)==180
    template=read_csv(args.test/'sample_submission.csv');expected={(r['chip_id'],int(r['class_id'])) for r in template if r['chip_id'] in ids}
    assert expected=={(cid,1) for cid in ids}
    predictions=[];masks={};pixel_counts=[]
    for i,r in enumerate(test_rows):
        cid=r['chip_id'];a,b,_=read_chip(args.test/'af',cid,labelled=False);x,fn=features(a,b);assert fn==names
        scores=loaded.predict_proba(x,thread_count=8)[:,1].astype(np.float32)
        mask=(scores>=threshold).astype(np.uint8).reshape(a.shape[1:]);assert mask.shape==(int(r['height']),int(r['width']))
        encoded=encode_rle(mask);assert np.array_equal(mask,decode_rle(encoded,mask.shape))
        predictions.append((cid,1,encoded));masks[cid]=mask;pixel_counts.append({'chip_id':cid,'predicted_fire_pixels':int(mask.sum())})
        if (i+1)%60==0:print(f'Test AF predicted {i+1}/180',flush=True)
    with (out/'af_predictions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,quoting=csv.QUOTE_NONNUMERIC);w.writerow(['chip_id','class_id','rle']);w.writerows(predictions)
    saved=read_csv(out/'af_predictions.csv')
    assert [(r['chip_id'],int(r['class_id']),r['rle']) for r in saved]==predictions
    assert {(r['chip_id'],int(r['class_id'])) for r in saved}==expected
    np.savez_compressed(out/'af_masks.npz',**masks)
    with np.load(out/'af_masks.npz') as z:
        assert set(z.files)==ids
        for r in saved:assert np.array_equal(z[r['chip_id']],decode_rle(r['rle'],z[r['chip_id']].shape))
    with (out/'test_prediction_counts.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pixel_counts[0]));w.writeheader();w.writerows(pixel_counts)
    save(out/'validation.json',{'oof_chips':420,'oof_groups_disjoint_per_fold':True,'oof_positive_pixels':9725,
        'final_fit_positive_pixels':info['positive_pixels'],'model_reload_exact':True,'test_af_rows':180,
        'template_af_pairs_exact':True,'rle_roundtrip_all_masks':True,'csv_reload_exact':True,'npz_matches_csv':True,
        'test_predicted_positive_pixels':sum(r['predicted_fire_pixels'] for r in pixel_counts),
        'test_nonempty_masks':sum(r['predicted_fire_pixels']>0 for r in pixel_counts),
        'complete_competition_submission':False,'missing_bs_rows':len(template)-len(predictions)})
    save(out/'sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/'model.cbm',out/'af_predictions.csv',out/'af_masks.npz',out/'threshold.json']})
    print('DONE: final model, 180 AF predictions, masks and validation saved.',flush=True)

if __name__=='__main__':main()
