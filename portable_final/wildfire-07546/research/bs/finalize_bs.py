import csv,json
from pathlib import Path
import numpy as np
from catboost import CatBoostClassifier,Pool
from bs_core import load,features,metric,threshold_cms
from background_experiment import assignment,samples

DATA=Path(r'C:\Users\tevto\OneDrive\Desktop\ITSLab\Мониторинг DATA\fire-train-renamed\train\bs')
OUT=Path('outputs/bs-final-v1');OUT.mkdir(exist_ok=True)
CACHE=Path('work/bs_final_cache');CACHE.mkdir(exist_ok=True)
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def main():
    rows=list(csv.DictReader((DATA/'meta.csv').open(encoding='utf-8-sig')));assert len(rows)==224
    mapping=assignment(rows)
    for event in {r['fire_event_id'] for r in rows}:
        assert event and len({mapping[r['chip_id']][0] for r in rows if r['fire_event_id']==event})==1
    manifest=[dict(chip_id=r['chip_id'],event=r['fire_event_id'],post_date_group=mapping[r['chip_id']][1],fold=mapping[r['chip_id']][0]) for r in rows]
    with (OUT/'oof_splits.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
    config=dict(iterations=250,depth=6,learning_rate=.08,loss_function='MultiClass',random_seed=20260921,thread_count=8,l2_leaf_reg=5,nan_mode='Min',allow_writing_files=False,verbose=False)
    thresholds=np.arange(.05,1,.05,dtype=np.float32)
    save(OUT/'protocol.json',dict(model=config,features=95,sampling='unchanged up to 1024 per class per chip',
        oof='4 folds grouped by post date and checked by event, all 224 labelled chips; full-chip evaluation',
        threshold_selection='maximize pooled OOF .35 IoU_burn + .30 mIoU_sev, fixed grid .05-.95',
        limitation='OOF threshold-tuned estimates are not independent validation; no longer a holdout after final training on all labels; no geographic grouping',
        postprocessing='none; no cloud masking or component removal',test='used only after threshold frozen'))
    for i,r in enumerate(rows):
        cid=r['chip_id'];p=CACHE/(cid+'.npz')
        if not p.exists():
            old=Path('work/bs_background_cache')/(cid+'.npz')
            if old.exists():
                with np.load(old) as z:np.savez_compressed(p,x=z['x'][z['is_base']],y=z['y'][z['is_base']],names=z['names'])
            else:
                d=load(DATA,cid);x,names=features(d);y=d['mask'][0].ravel();idx,base=samples(y,20260921+int(cid.split('_')[-1]));idx=idx[base]
                np.savez_compressed(p,x=x[idx],y=y[idx],names=np.array(names))
        if (i+1)%40==0:print(f'Samples {i+1}/224',flush=True)
    def fit(ids,folder):
        folder.mkdir(exist_ok=True);xx=[];yy=[]
        for cid in ids:
            with np.load(CACHE/(cid+'.npz')) as z:xx.append(z['x']);yy.append(z['y']);names=z['names'].tolist()
        x=np.concatenate(xx);y=np.concatenate(yy);del xx,yy
        save(folder/'training_summary.json',dict(chips=len(ids),sample_pixels=len(y),class_counts=np.bincount(y,minlength=4).tolist(),features=len(names)))
        model=CatBoostClassifier(**config)
        if (folder/'model.cbm').exists():model.load_model(str(folder/'model.cbm'))
        else:model.fit(Pool(x,y,feature_names=names));model.save_model(str(folder/'model.cbm'))
        assert model.feature_names_==names and np.array_equal(model.classes_,[0,1,2,3]);save(folder/'features.json',names)
        return model
    total=np.zeros((len(thresholds),4,4),np.int64)
    for fold in range(4):
        folder=OUT/f'oof_{fold}';folder.mkdir(exist_ok=True)
        if (folder/'threshold_cms.npy').exists():cms=np.load(folder/'threshold_cms.npy')
        else:
            train=[r['chip_id'] for r in manifest if r['fold']!=fold];ev=[r['chip_id'] for r in manifest if r['fold']==fold]
            assert {mapping[c][1] for c in train}.isdisjoint(mapping[c][1] for c in ev)
            print(f'OOF {fold}: train {len(train)}, predict {len(ev)}',flush=True);model=fit(train,folder)
            cms=np.zeros_like(total)
            for i,cid in enumerate(ev):
                d=load(DATA,cid);x,names=features(d);assert names==model.feature_names_
                p=model.predict_proba(x,thread_count=8).astype(np.float32);cms+=threshold_cms(d['mask'][0].ravel(),p,thresholds)
                if (i+1)%20==0:print(f'OOF {fold} predicted {i+1}/{len(ev)}',flush=True)
            np.save(folder/'threshold_cms.npy',cms);del model
        total+=cms
    assert all(cm.sum()==224*512*512 for cm in total)
    best=int(np.argmax([metric(cm)['BS_score_contribution'] for cm in total]));threshold=float(thresholds[best])
    save(OUT/'calibration_curve.json',[dict(threshold=float(t),**metric(cm)) for t,cm in zip(thresholds,total)])
    save(OUT/'threshold.json',dict(threshold=threshold,selected_on='4-fold grouped OOF over all 224 labelled chips',oof_metrics_threshold_tuned=metric(total[best]),independent_validation=False))
    print(f'Threshold frozen {threshold:.2f}; fit all 224',flush=True)
    fit([r['chip_id'] for r in rows],OUT)
    print('FINAL '+json.dumps(json.loads((OUT/'threshold.json').read_text())),flush=True)
if __name__=='__main__':main()
