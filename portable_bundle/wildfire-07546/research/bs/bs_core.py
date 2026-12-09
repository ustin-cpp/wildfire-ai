import numpy as np
import rasterio
from scipy.ndimage import uniform_filter

PATHS={'pre':('sentinel2_pre','_Sentinel-2_pre.tif'),'post':('sentinel2_post','_Sentinel-2_post.tif'),
       'sar_pre':('sentinel1_pre','_Sentinel-1_pre.tif'),'sar_post':('sentinel1_post','_Sentinel-1_post.tif'),
       'aux':('aux','_AUX.tif'),'mask':('masks','_MASK.tif')}
BANDS=('B2','B3','B4','B5','B6','B7','B8A','B11','B12','SCL')
def load(root,cid,labelled=True):
    result={}
    for key,(folder,suffix) in PATHS.items():
        if key=='mask' and not labelled:continue
        with rasterio.open(root/folder/(cid+suffix)) as d:
            a=d.read();expected=BANDS if key in ('pre','post') else ('VV','VH') if key.startswith('sar') else ('dem','slope','landcover') if key=='aux' else ('severity',)
            if d.descriptions!=expected:raise ValueError((cid,key,d.descriptions))
        result[key]=a
    if labelled and not np.isin(result['mask'],[0,1,2,3]).all():raise ValueError('Undefined label handling')
    return result

def nd(a,b):
    return np.divide(a-b,a+b,out=np.full_like(a,np.nan),where=np.abs(a+b)>1e-7)

def features(data):
    arrays=[];names=[]
    def add(name,z):arrays.append(np.asarray(z,np.float32));names.append(name)
    # Pure numerical rescaling of supplied DN, NOT a claim of calibrated reflectance or dB.
    pre=data['pre'][:9].astype(np.float32)/10000;post=data['post'][:9].astype(np.float32)/10000
    for i,name in enumerate(BANDS[:9]):
        add(name+'_pre_scaled_DN',pre[i]);add(name+'_post_scaled_DN',post[i]);add(name+'_delta',post[i]-pre[i])
    indices={}
    for key,z in [('pre',pre),('post',post)]:
        for index,val in [('NBR_proxy',nd(z[6],z[8])),('NDVI_proxy',nd(z[6],z[2])),('NDMI_proxy',nd(z[6],z[7]))]:
            indices[index+'_'+key]=val;add(index+'_'+key,val)
        for cls in range(12):add(f'SCL_{key}_{cls}',data[key][9]==cls)
        add('optical_nonzero_'+key,(data[key][:9]!=0).all(axis=0))
    for index in ['NBR_proxy','NDVI_proxy','NDMI_proxy']:
        delta=indices[index+'_pre']-indices[index+'_post'];add('d'+index,delta)
        good=np.isfinite(delta).astype(np.float64);safe=np.nan_to_num(delta,nan=0).astype(np.float64)
        for window in [3,7]:
            n=uniform_filter(good,window,mode='constant');m=uniform_filter(safe,window,mode='constant')
            m=np.divide(m,n,out=np.full_like(m,np.nan),where=n>0)
            add(f'd{index}_mean_{window}',m);add(f'd{index}_contrast_{window}',delta-m)
    s1=data['sar_pre'].astype(np.float32)/100;s2=data['sar_post'].astype(np.float32)/100
    for i,name in enumerate(['VV','VH']):
        add(name+'_pre_scaled_DN',s1[i]);add(name+'_post_scaled_DN',s2[i]);add(name+'_delta',s2[i]-s1[i])
    add('VV_minus_VH_pre',s1[0]-s1[1]);add('VV_minus_VH_post',s2[0]-s2[1])
    add('dem_raw',data['aux'][0]);add('slope_raw',data['aux'][1])
    for cls in [10,20,30,40,50,60,70,80,90,95,100]:add('landcover_'+str(cls),data['aux'][2]==cls)
    x=np.stack(arrays,axis=-1).reshape(-1,len(names));x[~np.isfinite(x)]=np.nan
    return x,names

def confusion(y,pred):return np.bincount((y.astype(np.int64)*4+pred).ravel(),minlength=16).reshape(4,4)
def metric(cm):
    cm=np.asarray(cm);tp=int(cm[1:,1:].sum());fp=int(cm[0,1:].sum());fn=int(cm[1:,0].sum())
    burn=tp/(tp+fp+fn) if tp+fp+fn else 1.
    ious=[]
    for k in [1,2,3]:
        denom=int(cm[k,:].sum()+cm[:,k].sum()-cm[k,k]);ious.append(float(cm[k,k]/denom) if denom else 1.)
    severity=float(np.mean(ious));return {'IoU_burn':burn,'IoU_severity':ious,'mIoU_sev':severity,
       'BS_score_contribution':.35*burn+.30*severity,'normalized_BS_quality':(.35*burn+.30*severity)/.65,
       'confusion_matrix':cm.tolist()}

def threshold_cms(y,prob,thresholds):
    burned=(1-prob[:,0]).astype(np.float32);severity=1+np.argmax(prob[:,1:],axis=1)
    bins=np.searchsorted(thresholds,burned,side='right')
    hist=np.bincount((bins*12+y.astype(np.int64)*3+severity-1),minlength=(len(thresholds)+1)*12).reshape(-1,4,3)
    suffix=np.cumsum(hist[::-1],axis=0)[::-1];truth=np.bincount(y,minlength=4)
    result=[]
    for j in range(len(thresholds)):
        cm=np.zeros((4,4),np.int64);cm[:,1:]=suffix[j+1];cm[:,0]=truth-cm[:,1:].sum(axis=1);result.append(cm)
    return np.stack(result)
