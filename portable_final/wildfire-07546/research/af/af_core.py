"""AF features, metrics and row-major RLE. No geolocation is used in features."""
import numpy as np
from scipy.ndimage import uniform_filter
import rasterio

VIIRS_NAMES = ('I1','I2','I3','I4','I5','solar_zenith','sensor_zenith','valid')
AUX_NAMES = ('landcover','dem','t2m','rh2m','wind_speed')

def read_chip(root, chip_id, labelled=True):
    with rasterio.open(root/'viirs'/f'{chip_id}_VIIRS_I1-I5.tif') as d:
        if d.descriptions != VIIRS_NAMES:
            raise ValueError(f'Unexpected VIIRS bands: {d.descriptions}')
        a = d.read().astype(np.float32)
    with rasterio.open(root/'aux'/f'{chip_id}_AUX.tif') as d:
        if d.descriptions != AUX_NAMES:
            raise ValueError(f'Unexpected AUX bands: {d.descriptions}')
        b = d.read().astype(np.float32)
    if a.shape[1:] != b.shape[1:]:
        raise ValueError('Raster shape mismatch')
    y = None
    if labelled:
        with rasterio.open(root/'masks'/f'{chip_id}_MASK.tif') as d:
            y = d.read(1)
        if not np.isin(y, [0,1]).all():
            raise ValueError('Label contains values other than 0/1; decide scoring policy first')
    return a, b, y

def features(a, b):
    a = a.copy()
    night = a[5] >= 90
    a[:3, night] = np.nan
    arrays, names = [], []
    def add(name, x):
        arrays.append(np.asarray(x, dtype=np.float32)); names.append(name)
    for i, name in enumerate(VIIRS_NAMES): add(name, a[i])
    # One-hot landcover: category codes are not an ordered numeric scale.
    for value in [10,20,30,40,50,60,70,80,90,95,100]:
        add(f'landcover_{value}', b[0] == value)
    add('landcover_missing', ~np.isfinite(b[0]))
    for i in range(1,5): add(AUX_NAMES[i], b[i])
    delta = a[3] - a[4]
    add('I4_minus_I5', delta)
    denom = a[1] + a[0]
    add('NDVI', np.divide(a[1]-a[0], denom, out=np.full_like(denom,np.nan), where=np.abs(denom)>1e-6))
    add('night', night)
    add('optical_available', np.isfinite(a[:3]).all(axis=0))
    add('thermal_available', np.isfinite(a[3:5]).all(axis=0))
    add('geometry_available', np.isfinite(a[5:7]).all(axis=0))
    add('weather_available', np.isfinite(b[2:]).all(axis=0))
    # Centre-excluded statistics; zero padding denotes absent neighbours, not zero temperature.
    for name, z in [('I4', a[3]), ('I5', a[4]), ('delta',delta)]:
        available = np.isfinite(z) & (a[7] > 0)
        safe = np.where(available,z,0).astype(np.float64)
        ok = available.astype(np.float64)
        for size in (5,11,21):
            count = uniform_filter(ok,size,mode='constant',cval=0)*size**2-ok
            sums = uniform_filter(safe,size,mode='constant',cval=0)*size**2-safe
            squares = uniform_filter(safe*safe,size,mode='constant',cval=0)*size**2-safe*safe
            mean = np.divide(sums,count,out=np.full_like(sums,np.nan),where=count>0.5)
            var = np.divide(squares,count,out=np.full_like(sums,np.nan),where=count>0.5)-mean*mean
            std = np.sqrt(np.maximum(var,0))
            add(f'{name}_mean_{size}',mean)
            add(f'{name}_std_{size}',std)
            add(f'{name}_contrast_{size}',z-mean)
            add(f'{name}_zscore_{size}',(z-mean)/np.maximum(std,1.0))
            if name=='I4': add(f'background_fraction_{size}',count/(size**2-1))
    x = np.stack(arrays,axis=-1).reshape(-1,len(names))
    x[~np.isfinite(x)] = np.nan
    return x, names

def counts(y, pred):
    y=np.asarray(y,dtype=bool); pred=np.asarray(pred,dtype=bool)
    tp=int((y&pred).sum()); fp=int((~y&pred).sum()); fn=int((y&~pred).sum())
    return metrics(tp,fp,fn)

def metrics(tp,fp,fn):
    return {'tp':tp,'fp':fp,'fn':fn,
            'precision':tp/(tp+fp) if tp+fp else (1.0 if fn==0 else 0.0),
            'recall':tp/(tp+fn) if tp+fn else 1.0,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.0}

def select_threshold(y,p):
    # Exact sweep over distinct scores. Ties are included together for p >= threshold.
    order=np.argsort(-p,kind='stable'); scores=p[order]; target=y[order]
    ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    tp=np.cumsum(target,dtype=np.int64)[ends]; n=ends+1; positives=int(y.sum())
    f1=2*tp/(n+positives)
    best=int(np.argmax(f1))
    if positives==0: return float(np.nextafter(float(scores[0]),np.inf))
    return float(scores[ends[best]])

def encode_rle(mask):
    flat=np.asarray(mask,dtype=np.uint8).reshape(-1,order='C')
    if not np.isin(flat,[0,1]).all(): raise ValueError('Nonbinary mask')
    transitions=np.flatnonzero(np.diff(np.r_[0,flat,0].astype(np.int16)))
    return ' '.join(str(int(x)) for pair in zip(transitions[::2]+1,transitions[1::2]-transitions[::2]) for x in pair)

def decode_rle(text,shape):
    flat=np.zeros(int(np.prod(shape)),dtype=np.uint8)
    values=[int(v) for v in text.split()]
    if len(values)%2: raise ValueError('Odd RLE length')
    previous_end=-1
    for start,length in zip(values[::2],values[1::2]):
        offset=start-1
        if offset<0 or length<=0 or offset+length>flat.size or offset<=previous_end:
            raise ValueError('Invalid, overlapping or touching runs')
        flat[offset:offset+length]=1; previous_end=offset+length
    return flat.reshape(shape)
