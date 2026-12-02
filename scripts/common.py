"""Shared feature extraction, validation and inference. NumPy + Pillow only."""
from pathlib import Path
import csv, hashlib, json, math, os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CLASSES=['YAT19','Peter','School','OldPrint']

def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def read_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_csv(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('No rows to write')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def extract_features(path):
    # Exact case-2 recipe; intentionally preserve the original square resize.
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        image=ImageOps.exif_transpose(image).convert('RGB');width,height=image.size
        a=np.asarray(image.resize((256,256),Image.Resampling.BILINEAR),dtype=np.float64)/255
    g=.299*a[:,:,0]+.587*a[:,:,1]+.114*a[:,:,2]
    v=list(np.histogram(g,bins=16,range=(0,1))[0]/g.size)
    v += [g.mean(),g.std(),*[(g<t).mean() for t in [.25,.5,.75]],np.abs(np.diff(g,axis=1)).mean(),np.abs(np.diff(g,axis=0)).mean()]
    v += [g[i*64:(i+1)*64,j*64:(j+1)*64].mean() for i in range(4) for j in range(4)]
    for profile in [g.mean(axis=1),g.mean(axis=0)]:v += [p.mean() for p in np.array_split(profile,16)]
    v += [math.log(width/height),*a.mean(axis=(0,1)),*a.std(axis=(0,1))]
    out=np.asarray(v,dtype=np.float64)
    if out.shape!=(78,) or not np.isfinite(out).all():raise ValueError('Invalid image features')
    return out

def safe_path(root, name):
    root=Path(root).resolve();p=(root/name).resolve()
    if not p.is_relative_to(root):raise ValueError('Path escapes requested root')
    return p

def load_data(directory):
    directory=Path(directory)
    with np.load(directory/'features.npz',allow_pickle=False) as f:
        X,y=f['X'].copy(),f['y'].copy();parts={s:f[s].copy() for s in ['train','validation','test']}
        if f['classes'].tolist()!=CLASSES:raise ValueError('Class order mismatch')
    rows=read_rows(directory/'pages.csv')
    if X.shape!=(240,78) or y.shape!=(240,) or len(rows)!=240 or not np.isfinite(X).all():raise ValueError('Data shape or finiteness mismatch')
    if not np.issubdtype(y.dtype,np.integer) or ((y<0)|(y>=4)).any():raise ValueError('Invalid labels')
    indices=np.concatenate(list(parts.values()))
    if not np.issubdtype(indices.dtype,np.integer) or sorted(indices.tolist())!=list(range(240)):raise ValueError('Overlapping, missing or invalid split indices')
    if len({r['sha256'] for r in rows})!=240:raise ValueError('Duplicate source hashes')
    if len({r['path'] for r in rows})!=240:raise ValueError('Duplicate local paths')
    for split,ix in parts.items():
        if len(ix)==0:raise ValueError('Empty split')
        for i in ix:
            if rows[i]['split']!=split or rows[i]['domain']!=CLASSES[int(y[i])]:raise ValueError('Manifest and NPZ are misaligned')
            safe_path(directory,rows[i]['path'])
    return X,y,parts,rows

def load_model(path):
    with np.load(path,allow_pickle=False) as f:m={k:f[k].copy() for k in f.files}
    for key in ['w','b','mean','std','columns','classes']:
        if key not in m:raise ValueError('Missing checkpoint key: '+key)
    cols=m['columns'];n=len(cols)
    if m['classes'].tolist()!=CLASSES or m['w'].shape!=(n,4) or m['b'].shape!=(4,) or m['mean'].shape!=(n,) or m['std'].shape!=(n,):raise ValueError('Checkpoint shape/class mismatch')
    if not np.issubdtype(cols.dtype,np.integer) or len(set(cols.tolist()))!=n or ((cols<0)|(cols>=78)).any():raise ValueError('Invalid feature columns')
    if not all(np.isfinite(m[k]).all() for k in ['w','b','mean','std']) or (m['std']<=0).any():raise ValueError('Invalid model numbers')
    return m

def predict(X,m):
    X=np.asarray(X,dtype=np.float64)
    if X.ndim!=2 or X.shape[1]!=78 or not np.isfinite(X).all():raise ValueError('Expected finite Nx78 features')
    z=((X[:,m['columns']]-m['mean'])/m['std'])@m['w']+m['b']
    z-=z.max(axis=1,keepdims=True);p=np.exp(z);p/=p.sum(axis=1,keepdims=True)
    return p
