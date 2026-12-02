"""Recompute case-2 features from downloaded original images and frozen splits."""
from pathlib import Path
import argparse,shutil,json
import numpy as np
from common import ROOT,CLASSES,read_rows,safe_path,sha256,extract_features,write_json

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw',type=Path,default=ROOT/'data/raw')
    ap.add_argument('--manifest',type=Path,default=ROOT/'data/pages.csv')
    ap.add_argument('--lock',type=Path,default=ROOT/'data/sources.lock.json')
    ap.add_argument('--output',type=Path,default=ROOT/'work/prepared')
    ap.add_argument('--compare',type=Path,help='Reference NPZ; compare extracted features with atol=1e-10, rtol=0')
    a=ap.parse_args();rows=read_rows(a.manifest)
    vectors=[]
    for row in rows:
        path=safe_path(a.raw,row['path'])
        if not path.is_file():raise FileNotFoundError(f'{path}; run scripts/download_data.py first')
        if sha256(path)!=row['sha256']:raise ValueError('Image SHA256 mismatch: '+str(path))
        vectors.append(extract_features(path))
    X=np.stack(vectors);y=np.asarray([CLASSES.index(r['domain']) for r in rows])
    parts={s:np.asarray([i for i,r in enumerate(rows) if r['split']==s]) for s in ['train','validation','test']}
    if X.shape!=(240,78) or len({r['sha256'] for r in rows})!=240:raise ValueError('Invalid pilot manifest')
    difference=None
    if a.compare:
        with np.load(a.compare,allow_pickle=False) as ref:
            difference=float(np.max(np.abs(X-ref['X'])))
            if not np.allclose(X,ref['X'],atol=1e-10,rtol=0):raise ValueError(f'Feature extraction differs by {difference}; verify Pillow/NumPy versions')
            if not np.array_equal(y,ref['y']) or any(not np.array_equal(ix,ref[s]) for s,ix in parts.items()):raise ValueError('Label/split mismatch')
    a.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output/'features.npz',X=X,y=y,classes=np.asarray(CLASSES),**parts)
    shutil.copyfile(a.manifest,a.output/'pages.csv');shutil.copyfile(a.lock,a.output/'sources.lock.json')
    result=dict(rows=len(rows),features=78,source_hashes_verified=True,max_feature_difference=difference)
    write_json(a.output/'preparation.json',result);print(json.dumps(result))
if __name__=='__main__':main()
