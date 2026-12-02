"""Retrain the frozen E07 recipe on train, use validation for early stopping."""
import argparse,json
from pathlib import Path
import numpy as np
from common import ROOT,CLASSES,load_data,write_json,sha256
from experiments import fit,FEATURES

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data')
    ap.add_argument('--config',type=Path,default=ROOT/'configs/final.json')
    ap.add_argument('--output',type=Path,default=ROOT/'work/train')
    a=ap.parse_args();cfg=json.loads(a.config.read_text(encoding='utf-8'))
    X,y,parts,_=load_data(a.data);tr,va=parts['train'],parts['validation']
    cols=np.asarray(FEATURES[cfg['feature_set']]);xx=X[:,cols]
    mean=xx[tr].mean(0) if cfg['standardize'] else np.zeros(len(cols))
    std=xx[tr].std(0) if cfg['standardize'] else np.ones(len(cols));std[std<1e-8]=1
    xx=(xx-mean)/std
    w,b,info=fit(xx[tr],y[tr],xx[va],y[va],cfg,cfg['seed'])
    a.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output/'model.npz',w=w,b=b,mean=mean,std=std,columns=cols,classes=np.asarray(CLASSES))
    write_json(a.output/'training.json',dict(config=cfg,**info,data_sha256=sha256(a.data/'features.npz'),test_used_for_training=False))
    print(json.dumps(dict(model=str(a.output/'model.npz'),best_epoch=info['best_epoch'],validation=info['validation']),ensure_ascii=False))
if __name__=='__main__':main()
