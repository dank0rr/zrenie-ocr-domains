"""Predict source class for one full-page image, or a feature matrix."""
import argparse,json
from pathlib import Path
import numpy as np
from common import ROOT,CLASSES,extract_features,load_model,predict,write_json

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--image',type=Path);source.add_argument('--features',type=Path)
    ap.add_argument('--split',choices=['all','train','validation','test'],default='test')
    ap.add_argument('--model',type=Path,default=ROOT/'models/final_model.npz')
    ap.add_argument('--output',type=Path)
    a=ap.parse_args();m=load_model(a.model)
    if a.image:
        X=extract_features(a.image)[None,:];ids=[str(a.image)]
    else:
        with np.load(a.features,allow_pickle=False) as f:
            ix=np.arange(len(f['X'])) if a.split=='all' else f[a.split]
            X=f['X'][ix];ids=[str(i) for i in ix]
    p=predict(X,m)
    result=dict(task='page_source_classification',confidence_calibrated=False,results=[dict(id=i,predicted_domain=CLASSES[int(row.argmax())],max_softmax=float(row.max()),probabilities={c:float(row[j]) for j,c in enumerate(CLASSES)}) for i,row in zip(ids,p)])
    if a.output:write_json(a.output,result)
    else:print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
