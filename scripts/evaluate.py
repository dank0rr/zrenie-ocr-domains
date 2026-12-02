"""Replay frozen model on the existing test and verify case-3 predictions."""
import argparse,json,platform,sys,math
from pathlib import Path
import numpy as np
from common import ROOT,CLASSES,load_data,load_model,predict,read_rows,write_csv,write_json,sha256
from experiments import evaluate

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data')
    ap.add_argument('--model',type=Path,default=ROOT/'models/final_model.npz')
    ap.add_argument('--output',type=Path,default=ROOT/'work/evaluation')
    ap.add_argument('--reference',type=Path,default=ROOT/'results/case3/predictions_all.csv')
    ap.add_argument('--check-reference',action='store_true',help='Fail if E07 seed=42 reference predictions differ')
    a=ap.parse_args();X,y,parts,rows=load_data(a.data);m=load_model(a.model);te=parts['test']
    p=predict(X[te],m);pred=p.argmax(1);metrics=evaluate(y[te],p)
    n=len(te);k=int((pred==y[te]).sum());z=1.959963984540054
    center=(k/n+z*z/(2*n))/(1+z*z/n);half=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n)
    predictions=[dict(row_index=int(i),source_member=rows[i]['source_member'],true_domain=CLASSES[int(y[i])],predicted_domain=CLASSES[int(pred[j])],max_softmax=float(p[j].max()),**{'p_'+c:float(p[j,t]) for t,c in enumerate(CLASSES)}) for j,i in enumerate(te)]
    verification=None
    if a.check_reference:
        reference=[r for r in read_rows(a.reference) if r['experiment']=='E07' and int(r['seed'])==42]
        if [int(r['row_index']) for r in reference]!=te.tolist():raise ValueError('Test reference order differs')
        delta=float(np.max(np.abs(p-np.array([[float(r['p_'+c]) for c in CLASSES] for r in reference]))))
        if delta>1e-12 or [r['predicted_domain'] for r in reference]!=[r['predicted_domain'] for r in predictions]:raise ValueError('Reference predictions differ')
        verification=dict(reference_predictions_match=True,max_probability_difference=delta)
    majority=int(np.bincount(y[parts['train']],minlength=4).argmax())
    summary=dict(status='passed',task='page_source_classification',correct=k,total=n,test=metrics,majority_baseline=evaluate(y[te],np.eye(4)[np.full(n,majority)]),accuracy_wilson_95=[center-half,center+half],model_sha256=sha256(a.model),data_sha256=sha256(a.data/'features.npz'),manifest_sha256=sha256(a.data/'pages.csv'),class_order=CLASSES,reference_check=verification,independent_new_holdout=False,images_redecoded_this_run=False,environment=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()))
    write_json(a.output/'metrics.json',summary);write_csv(a.output/'predictions.csv',predictions)
    write_csv(a.output/'per_class.csv',[dict(domain=c,**v) for c,v in metrics['per_class'].items()])
    write_csv(a.output/'metrics.csv',[dict(model='E07_seed42',split='test',n=n,correct=k,**{key:metrics[key] for key in ['accuracy','macro_f1','balanced_accuracy','log_loss','brier']})])
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
