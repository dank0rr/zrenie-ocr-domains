"""Check distributed checksums, published metrics and serialized probabilities."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
from common import ROOT,sha256,read_rows,load_data,load_model,predict,CLASSES

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--checksums',action='store_true');a=ap.parse_args()
    checked=0
    if a.checksums:
        for line in (ROOT/'checksums.sha256').read_text().splitlines():
            digest,name=line.split('  ',1);path=(ROOT/name).resolve()
            if not path.is_relative_to(ROOT) or sha256(path)!=digest:raise ValueError('Checksum failed: '+name)
            checked+=1
    X,y,parts,rows=load_data(ROOT/'data');model=load_model(ROOT/'models/final_model.npz')
    cfg=json.loads((ROOT/'configs/final.json').read_text())
    if sha256(ROOT/'data/features.npz')!=cfg['data_sha256'] or sha256(ROOT/'models/final_model.npz')!=cfg['checkpoint_sha256']:raise ValueError('Frozen input identity mismatch')
    logs=read_rows(ROOT/'results/case3/predictions_all.csv');archive=json.loads((ROOT/'results/case3/metrics.json').read_text())
    if len(logs)!=2800:raise ValueError('Expected 2800 archived predictions')
    for experiment,value in archive['experiments'].items():
        for run in value['runs']:
            block=[r for r in logs if r['experiment']==experiment and int(r['seed'])==run['seed']]
            if len(block)!=35 or [int(r['row_index']) for r in block]!=parts['test'].tolist():raise ValueError('Archived split/order mismatch')
            cm=np.zeros((4,4),dtype=int);loss=0
            for r in block:
                i,j=CLASSES.index(r['true_domain']),CLASSES.index(r['predicted_domain']);cm[i,j]+=1
                probs=np.asarray([float(r['p_'+c]) for c in CLASSES])
                if abs(probs.sum()-1)>1e-12 or (probs<0).any() or int(probs.argmax())!=j:raise ValueError('Invalid archived probabilities')
                loss-=math.log(max(1e-15,probs[i]))
            f1=float(np.mean([2*cm[i,i]/max(1,cm[i,:].sum()+cm[:,i].sum()) for i in range(4)]))
            if cm.tolist()!=run['test']['confusion_matrix'] or abs(f1-run['test']['macro_f1'])>1e-12 or abs(loss/35-run['test']['log_loss'])>1e-12:raise ValueError('Archived metric mismatch')
    frozen=json.loads((ROOT/'results/case3/selection_validation_only.json').read_text())
    selected=sorted(frozen['candidates'],key=lambda k:(-frozen['candidates'][k]['validation']['macro_f1']['mean'],frozen['candidates'][k]['validation']['log_loss']['mean'],frozen['candidates'][k]['n_features'],k))[0]
    if selected!='E07' or frozen['selected']!=selected:raise ValueError('Invalid validation selection')
    p=predict(X[parts['test']],model)
    final=read_rows(ROOT/'results/final/predictions.csv')
    if [int(r['row_index']) for r in final]!=parts['test'].tolist():raise ValueError('Final test row order mismatch')
    for j,r in enumerate(final):
        if r['true_domain']!=CLASSES[int(y[parts['test'][j]])] or r['predicted_domain']!=CLASSES[int(p[j].argmax())]:raise ValueError('Final prediction mismatch')
        if max(abs(p[j,k]-float(r['p_'+c])) for k,c in enumerate(CLASSES))>1e-12:raise ValueError('Final probability mismatch')
    print(json.dumps(dict(status='passed',files_checked=checked,archived_test_predictions=2800,final_test_predictions=35,validation_selection=selected),ensure_ascii=False))
if __name__=='__main__':main()
