"""Case 3: reproducible experiments on the real case-2 feature matrix.

No image download, GPU, sklearn or external recognition service is required.
Selection is frozen using validation only, before any test score is calculated.
"""
from pathlib import Path
import csv, hashlib, json, os, platform, shutil, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'work/experiments'
SEEDS = [0, 1, 7, 42, 2026]
CLASSES = ['YAT19', 'Peter', 'School', 'OldPrint']
FEATURES = {
    'all': list(range(78)),
    'gray_layout': list(range(71)),
    'no_color': list(range(72)),
    'no_aspect': list(range(71)) + list(range(72, 78)),
    'hist_stats': list(range(23)),
    'layout': list(range(23, 71)),
    'color': list(range(72, 78)),
}

def configurations():
    specs = [
        ('E00', 'Базовая модель', {}),
        ('E01', 'Без L2', {'l2': 0.}),
        ('E02', 'L2 = 0,001', {'l2': .001}),
        ('E03', 'L2 = 0,01', {'l2': .01}),
        ('E04', 'L2 = 0,1', {'l2': .1}),
        ('E05', 'L2 = 1', {'l2': 1.}),
        ('E06', 'Малая скорость обучения', {'learning_rate': .003}),
        ('E07', 'Большая скорость обучения', {'learning_rate': .1}),
        ('E08', 'Без стандартизации', {'standardize': False}),
        ('E09', 'Без цвета и отношения сторон', {'feature_set': 'gray_layout'}),
        ('E10', 'Без цвета', {'feature_set': 'no_color'}),
        ('E11', 'Без отношения сторон', {'feature_set': 'no_aspect'}),
        ('E12', 'Только яркость и градиенты', {'feature_set': 'hist_stats'}),
        ('E13', 'Только пространственные признаки', {'feature_set': 'layout'}),
        ('E14', 'Только цвет', {'feature_set': 'color'}),
        ('E15', 'Балансировка классов', {'class_weight': 'balanced'}),
    ]
    base = dict(feature_set='all', l2=.0001, learning_rate=.03,
                standardize=True, class_weight='none', max_epochs=1500,
                patience=100, min_delta=1e-6)
    return [dict(base, **changes, id=id_, name=name) for id_, name, changes in specs]

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def probability(x, w, b):
    z = x @ w + b
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())

def evaluate(y, p):
    pred = p.argmax(axis=1)
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (y, pred), 1)
    per = {}
    for i, c in enumerate(CLASSES):
        precision = float(cm[i, i] / max(1, cm[:, i].sum()))
        recall = float(cm[i, i] / max(1, cm[i].sum()))
        f1 = 2 * precision * recall / max(1e-15, precision + recall)
        per[c] = dict(precision=precision, recall=recall, f1=f1, support=int(cm[i].sum()))
    return dict(accuracy=float(np.trace(cm) / len(y)),
                macro_f1=float(np.mean([v['f1'] for v in per.values()])),
                balanced_accuracy=float(np.mean([v['recall'] for v in per.values()])),
                log_loss=cross_entropy(p, y),
                brier=float(np.mean(np.sum((p - np.eye(4)[y]) ** 2, axis=1))),
                confusion_matrix=cm.tolist(), per_class=per)

def fit(x, y, xv, yv, cfg, seed):
    w = np.random.default_rng(seed).normal(0, .001, (x.shape[1], 4))
    b = np.zeros(4)
    mw, vw, mb, vb = np.zeros_like(w), np.zeros_like(w), np.zeros_like(b), np.zeros_like(b)
    oh = np.eye(4)[y]
    weights = np.ones(len(y))
    if cfg['class_weight'] == 'balanced':
        weights = len(y) / (4 * np.bincount(y, minlength=4)[y])
    loss, best_epoch, best, trace = float('inf'), 0, None, []
    for epoch in range(1, cfg['max_epochs'] + 1):
        error = (probability(x, w, b) - oh) * weights[:, None] / weights.sum()
        gw = x.T @ error + cfg['l2'] * w
        gb = error.sum(axis=0)
        mw = .9 * mw + .1 * gw
        vw = .999 * vw + .001 * gw * gw
        mb = .9 * mb + .1 * gb
        vb = .999 * vb + .001 * gb * gb
        lr = cfg['learning_rate']
        w -= lr * (mw / (1 - .9 ** epoch)) / (np.sqrt(vw / (1 - .999 ** epoch)) + 1e-8)
        b -= lr * (mb / (1 - .9 ** epoch)) / (np.sqrt(vb / (1 - .999 ** epoch)) + 1e-8)
        vl = cross_entropy(probability(xv, w, b), yv)
        if epoch == 1 or epoch % 25 == 0:
            trace.append(dict(epoch=epoch, train_ce=cross_entropy(probability(x, w, b), y), validation_ce=vl))
        if vl < loss - cfg['min_delta']:
            loss, best_epoch, best = vl, epoch, (w.copy(), b.copy())
        if epoch - best_epoch >= cfg['patience']:
            break
    w, b = best
    return w, b, dict(best_epoch=best_epoch, epochs_run=epoch, trace=trace,
                     train=evaluate(y, probability(x, w, b)),
                     validation=evaluate(yv, probability(xv, w, b)))

def aggregate(runs, split):
    return {m: dict(mean=float(np.mean([r[split][m] for r in runs])),
                    std=float(np.std([r[split][m] for r in runs], ddof=1)),
                    min=float(min(r[split][m] for r in runs)),
                    max=float(max(r[split][m] for r in runs)))
            for m in ['accuracy', 'macro_f1', 'balanced_accuracy', 'log_loss', 'brier']}

def main():
    started = time.perf_counter()
    import argparse
    parser = argparse.ArgumentParser(description='Repeat 16 configurations and 5 seeds; selection uses validation only.')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--plan', type=Path, default=ROOT/'configs/experiments.json')
    args=parser.parse_args()
    data, out=args.data.resolve(),args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    source = data / 'features.npz'
    with np.load(source, allow_pickle=False) as f:
        X, y = f['X'], f['y']
        tr, va, te = f['train'], f['validation'], f['test']
        assert f['classes'].tolist() == CLASSES
    rows = list(csv.DictReader((data / 'pages.csv').open(encoding='utf-8')))
    assert X.shape == (240, 78) and len(rows) == 240 and np.isfinite(X).all()
    assert len(set(tr) & set(va)) == len(set(tr) & set(te)) == len(set(va) & set(te)) == 0
    assert sorted(np.concatenate([tr, va, te]).tolist()) == list(range(240))
    assert len({r['sha256'] for r in rows}) == 240
    for split, idx in [('train', tr), ('validation', va), ('test', te)]:
        assert all(rows[i]['split'] == split and rows[i]['domain'] == CLASSES[y[i]] for i in idx)
    plan=json.loads(args.plan.read_text(encoding='utf-8'))
    cfgs=plan['configurations']
    seeds=plan['seeds']
    if not seeds or len(set(seeds))!=len(seeds) or 42 not in seeds:
        raise ValueError('Plan requires unique seeds including representative seed=42')
    if len({c['id'] for c in cfgs})!=len(cfgs):raise ValueError('Duplicate configuration IDs')
    write_json(out / 'experiment_plan.json', dict(seeds=seeds, configurations=cfgs,
               selection='mean validation macro-F1 desc, mean validation CE asc, feature count asc, ID asc',
               representative_seed=42, epochs='minimum validation CE, min_delta=1e-6',
               data_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    results, models = {}, {}
    for cfg in cfgs:
        cols = FEATURES[cfg['feature_set']]
        xx = X[:, cols]
        mean = xx[tr].mean(axis=0) if cfg['standardize'] else np.zeros(len(cols))
        std = xx[tr].std(axis=0) if cfg['standardize'] else np.ones(len(cols))
        std[std < 1e-8] = 1
        xx = (xx - mean) / std
        runs = []
        for seed in seeds:
            w, b, info = fit(xx[tr], y[tr], xx[va], y[va], cfg, seed)
            runs.append(dict(seed=seed, **info))
            models[cfg['id'], seed] = (w, b, mean, std, cols)
        results[cfg['id']] = dict(config=cfg, n_features=len(cols), parameters=4*(len(cols)+1),
                                  runs=runs, validation_aggregate=aggregate(runs, 'validation'))
        print(cfg['id'], cfg['name'], 'validation F1=', results[cfg['id']]['validation_aggregate']['macro_f1']['mean'], flush=True)
    selected = sorted(results, key=lambda id_: (-results[id_]['validation_aggregate']['macro_f1']['mean'],
                     results[id_]['validation_aggregate']['log_loss']['mean'], results[id_]['n_features'], id_))[0]
    # The selection file is written BEFORE the first computation of test metrics.
    write_json(out / 'selection_validation_only.json', dict(selected=selected, representative_seed=42,
               candidates={k:dict(validation=v['validation_aggregate'], n_features=v['n_features']) for k,v in results.items()}))
    predrows = []
    for id_, result in results.items():
        for run in result['runs']:
            seed = run['seed']
            w, b, mean, std, cols = models[id_, seed]
            p = probability((X[te][:, cols] - mean) / std, w, b)
            run['test'] = evaluate(y[te], p)
            for j, i in enumerate(te):
                predrows.append(dict(experiment=id_, seed=seed, row_index=int(i), path=rows[i]['path'],
                    source_member=rows[i]['source_member'], true_domain=CLASSES[y[i]],
                    predicted_domain=CLASSES[int(p[j].argmax())], max_softmax=float(p[j].max()),
                    **{'p_' + c:float(p[j,k]) for k,c in enumerate(CLASSES)}))
        result['test_aggregate'] = aggregate(result['runs'], 'test')
    w,b,mean,std,cols = models[selected,42]
    np.savez_compressed(out / 'best_model.npz', w=w,b=b,mean=mean,std=std,columns=np.asarray(cols),classes=np.asarray(CLASSES))
    original = data / 'case2_model_all.npz'
    replay = None
    if original.exists():
        with np.load(original, allow_pickle=False) as f:
            old_p = probability((X[te]-f['mean'])/f['std'], f['w'],f['b'])
        wb,bb,mm,ss,cc = models['E00',42]
        new_p = probability((X[te][:,cc]-mm)/ss,wb,bb)
        replay = dict(same_test_predictions=bool(np.array_equal(old_p.argmax(1), new_p.argmax(1))),
                      max_probability_difference=float(np.max(np.abs(old_p-new_p))))
        assert replay['same_test_predictions']
    best_p = probability((X[te][:,cols]-mean)/std,w,b)
    with np.load(out/'best_model.npz',allow_pickle=False) as f:
        assert np.array_equal(best_p,probability((X[te][:,f['columns']]-f['mean'])/f['std'],f['w'],f['b']))
    k = int((best_p.argmax(1)==y[te]).sum()); n=len(te); z=1.959963984540054
    center=(k/n+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n)
    majority=int(np.bincount(y[tr],minlength=4).argmax())
    majority_p=np.eye(4)[np.full(n,majority)]
    counts={c:{s:int(sum(y[idx]==i)) for s,idx in [('train',tr),('validation',va),('test',te)]} for i,c in enumerate(CLASSES)}
    summary=dict(status='completed',selected=selected,representative_seed=42,seeds=seeds,
        selection_rule='mean validation macro-F1, then mean validation log-loss, then fewer features, then ID',
        sample_counts=counts,experiments=results,majority_baseline=evaluate(y[te],majority_p),
        selected_accuracy_wilson_95=[float(center-half),float(center+half)],
        baseline_replay=replay, best_model_replay=True,
        data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        elapsed_seconds=time.perf_counter()-started,
        environment=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),
        limitations=['Features computed in case 2 on real pages; images not downloaded or decoded again in case 3.',
          'Test was inspected in case 2 and is reused for descriptive comparison.',
          'Five seeds vary initialization only; split and source groups stay fixed.',
          'Book/writer/archive-level independence is not established.'])
    write_json(out/'metrics.json',summary)
    with (out/'predictions_all.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(predrows[0]));writer.writeheader();writer.writerows(predrows)
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['experiment','name','feature_set','features','l2','learning_rate','standardize','class_weight',
                'validation_macro_f1_mean','validation_macro_f1_std','validation_log_loss_mean',
                'test_accuracy_mean','test_macro_f1_mean','test_macro_f1_std','test_log_loss_mean']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for id_,r in results.items():
            c=r['config'];v=r['validation_aggregate'];t=r['test_aggregate']
            writer.writerow(dict(experiment=id_,name=c['name'],feature_set=c['feature_set'],features=r['n_features'],
                l2=c['l2'],learning_rate=c['learning_rate'],standardize=c['standardize'],class_weight=c['class_weight'],
                validation_macro_f1_mean=v['macro_f1']['mean'],validation_macro_f1_std=v['macro_f1']['std'],
                validation_log_loss_mean=v['log_loss']['mean'],test_accuracy_mean=t['accuracy']['mean'],
                test_macro_f1_mean=t['macro_f1']['mean'],test_macro_f1_std=t['macro_f1']['std'],test_log_loss_mean=t['log_loss']['mean']))
    print(json.dumps(dict(selected=selected,seconds=summary['elapsed_seconds'],
                         test=next(r for r in results[selected]['runs'] if r['seed']==42)['test']),ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
