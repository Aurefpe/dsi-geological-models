"""Validate input ensembles and generate all grouped LOO-CV histories."""
import csv
import numpy as np
from drogon_config import MASTER, REFERENCE, GENERATED, SEEDS


def check(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    with np.load(MASTER, allow_pickle=False) as f:
        m = dict(f)
    h = m['hist']
    check(h.dtype == bool and np.array_equal(h, np.arange(34) < 17)
          and np.all(np.diff(m['days']) > 0) and m['days'][16] == 1124, 'Report times')
    check(m['names'].tolist() == [f'{v}:A{i}' for v in ('WOPR','WWPR') for i in range(1,5)], 'Well order')
    for key, n in [('prior',95), ('truth',5)]:
        x, ids, group = m[key], m[key+'_realization'], m[key+'_concept']
        check(x.shape == (10*n,34,8) and np.isfinite(x).all() and x.min() >= 0, key)
        check(np.array_equal(ids//100+1, group) and
              np.array_equal(np.sort(group), np.repeat(np.arange(1,11), n)), key+' mapping')
    check(np.array_equal(np.sort(np.r_[m['prior_realization'],m['truth_realization']]),np.arange(1000)), 'ID overlap or omission')
    check(np.array_equal(m['truth_id'],np.arange(1,51)), 'Truth order')
    x = np.concatenate([m['prior'],m['truth']])
    check(len(np.unique(x[:,h].reshape(1000,-1),axis=0)) == 1000, 'Duplicate history')
    active = np.any(m['prior'][:,h] > 0,axis=0)
    check(np.array_equal(active,m['history_any_nonzero_prior']) and active.sum()==104,'Structural zeros')
    with np.load(REFERENCE) as ref:
        check(ref['r_true']==51 and np.array_equal(ref['days'],m['days'][h])
              and np.array_equal(ref['names'],m['names']) and ref['d_obs'].shape==(17,8)
              and ref['sigma'].shape==(17,8) and np.all(ref['sigma']>0), 'Reference history')
    print('950 priors and 50 distinct truths verified. 17 folds, 136 rates per history.')
    obs = np.empty((len(SEEDS),50,2,68))
    sd = np.empty_like(obs)
    for j, seed in enumerate(SEEDS):
        for c, truth in enumerate(m['truth']):
            for p in range(2):
                sl = slice(4*p,4*p+4)
                full = truth[:,sl]
                d = full[h]
                sig = np.maximum(0.05*d,0.01*full.max(axis=0))
                y = np.maximum(0,d+sig*np.random.default_rng([seed,c,p]).standard_normal(d.shape))
                y[~active[:,sl]] = 0
                obs[j,c,p] = y.T.ravel()
                sd[j,c,p] = sig.T.ravel()
    check(np.all(sd>0) and np.isfinite(obs).all(),'Observation generation')
    GENERATED.mkdir(exist_ok=True)
    np.savez_compressed(GENERATED/'loo_observations.npz',obs=obs,sd=sd,seeds=SEEDS,
                        days=m['days'][h],names=m['names'],truth_id=m['truth_id'],
                        owner=m['truth_concept'],realization=m['truth_realization'],
                        structural_zero=~active)
    with (GENERATED/'truth_mapping.csv').open('w',newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['truth_id','concept','realization'])
        w.writerows(zip(m['truth_id'],m['truth_concept'],m['truth_realization']))
    print('INPUTS READY:',GENERATED)


if __name__ == '__main__':
    main()
