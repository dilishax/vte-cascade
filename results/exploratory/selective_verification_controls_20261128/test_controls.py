import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import run as experiment
import legacy_replay as old

def synthetic():
    rng=np.random.default_rng(12)
    n=300
    ids=np.array([f'q{i}' for i in range(n)])
    h=rng.normal(size=(n,40))
    d=h[:,0]>1.2
    v=rng.random(n)
    costs={k:np.full(n,x) for k,x in dict(s=.1,router=.02,G=1.,V=.2).items()}
    return ids,h,d,v,costs

def test_heldout_outcomes_and_features_cannot_change_selection():
    ids,h,d,v,c=synthetic()
    fold=old.fold_assignments('synthetic',ids)
    for k in range(5):
        _,choices=experiment.fit_choices(fold,ids,h,v,c,d,k)
        d2=d.copy(); d2[fold==k]=~d2[fold==k]
        h2=h.copy(); h2[fold==k]=1e6
        v2=v.copy(); v2[fold==k]=np.inf
        c2={key:x.copy() for key,x in c.items()}
        for x in c2.values(): x[fold==k]=10000
        _,changed=experiment.fit_choices(fold,ids,h2,v2,c2,d2,k)
        assert choices==changed

def test_accounting_and_disabled_routes_for_every_candidate():
    score=np.array([.01,.3,.6,.95,.99])
    v=np.array([-np.inf,.99,.3,.99,.01])
    c={k:np.full(5,x) for k,x in dict(s=.1,router=.02,G=1.,V=.2).items()}
    for policy in experiment.POLICIES:
        for spec in experiment.specs(policy):
            d=experiment.decide(spec,score,v,c)
            experiment.account(d,spec,c)
            assert sum(experiment.routes(d)[k] for k in ('direct_draft','verify','direct_teacher'))==5
            if policy=='no_verify': assert not d.verify.any()
            if policy=='no_direct_draft': assert not (d.draft & ~d.verify).any()
            if policy=='no_direct_teacher': assert d.draft.all()
    assert np.array_equal(experiment.decide(('teacher',()),score,v,c).cost,c['G'])
    assert np.array_equal(experiment.decide(('draft',()),score,v,c).cost,c['s'])
    # Explicit middle rejection pays router + draft + V + G, with no cache discount.
    x=experiment.decide(('selective',(.25,.97,.9)),score,v,c)
    assert np.isclose(x.cost[2],1.32)
    for t in old.GRID:
        a=experiment.decide(('selective',(t,t,math.inf)),score,v,c)
        b=experiment.decide(('p4',(t,)),score,v,c)
        np.testing.assert_allclose(a.cost,b.cost,rtol=0,atol=1e-18)
        np.testing.assert_array_equal(a.accept,b.accept)

def test_grouped_folds_and_shared_tuning_opportunity():
    ids=np.array(['a','b','a','c','d','e','f'])
    fold=old.fold_assignments('synthetic',ids)
    assert fold[0]==fold[2]
    for k in range(5): experiment.splits(fold,ids,k)
    union=set(experiment.specs('simpler'))
    for p in ('p4','vte','no_direct_draft','no_direct_teacher','teacher','draft'):
        assert set(experiment.specs(p)) <= union
    assert experiment.specs('no_verify')==experiment.specs('p4')

def test_infeasible_policy_is_recorded_and_not_dropped():
    score=np.zeros(10); v=np.zeros(10)
    c={k:np.ones(10) for k in ('s','router','G','V')}
    spec,note=experiment.choose('draft',score,v,c,np.ones(10,bool))
    assert note['fallback'] and note['leaves_family'] and spec==('teacher',())
    spec,note=experiment.choose('no_direct_teacher',score,v,c,np.ones(10,bool))
    assert note['fallback']
    d=experiment.decide(spec,score,v,c)
    assert not d.accept.any() and d.verify.all()
