"""Offline DEV controls. Run from repository root; see ANALYSIS_PLAN.md."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
import numpy as np
import legacy_replay as old

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
POLICIES = ('full', 'p4', 'vte', 'simpler', 'no_verify', 'no_direct_draft', 'no_direct_teacher', 'teacher', 'draft')
RIVALS = ('p4', 'vte', 'simpler', 'no_verify', 'no_direct_draft', 'no_direct_teacher')

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def specs(policy):
    if policy == 'full':
        return [('selective', x) for x in old.candidates('selective')]
    if policy in ('p4', 'no_verify'):
        return [('p4', x) for x in old.candidates('p4')]
    if policy == 'vte':
        return [('vte', x) for x in old.candidates('vte')]
    if policy == 'no_direct_draft':
        return [('selective', (lo, math.inf, v)) for lo in old.GRID for v in old.GRID]
    if policy == 'no_direct_teacher':
        return [('selective', (0., hi, v)) for hi in old.GRID for v in old.GRID]
    if policy in ('teacher', 'draft'):
        return [(policy, ())]
    if policy == 'simpler':
        return list(dict.fromkeys(s for p in ('p4', 'vte', 'no_direct_draft', 'no_direct_teacher', 'teacher', 'draft') for s in specs(p)))
    raise ValueError(policy)

def decide(spec, score, v5, costs):
    family, params = spec
    n = len(score)
    if family in ('teacher', 'draft'):
        a = np.full(n, family == 'draft')
        return old.Decision(a, a.copy(), np.zeros(n, bool), costs['s'].copy() if family == 'draft' else costs['G'].copy())
    return old.decide(family, params, score, v5, costs)

def choose(policy, score, v5, costs, disagreement):
    eligible = []
    candidates = specs(policy)
    for i, spec in enumerate(candidates):
        d = decide(spec, score, v5, costs)
        k = int((d.accept & disagreement).sum())
        if spec[0] == 'teacher' or old.clopper_pearson_upper(k, len(score)) <= .05:
            eligible.append((float(d.cost.mean()), k, int(d.verify.sum()), i, spec))
    if eligible:
        c, k, v, _, spec = min(eligible)
        return spec, dict(feasible_candidates=len(eligible), candidate_count=len(candidates), fallback=False,
                          cost_usd=c, disagreements=k, verified=v)
    # Standalone draft cannot reject all; explicitly leave that family if infeasible.
    fallback = {'full': ('selective', (math.inf, math.inf, math.inf)),
                'p4': ('p4', (math.inf,)), 'no_verify': ('p4', (math.inf,)),
                'vte': ('vte', (math.inf,)),
                'no_direct_draft': ('selective', (math.inf, math.inf, math.inf)),
                'no_direct_teacher': ('selective', (0., math.inf, math.inf))}.get(policy, ('teacher', ()))
    return fallback, dict(feasible_candidates=0, candidate_count=len(candidates), fallback=True,
                          leaves_family=policy == 'draft')

def splits(fold, ids, k):
    eva, tune = fold == k, fold == (k+1) % 5
    train = ~eva & ~tune
    groups = [set(ids[x]) for x in (train, tune, eva)]
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    assert train.sum()+tune.sum()+eva.sum() == len(fold)
    return train, tune, eva

def fit_choices(fold, ids, hidden, v5, costs, disagreement, k):
    train, tune, eva = splits(fold, ids, k)
    scorer = old.fit_pca_logistic_scorer(hidden[train], 1-disagreement[train])
    score = old.apply_pca_logistic_scorer(hidden[tune], scorer)
    c = {n:x[tune] for n,x in costs.items()}
    choices = {p:choose(p, score, v5[tune], c, disagreement[tune]) for p in POLICIES}
    return scorer, choices

def account(d, spec, costs):
    router = 0 if spec[0] in ('teacher', 'draft', 'vte') else costs['router']
    expected = router + d.draft*costs['s'] + d.verify*costs['V'] + (~d.accept)*costs['G']
    np.testing.assert_allclose(d.cost, expected, rtol=0, atol=1e-18)
    assert not (d.verify & ~d.draft).any()
    assert not (d.accept & ~d.draft).any()

def routes(d):
    return dict(direct_draft=int((d.draft & ~d.verify).sum()), verify=int(d.verify.sum()),
                direct_teacher=int((~d.draft).sum()), returned_draft=int(d.accept.sum()),
                escalated=int((~d.accept).sum()))

def evaluate(fold, ids, hidden, v5, costs, disagreement):
    out = {p:old.Decision(*(np.zeros(len(ids),bool) for _ in range(3)), np.zeros(len(ids))) for p in POLICIES}
    notes = []
    for k in range(5):
        train,tune,eva = splits(fold, ids, k)
        scorer, choices = fit_choices(fold, ids, hidden, v5, costs, disagreement, k)
        score = old.apply_pca_logistic_scorer(hidden[eva], scorer)
        c = {n:x[eva] for n,x in costs.items()}
        note = dict(fold=k, fit_ids=ids[train].tolist(), tune_ids=ids[tune].tolist(), heldout_ids=ids[eva].tolist(), policies={})
        for p, (spec, selection) in choices.items():
            d = decide(spec, score, v5[eva], c)
            account(d, spec, c)
            if p == 'no_verify': assert not d.verify.any()
            if p == 'no_direct_draft': assert not (d.draft & ~d.verify).any()
            if p == 'no_direct_teacher': assert d.draft.all()
            for field in ('accept','draft','verify','cost'):
                getattr(out[p],field)[eva] = getattr(d,field)
            note['policies'][p] = dict(spec=[spec[0], [x if math.isfinite(x) else '+inf' for x in spec[1]]],
                                       selection=selection, routes=routes(d))
        for field in ('accept','draft','verify','cost'):
            np.testing.assert_array_equal(getattr(out['p4'],field)[eva],getattr(out['no_verify'],field)[eva])
        notes.append(note)
    return out, notes

def summaries(out, disagreement, loss, direct, boot):
    metrics = {}
    direct_draw = boot.sums(direct)
    for p,d in out.items():
        risk = d.accept & disagreement
        draw = boot.sums(risk)/boot.n_draw
        upper = max(float(np.quantile(draw,.9)), float(old.clopper_pearson_upper(int(risk.sum()),len(risk))))
        metrics[p] = dict(cost_usd=float(d.cost.mean()), cost_pp_direct=float(100*d.cost.mean()/direct.mean()),
                          cost_usd_ci95=old.ci(boot.sums(d.cost)/boot.n_draw),
                          risk=float(risk.mean()), fidelity=float(1-risk.mean()), risk_upper90=upper,
                          accepted_disagreements=int(risk.sum()), accuracy_loss=float((d.accept*loss).mean()),
                          routes=routes(d))
    contrasts = {}
    for p in RIVALS:
        delta = out[p].cost-out['full'].cost
        draws = 100*boot.sums(delta)/direct_draw
        rd = (out['full'].accept & disagreement).astype(float)-(out[p].accept & disagreement)
        riskdraw = boot.sums(rd)/boot.n_draw
        comparable = metrics['full']['risk_upper90'] <= .05 and metrics[p]['risk_upper90'] <= .05 and np.quantile(riskdraw,.9) <= .01
        lower = float(np.quantile(draws,.05/(15*6)))
        contrasts[p] = dict(saving_usd=float(delta.mean()), saving_usd_ci95=old.ci(boot.sums(delta)/boot.n_draw),
                            saving_pp=float(100*delta.mean()/direct.mean()), ci95=old.ci(draws), familywise_lower95=lower,
                            risk_difference=float(rd.mean()), risk_difference_ci95=old.ci(riskdraw),
                            risk_difference_upper90=float(np.quantile(riskdraw,.9)), comparable=bool(comparable),
                            passes=bool(comparable and lower > 0))
    return metrics, contrasts

def write_csv(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def report(result):
    lines = ['# Selective verification controls — 2026-11-28', '',
             'The unchanged replay reproduced exactly: 6/15 passing settings and all three routes in 1/30 passing held-out folds. New controls use only the same saved DEV questions and outer folds. All costs below are modeled list-price/local-rental USD, not live measurements.', '',
             'Each cell is cost as % of direct teacher / disagreement risk %. Positive savings favor full selective verification. Intervals are paired 95% question-ID bootstrap intervals. A comparable result requires both 90% risk upper bounds ≤5% and the paired upper bound on additional full-method risk ≤1 percentage point.', '',
             '| Dataset | Teacher | Full cost/risk | Selected simpler cost/risk | No verification cost/risk | Saving vs simpler [95% CI], pp | Comparable / passes cost screen |',
             '|---|---|---:|---:|---:|---:|---|']
    for s in result['settings']:
        m=s['metrics']; c=s['contrasts']['simpler']; lo,hi=c['ci95']
        cells=[s['dataset'],s['model']]+[f"{m[p]['cost_pp_direct']:.2f} / {100*m[p]['risk']:.2f}" for p in ('full','simpler','no_verify')]
        cells += [f"{c['saving_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]",f"{c['comparable']} / {c['passes']}"]
        lines.append('| '+' | '.join(cells)+' |')
    hits=[s for s in result['settings'] if s['confirmation_candidate']]
    simplewins=sum(s['contrasts']['simpler']['passes'] for s in result['settings'])
    lines += ['',f"Full beats the training-selected simpler family under the prespecified screen in {simplewins}/15 settings. {len(hits)} settings qualify for fresh confirmation under the plan.", '',
              'In all five GSM8K settings, the selected simpler policy has the same route counts and disagreement risk as full, at 0.15–0.36 percentage points lower cost relative to direct teacher. Its fold choices include direct teacher, direct draft, P4, VtE, and verification with no direct-draft route. Choosing the simpler implementation avoids unnecessary router work in constant-teacher/draft or always-verify folds. These results support better policy selection, with no added GSM8K benefit from the full three-route method.', '',
              'The exception is MATH with qwen/qwen3-next-80b-a3b-instruct: full saves 0.45 percentage points versus the selected simpler family (95% interval 0.12 to 0.93), at the same observed 2.33% disagreement risk. This passes the adjusted cost/comparability comparison against simpler, but fails comparability against no verification under the prespecified 1-percentage-point noninferiority margin. It is a small exploratory signal, not a passing confirmation candidate. MATH/Maverick has a positive cost interval but fails the fidelity comparison. No other setting passes against simpler.', '',
              'The original 6/15 result compared selection over a larger policy family against fixed P4 and always-verify VtE families. The controlled comparison determines whether those gains require the full three-route method. Verification can still help relative to P4 alone even when a simpler verification policy matches full. That is evidence about verification versus no verification, not evidence that selective three-route verification adds value beyond simpler policy selection.', '',
              ('Fresh GSM8K confirmation is justified only for: '+', '.join(s['model'] for s in hits if s['dataset']=='gsm8k') if any(s['dataset']=='gsm8k' for s in hits) else 'A fresh GSM8K confirmation of the full selective-verification method is not justified by this screen. Stop this modification at the offline report.'), '',
              'All 15 settings, including failures, are retained. `method_metrics.csv` reports all nine methods, observed fidelity, 90% risk bounds, accuracy loss and route counts. `contrasts.csv` gives all six paired cost/risk contrasts per setting, absolute USD and normalized intervals, comparability failures and multiplicity screens. `results.json` records all fitted/tuning/held-out IDs, chosen thresholds, infeasible candidates, fallbacks, parsing audits, hashes and checks. `heldout.jsonl` records every per-question decision and cost.', '',
              'Route counts below are direct draft / verification / direct teacher (each row totals 300). They describe initial routing; verifier rejection additionally escalates to teacher. Final acceptance/escalation counts are in method_metrics.csv.', '',
              '| Dataset | Teacher | Full routes | Selected simpler routes |', '|---|---|---:|---:|']
    for s in result['settings']:
        cells=[s['dataset'],s['model']]
        for p in ('full','simpler'):
            r=s['metrics'][p]['routes']
            cells.append(' / '.join(str(r[k]) for k in ('direct_draft','verify','direct_teacher')))
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['',
              'The standalone draft comparator is conditional on tuning feasibility: when infeasible it explicitly falls back to teacher. Read its fold fallback flags rather than interpreting it as unconditional draft performance. All other families retain their own reject-all fallback and its executed-stage costs.', '',
              'Limits: DEV was previously inspected; this is retrospective exploration. Confidence intervals condition on the fitted folds and do not include retraining uncertainty. Teachers share questions and are not independent replications. No claim of post-selection risk certification is made. The simpler family is prespecified and finite, not every possible simple policy. Local costs reuse batch timing constants and omit extra CPU routing/setup, changed batching, and live endpoint behavior. The original full family pays router cost even on direct-teacher decisions; the constant teacher comparator correctly avoids that overhead. Missing cache identities cause a hard failure; missing verifier scores reject; parse failures count as disagreement. No questions were excluded.', '',
              'Reproduce from repository root (choose a fresh output directory; existing outputs are never overwritten):', '',
              '```sh',"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python results/exploratory/selective_verification_controls_20261128/run.py --out /tmp/selective-controls-reproduction",'```','',
              'The command reruns the unchanged legacy replay first, requires exact agreement with the original saved JSON, then runs controls. See ../ANALYSIS_PLAN.md for the pre-outcome plan. Focused pytest results are in CHECKS.md.']
    return '\n'.join(lines)+'\n'

def main(out):
    assert Path.cwd().resolve() == ROOT
    out = out.resolve()
    assert not out.exists(), 'Choose a fresh output directory; no overwrites'
    out.mkdir(parents=True)
    # Snapshot protocol/code/report/results contents, including all pre-existing untracked work.
    protected = {}
    directories = ['src','tests','configs','docs','preregistration','frozen','runs','results','scripts']
    for name in directories:
        for p in (ROOT/name).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and HERE not in p.parents and out not in p.parents:
                protected[str(p)] = digest(p)
    for p in ROOT.glob('r1*'):
        for f in ([p] if p.is_file() else p.rglob('*')):
            if f.is_file(): protected[str(f)]=digest(f)
    before_diff = subprocess.check_output(['git','diff','--binary'])
    old_original = ROOT/'results/exploratory/p4_selective_verification_dev_20261128/results.json'
    reproduction_dir = out/'reproduction'
    env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONPATH='src')
    subprocess.run([sys.executable,str(HERE/'legacy_replay.py'),'--out',str(reproduction_dir)], env=env, check=True)
    a=json.loads(old_original.read_text()); b=json.loads((reproduction_dir/'results.json').read_text())
    assert a==b, 'Legacy reproduction differs; stop before new comparisons'
    pf=[f['selective']['heldout_routes'] for s in b['settings'] if s['go'] for f in s['folds']]
    assert len(b['go_settings'])==6 and len(pf)==30 and sum(all(x.values()) for x in pf)==1
    opened=set()
    def guard(event,args):
        if event in ('socket.connect','socket.getaddrinfo'): raise RuntimeError('Network forbidden')
        if event!='open' or not isinstance(args[0],(str,bytes)): return
        p=Path(os.fsdecode(args[0])).absolute()
        if ROOT/'runs' in p.parents:
            if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC): raise RuntimeError('Saved-run write forbidden')
            allowed=p in (ROOT/'runs/study2/config_C.json', ROOT/'runs/study2/small/timing.json') or (ROOT/'runs/study2' in p.parents and '_dev' in p.name)
            if not allowed: raise RuntimeError(f'Non-DEV read forbidden: {p}')
            opened.add(str(p))
    sys.addaudithook(guard)
    study=ROOT/'runs/study2'; config_path=study/'config_C.json'; timing_path=study/'small/timing.json'
    config=json.loads(config_path.read_text()); timing=json.loads(timing_path.read_text())
    hashes={str(p):digest(p) for p in (config_path,timing_path)}
    pairs,missing=old.inventory(study,config)
    assert len(pairs)==15 and not missing
    settings=[]; row_records=[]
    for dataset in old.DATASETS:
        drafts,ids,hidden,local=old.load_draft(study,dataset,timing,config,hashes)
        assert len(ids)==len(set(ids))==300
        assert len({r['question'].strip() for r in drafts})==300
        fold=old.fold_assignments(dataset,ids); boot=old.ClusterBootstrap(ids)
        for ds,model,files in pairs:
            if ds!=dataset: continue
            v5,d,loss,cost,audit=old.load_pair(ds,model,files,drafts,local,config,hashes)
            outcomes,notes=evaluate(fold,ids,hidden,v5,cost,d)
            metrics,contrasts=summaries(outcomes,d,loss,cost['G'],boot)
            legacy=next(x for x in b['settings'] if x['dataset']==ds and x['model']==model)
            for new,prior in [('full','selective'),('p4','p4'),('vte','vte')]:
                for field in ('cost_usd','cost_pp_direct','risk','risk_upper90','accuracy_loss'):
                    assert np.isclose(metrics[new][field],legacy['policies'][prior][field],rtol=0,atol=1e-12)
            same=all(np.array_equal(getattr(outcomes['full'],f),getattr(outcomes['simpler'],f)) for f in ('accept','draft','verify','cost'))
            candidate=contrasts['simpler']['passes'] and contrasts['no_verify']['passes'] and metrics['full']['routes']['verify']>0
            settings.append(dict(dataset=ds, model=model, n=len(ids), unique_ids=len(set(ids)), repeated_rows=0,
                                 exclusions=0, audit=audit, metrics=metrics, contrasts=contrasts, folds=notes,
                                 same_full_simpler_decisions_and_cost=same,confirmation_candidate=bool(candidate)))
            for p,o in outcomes.items():
                for i,id_ in enumerate(ids):
                    row_records.append(dict(dataset=ds,model=model,id=str(id_),fold=int(fold[i]),policy=p,
                                            accept=bool(o.accept[i]),draft=bool(o.draft[i]),verify=bool(o.verify[i]),
                                            cost_usd=float(o.cost[i]),direct_usd=float(cost['G'][i]),
                                            disagreement=bool(d[i]),accuracy_loss=float(o.accept[i]*loss[i])))
            print(ds,model,'saving vs simpler',contrasts['simpler']['saving_pp'],'comparable',contrasts['simpler']['comparable'],flush=True)
    # Disable only the read guard for final byte-preservation audit; no outcome computation follows.
    # A subprocess hashes protected files; it never parses outcomes.
    manifest=out/'protected_before.json'; manifest.write_text(json.dumps(protected,indent=2))
    audit_code="import json,hashlib,sys; from pathlib import Path; a=json.loads(Path(sys.argv[1]).read_text()); assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in a.items()); print(len(a))"
    count=subprocess.check_output([sys.executable,'-c',audit_code,str(manifest)],env=env).decode().strip()
    assert before_diff==subprocess.check_output(['git','diff','--binary'])
    result=dict(plan_sha256=digest(HERE/'ANALYSIS_PLAN.md'),script_sha256=digest(Path(__file__)),legacy_script_sha256=digest(HERE/'legacy_replay.py'),
                completed_utc=datetime.now(timezone.utc).isoformat(), reproduction=dict(exact_json_match=True,passing_settings=6,passing_folds=30,all_three_routes_folds=1),
                input_sha256=hashes, opened_inputs=sorted(opened), incomplete_settings=missing,
                checks=dict(protected_files_unchanged=int(count),tracked_diff_unchanged=True,only_dev_outcomes=True,
                            fold_disjointness=True,per_question_accounting=True,legacy_policy_metrics_match=True,no_verify_equals_p4=True),settings=settings)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (out/'heldout.jsonl').open('w') as f:
        for row in row_records: f.write(json.dumps(row)+'\n')
    metrics=[]; contrasts=[]
    for s in settings:
        for p,m in s['metrics'].items():
            metrics.append(dict(dataset=s['dataset'],model=s['model'],policy=p,**{k:v for k,v in m.items() if k not in ('routes','cost_usd_ci95')},cost_usd_lo=m['cost_usd_ci95'][0],cost_usd_hi=m['cost_usd_ci95'][1],**m['routes']))
        for p,c in s['contrasts'].items():
            flat={k:v for k,v in c.items() if not isinstance(v,list)}
            for k,v in c.items():
                if isinstance(v,list): flat[k+'_lo']=v[0]; flat[k+'_hi']=v[1]
            contrasts.append(dict(dataset=s['dataset'],model=s['model'],rival=p,**flat))
    write_csv(out/'method_metrics.csv',metrics); write_csv(out/'contrasts.csv',contrasts)
    (out/'REPORT.md').write_text(report(result))
    print('Saved',out,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=HERE/'controls')
    main(ap.parse_args().out)
