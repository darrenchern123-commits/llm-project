"""Recompute the two benchmarks from text-free records. Requires Python and NumPy."""
import csv, json
from collections import Counter
from math import prod
from pathlib import Path
import numpy as np

def load(task):
    with Path(__file__).with_name(task+'.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows)==200
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}

def evaluate(task):
    d = load(task)
    g = d.pop('gold')
    cluster = d.pop('cluster',np.arange(len(g))).astype(int)
    k = cluster.max()+1
    rng = np.random.default_rng(20261216)
    # First row = observed sample. Each later row resamples whole clusters.
    weights = np.array([np.ones(len(g),int)]+[
        np.bincount(r,minlength=k)[cluster] for r in rng.integers(k,size=(2000,k))])
    scores = {}
    metrics = {}
    print(task.upper(), '    Accuracy    Micro-F1' if task=='relation' else '    Accuracy    Macro-F1     [negative, neutral, positive F1]')
    for key,p in d.items():
        def count(mask):
            return weights @ mask.astype(int)
        def f1(reference,predicted,correct):
            denominator = count(reference)+count(predicted)
            return 2*count(correct)/np.maximum(1,denominator)
        if task=='relation':
            # 0 = no relation, 1 = correct positive type, 2 = incorrect positive type.
            f = [f1(g!='0',p!='0',p=='1')]
        else:
            f = [f1(g==y,p==y,(p==y)&(g==y)) for y in ('negative','neutral','positive')]
        scores[key]=np.mean(f,axis=0)
        metrics[key] = (np.mean(g==p), *[v[0] for v in f], scores[key][0])
        print(f'{key:16} {np.mean(g==p):.3f}     {scores[key][0]:.6f}',
              np.round(np.array(f)[:,0],4) if len(f)>1 else '')
        if task=='relation':
            print('  predicted positives, exact matches =',sum(p!='0'),sum(p=='1'))
        if task=='sentiment':
            print('  negative alerts: correct, false =',sum((g=='negative')&(p==g)),
                  sum((p=='negative')&(p!=g)))
    if task=='sentiment':
        small = [k for k in d if k.startswith('tfidf100')]
        best = max(small, key=lambda k: scores[k][0])
        print("Table 2. Sentiment classification on the confirmation set")
        print("Method                Labels  Accuracy  Negative  Neutral  Positive  Macro-F1")
        for key,title,n in [(best,"TF-IDF, seed "+best.split('seed')[1],'100'),
                           ('tfidf_full','TF-IDF, full','1,859'),
                           ('qwen25','Qwen2.5-7B-Instruct','0'),
                           ('finr1','Fin-R1-7B','0'),('qwen3','Qwen3-8B','0')]:
            acc,neg,neu,pos,macro=metrics[key]
            print(f"{title:21} {n:>6}   {acc:6.1%}    {neg:.3f}     {neu:.3f}    {pos:.3f}     {macro:.3f}")
        for key in (best,'qwen3'):
            print(key, 'non-neutral sentences called neutral:',sum((g!='neutral') & (d[key]=='neutral')))
        print("Figure 2 and reference model")
        print("Fit               macro-F1  missed  false  total alerts")
        for key in [name for name in d if name.startswith('tfidf100')] + ['tfidf_full','qwen3']:
            flag = d[key] == 'negative'
            neg = g == 'negative'
            print(f"{key:16}  {scores[key][0]:.3f}     {sum(neg & ~flag):2d}     {sum(flag & ~neg):2d}     {sum(flag):2d}")
        print('Tuning improvement in points:',round(100*(scores['tfidf_full'][0]-scores['default_full'][0]),2))
    if task=='screening':
        return
    pairs=[('finr1','qwen25')]
    if task=='relation':
        pairs += [('tfidf_full','qwen3'),('majority','qwen3')]
    if task=='sentiment':
        pairs += [('qwen3',name) for name in scores if name.startswith('tfidf')]
    for a,b in pairs:
        delta=100*(scores[a]-scores[b])
        print(f'{a} minus {b}: {delta[0]:.2f} points, 95% CI',
              np.round(np.percentile(delta[1:],[2.5,97.5]),2))

def audit_records():
    here = Path(__file__).parent
    with (here/'partitions.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len({r['source_id'] for r in rows})==2259
    seen = {}
    for r in rows:
        assert seen.setdefault(r['template_id'],r['split'])==r['split']
    for split,counts in [('train',[255,1136,468]),('screening',[23,124,53]),('confirmation',[25,126,49])]:
        labels = [r['gold'] for r in rows if r['split']==split]
        assert Counter(labels)==dict(zip(['negative','neutral','positive'],counts))
        if split!='train':
            check = load('sentiment' if split=='confirmation' else split)
            assert labels==list(check['gold'])
    seeds=[11,23,37,53,71]
    for seed in seeds:
        sample = [r for r in rows if r['tfidf100_seed'+str(seed)]=='1']
        assert len(sample)==100 and all(r['split']=='train' for r in sample)
    settings = json.loads((here/'settings.json').read_text())
    fits = len(settings['sentiment_results'])*3*prod(len(v) for v in settings['sentiment_grid'].values())
    assert fits==144 and len(settings['relation_validation'])==4
    assert all(settings['prompt_check'][t+'_equal']==200 for t in ['sentiment','relation'])
    summaries = [d for m in settings['completions'].values() for d in m.values()]
    assert sum(x['n'] for x in summaries)==800 and all(x['invalid']==x['non_stop']==0 for x in summaries)
    print('Checked 2,259 unique IDs, disjoint templates, class counts, five training draws, grid size and completion summaries.')

if __name__=='__main__':
    audit_records()
    for name in ['screening','sentiment','relation']:
        evaluate(name)
