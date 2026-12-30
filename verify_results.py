"""Independently audit the saved run. Run with Python assertions enabled."""
import base64
import hashlib
import json
import os
from pathlib import Path
from io import BytesIO
import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

def direct_metrics(y, score, cutoff=0.5):
    """Compute confusion counts, pairwise AUC and stepwise AP without sklearn.metrics."""
    selected = score >= cutoff
    tp = np.count_nonzero(selected & y)
    fp = np.count_nonzero(selected & ~y)
    tn = np.count_nonzero(~selected & ~y)
    fn = np.count_nonzero(~selected & y)
    flags = tp + fp
    positive, negative = score[y], score[~y]
    diff = positive[:, None] - negative[None, :]
    area = (np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size
    order = np.argsort(-score, kind="stable")
    end = np.r_[score[order][:-1] != score[order][1:], True]
    hits = np.cumsum(y[order])[end]
    depth = np.arange(1, len(y) + 1)[end]
    ap = (np.diff(np.r_[0, hits]) * hits / depth).sum() / y.sum()
    return [(tn + tp) / len(y), tp / flags if flags else 0, tp / (tp + fn),
            2 * tp / (2 * tp + fp + fn), area, ap, tn, fp, fn, tp, flags]

def main():
    if not __debug__:
        raise RuntimeError("Run Python without -O.")
    os.chdir(Path(__file__).resolve().parent)
    out=Path('results')
    data=Path('data/Telco-Customer-Churn.csv')
    run=json.loads((out/'run.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(data.read_bytes()).hexdigest()==run['sha256']=='16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91'
    assert hashlib.sha256(Path('data/LICENSE.txt').read_bytes()).hexdigest()=='c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4'
    df=pd.read_csv(data)
    train,test=train_test_split(df,test_size=.2,random_state=42,stratify=df.Churn)
    dev,val=train_test_split(train,test_size=.2,random_state=17,stratify=train.Churn)
    assert train.index.intersection(test.index).empty and dev.index.intersection(val.index).empty
    assert (len(dev),len(val),len(train),len(test))==(4507,1127,5634,1409)
    assert run['threshold']==.5 and run['learning_rate']==.15 and run['steps']==1200
    assert len(run['feature_names'])==47 and max(run['gradient_max_errors'].values())<1e-7
    assert all('customerID' not in c and 'Churn' not in c for c in run['feature_names'])
    names=['Majority','NumPy unweighted','NumPy balanced','sklearn balanced']
    cols=['Accuracy','Precision','Recall','F1','ROC-AUC','AP','TN','FP','FN','TP','Flags']
    for split,rows in [('validation',val),('test',test)]:
        scores=pd.read_csv(out/f'{split}_scores.csv',float_precision='round_trip')
        results=pd.read_csv(out/f'{split}_metrics.csv',index_col=0)
        assert list(results.columns)==cols and list(results.index)==names==list(scores.columns[2:])
        np.testing.assert_array_equal(scores.row,rows.index)
        np.testing.assert_array_equal(scores.actual,rows.Churn.eq('Yes').astype(int))
        y=scores.actual.to_numpy(bool)
        for name in names:
            sc=scores[name].to_numpy()
            assert np.isfinite(sc).all() and np.all((sc>=0)&(sc<=1))
            np.testing.assert_allclose(direct_metrics(y,sc),results.loc[name],rtol=0,atol=1e-12)
        if split=='validation':
            tests=pd.read_csv(out/'validation_cutoffs.csv',index_col=0)
            for cutoff in [.3,.5,.7]:
                manual=dict(zip(cols,direct_metrics(y,scores[names[1]].values,cutoff)))
                np.testing.assert_allclose([manual[c] for c in tests.columns],tests.loc[cutoff],atol=1e-12,rtol=0)
            k=len(val)//5
            budget=pd.read_csv(out/'validation_budget.csv',index_col=0)
            for name in names[1:]:
                tp=scores.sort_values([name,'row'],ascending=[False,True]).head(k).actual.sum()
                np.testing.assert_allclose(budget.loc[name],[k,tp,k-tp,tp/k,tp/y.sum()],atol=1e-12,rtol=0)
        else:
            np.testing.assert_array_equal(results[['TN','FP','FN','TP']],
                  [[1035,0,374,0],[939,96,170,204],[749,286,77,297],[747,288,78,296]])
            assert abs(run['auc_gap']-(results.iloc[2]['ROC-AUC']-results.iloc[3]['ROC-AUC']))<1e-12
            # Recompute paired bootstrap from pairwise AUC credits with repeated-row counts.
            pos,neg=np.where(y)[0],np.where(~y)[0]
            def credits(v):
                diff=v[pos,None]-v[neg]
                return (diff>0).astype(float)+.5*(diff==0)
            delta=credits(scores[names[2]].values)-credits(scores[names[3]].values)
            rng=np.random.default_rng(2026)
            ii,jj=np.nonzero(delta)
            gaps=[]
            for _ in range(1000):
                a=np.bincount(rng.choice(len(pos),len(pos)),minlength=len(pos))
                b=np.bincount(rng.choice(len(neg),len(neg)),minlength=len(neg))
                gaps.append((a[ii]*b[jj]*delta[ii,jj]).sum()/delta.size)
            np.testing.assert_allclose(np.quantile(gaps,[.025,.975]),run['paired_95pct'],atol=1e-12,rtol=0)
        print(f'{split}: verified labels, row order, four confusion matrices, five metrics and AP.')
    print('Validated all cutoff and budget rows and 1,000 paired bootstrap resamples.')
    for tag,key in [('contract',train.Contract),('tenure',pd.cut(train.tenure,[-1,3,12,24,48,72],
                   labels=['0–3','4–12','13–24','25–48','49–72']))]:
        eda=pd.read_csv(out/f'training_{tag}.csv',index_col=0)
        for group,row in eda.iterrows():
            subset=train[key==group]
            count=len(subset)
            yes=subset.Churn.eq('Yes').sum()
            np.testing.assert_allclose(row,[count,yes,yes/count],rtol=0,atol=1e-12)
        assert eda.customers.sum()==len(train)
    hist=pd.read_csv(out/'loss.csv')
    np.testing.assert_array_equal(hist.step,np.arange(1201))
    h=hist.iloc[:,1:].values
    assert np.isfinite(h).all() and np.max(np.diff(h,axis=0))<1e-10
    np.testing.assert_allclose(h[0],np.log(2))
    np.testing.assert_allclose(h[-1],[.408979,.476590],atol=1e-6)
    np.testing.assert_allclose(list(run['example'].values()),[.82403220739,.92825839745],atol=1e-9)
    notebook=nbformat.read("Churn_Prediction.ipynb",4)
    nbformat.validate(notebook)
    code=[c for c in notebook.cells if c.cell_type=='code']
    assert [c.execution_count for c in code]==list(range(1,24))
    outputs=[o for c in code for o in c.outputs]
    assert not any(o.output_type=='error' for o in outputs)
    trans=''.join(o.get('text','') for o in outputs)
    html=Path('Churn_Prediction.html').read_text(encoding='utf-8')
    for msg in ['Run complete','both finite-difference checks passed','0.8240','0.9283','+190 false alarms']:
        assert msg in trans and msg in html
    figures=[o.data['image/png'] for o in outputs if 'image/png' in o.get('data',{})]
    pngs=sorted(out.glob('*.png'))
    assert len(figures)==len(pngs)==html.count('data:image/png;base64,')==4
    for blob,path in zip(figures,pngs):
        assert blob in html and base64.b64decode(blob)==path.read_bytes()
        with Image.open(path) as im:
            assert im.width>1000
            im.verify()
    print('Verified training summaries, loss, example, 23 executed cells and four byte-matched figures in HTML, notebook and PNG.')
if __name__=='__main__':
    main()
