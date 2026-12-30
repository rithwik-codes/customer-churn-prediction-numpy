"""Focused tests for the pure NumPy implementation and notebook preprocessing."""
import ast
import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from churn_numpy import (sigmoid, binary_cross_entropy, loss_and_grad, fit_numpy,
                         training_weights, predict, predict_score)

ROOT = Path(__file__).resolve().parent
CELLS = [c for c in json.loads((ROOT/'Churn_Prediction.ipynb').read_text(encoding='utf-8'))['cells']
         if c['cell_type']=='code']

def source(prefix):
    return next(''.join(c['source']) for c in CELLS if ''.join(c['source']).startswith(prefix))

class NumericTests(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(3.).reshape(-1, 1)
        self.y = np.array([0, 0, 1])

    def test_module_matches_notebook(self):
        body = (ROOT/'churn_numpy.py').read_text(encoding='utf-8')
        def functions(code):
            return {n.name: ast.dump(n) for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)}
        notebook = '\n'.join(source('def '+p) for p in ['sigmoid','loss_and_grad','fit_numpy','predict_score'])
        self.assertEqual(functions(body), functions(notebook))

    def test_extreme_logits(self):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z = np.array([-1000., 0., 1000.])
            np.testing.assert_allclose(sigmoid(z), [0., .5, 1.])
            self.assertAlmostEqual(binary_cross_entropy(z, np.array([1, 1, 0]), np.ones(3)),
                                   (2000.+np.log(2))/3)
            self.assertGreater(binary_cross_entropy(np.array([50.]),np.ones(1),np.ones(1)),0.)

    def test_finite_differences(self):
        rng = np.random.default_rng(141)
        X = rng.normal(size=(15, 4))
        y = np.array([0]*10 + [1]*5)
        t = rng.normal(size=5)
        h = 1e-6
        for s in (np.ones(15), training_weights(y, True), rng.uniform(.1, 4, size=15)):
            def independent(v):
                p = 1/(1+np.exp(-(X@v[:-1]+v[-1])))
                return -np.average(y*np.log(p)+(1-y)*np.log1p(-p), weights=s)
            loss,dw,db = loss_and_grad(X,y,t[:-1],t[-1],s)
            fd = [(independent(t+h*d)-independent(t-h*d))/(2*h) for d in np.eye(len(t))]
            np.testing.assert_allclose(np.r_[dw,db],fd,rtol=0,atol=1e-7)
            self.assertAlmostEqual(loss,independent(t),places=12)

    def test_step_and_loss(self):
        w,b,h = fit_numpy(self.X,self.y,lr=.6,steps=1)
        np.testing.assert_allclose([w[0],b],[.1,-.1])
        np.testing.assert_allclose(h,[np.log(2),.6606468],atol=1e-6)

    def test_class_influence(self):
        s = training_weights(self.y,True)
        np.testing.assert_allclose(s,[.75,.75,1.5])
        np.testing.assert_allclose(np.bincount(self.y,weights=s),[1.5,1.5])
        with self.assertRaises(ValueError):
            fit_numpy(self.X, np.zeros(3), balanced=True)

    def test_convergence_known_optimum(self):
        # With zero features, the optimum sigmoid(b) is the weighted label mean.
        X = np.zeros_like(self.X)
        for bal,p in [(False,1/3),(True,1/2)]:
            w,b,h = fit_numpy(X,self.y,balanced=bal)
            self.assertLess(abs(sigmoid(b)-p),1e-9)
            self.assertTrue(np.all(np.diff(h)<=1e-12))
            self.assertEqual(len(h),1201)

    def test_prediction_dimensions_and_tie(self):
        for bal in [False, True]:
            m=fit_numpy(self.X,self.y,balanced=bal,steps=30)
            for n in [1,2,3]:
                self.assertEqual(predict_score(self.X[:n],m).shape,(n,))
                self.assertEqual(predict(self.X[:n],m).shape,(n,))
        self.assertEqual(predict(self.X,(np.zeros(1),0,None)).tolist(),[1,1,1])

    def test_reject_bad_inputs(self):
        for X,y in [(self.X,self.y[:,None]),(self.X,self.y[:2]),(self.X,[0,1,2]),
                    (self.X*np.nan,self.y),(self.X.ravel(),self.y)]:
            with self.assertRaises(ValueError): fit_numpy(X,y)
        for args in (dict(steps=0),dict(lr=-1),dict(lr=np.nan)):
            with self.assertRaises(ValueError): fit_numpy(self.X,self.y,**args)
        m=fit_numpy(self.X,self.y,steps=2)
        with self.assertRaises(ValueError): predict(self.X,m,1.1)
        with self.assertRaises(ValueError): predict_score(np.ones((2,2)),m)

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Execute only the preprocessing definitions from this trusted local notebook.
        df=pd.read_csv(ROOT/'data/Telco-Customer-Churn.csv')
        cls.train, _ = train_test_split(df,test_size=.2,random_state=42,stratify=df.Churn)
        cls.ns=dict(globals(),df=df)
        exec(source('ADDONS =').split('probe =')[0], cls.ns)
        cls.enc,cls.X=cls.ns['fit_preprocessor'](cls.train)

    def test_no_id_or_target(self):
        f=self.ns['features'](self.train)
        self.assertTrue({'customerID','Churn'}.isdisjoint(f.columns))
        self.assertEqual(self.X.shape,(5634,47))
        self.assertEqual(f.TotalCharges.isna().sum(),8)
        self.assertAlmostEqual(self.enc.named_transformers_['num'][0].statistics_[3],1398.125)
        np.testing.assert_allclose(self.X[:,:6].mean(axis=0),0,atol=1e-12)

    def test_unknown_and_missing(self):
        p=self.train.iloc[[0]].copy()
        p['Contract']='Future plan'
        p['TotalCharges']=' '
        X=self.ns['transform'](self.enc,p)
        subset=[i for i,x in enumerate(self.enc.get_feature_names_out()) if x.startswith('cat__Contract_')]
        self.assertEqual(len(subset),3)
        self.assertTrue((X[:,subset]==0).all() and np.isfinite(X).all())
        self.assertEqual(self.enc.named_transformers_['num'][1].n_samples_seen_,5634)
        p['TotalCharges']='typo'
        with self.assertRaises(ValueError): self.ns['transform'](self.enc,p)

    def test_fictional_customer(self):
        raw=source('example =').split('assert set')[0]
        ns={'pd':pd}
        exec(raw,ns)
        self.assertEqual(len(ns['example'].columns),19)
        X=self.ns['transform'](self.enc,ns['example'])
        self.assertEqual(X.shape,(1,47))
        y=self.train.Churn.eq('Yes').to_numpy(int)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            for bal,answer in [(False,.82403220739),(True,.92825839745)]:
                m=fit_numpy(self.X,y,balanced=bal)
                self.assertAlmostEqual(predict_score(X,m).item(),answer,places=8)
                self.assertEqual(predict(X,m).item(),1)

if __name__=='__main__':
    unittest.main(verbosity=2)
