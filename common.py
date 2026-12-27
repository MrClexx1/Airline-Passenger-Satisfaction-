"""Shared protocol. Run from the repository root with Python 3.11+."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import get_scorer, confusion_matrix
from sklearn.base import clone
from threadpoolctl import threadpool_limits

SEED=308
OUT=Path("results")
OUT.mkdir(exist_ok=True)
METRICS=['f1_macro','balanced_accuracy','roc_auc','recall']
CATS=['Gender','Customer Type','Type of Travel','Class']
def split():
    data=pd.concat([pd.read_csv('data/raw/'+name+'.csv') for name in ['train','test']],ignore_index=True)
    y=data.pop('satisfaction')
    assert set(y)=={'satisfied','neutral or dissatisfied'}
    y=y.eq('satisfied').astype(int)
    X=data.drop(columns=['id','Unnamed: 0'],errors='ignore')
    assert X.shape==(129880,22)
    return train_test_split(X,y,stratify=y,test_size=.2,random_state=SEED)

def search(path):
    if path=='Full': sel='passthrough'
    elif path=='ANOVA': sel=SelectKBest(f_classif,k=16)
    elif path=='Tree': sel=SelectFromModel(DecisionTreeClassifier(max_depth=8,class_weight='balanced',random_state=SEED),threshold=-np.inf,max_features=14)
    else: raise ValueError(path)
    X,T,y,t=split()
    cv=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(X,y))
    kw=dict(class_weight='balanced',random_state=SEED)
    specs=[
        ('Dummy',DummyClassifier(strategy='most_frequent'),{}),
        ('Logistic',LogisticRegression(max_iter=600,**kw),{'model__C':[.1,1.]}),
        ('Decision tree',DecisionTreeClassifier(**kw),{'model__max_depth':[8,16]}),
        ('Random forest',RandomForestClassifier(n_estimators=50,n_jobs=1,**kw),{'model__min_samples_leaf':[1,5]}),
        ('Extra trees',ExtraTreesClassifier(n_estimators=50,n_jobs=1,**kw),{'model__min_samples_leaf':[1,5]})]
    rows=[]; fits={}
    for name,model,grid in specs:
        num=[SimpleImputer(strategy='median')]
        if name=='Logistic': num.append(StandardScaler())
        pre=ColumnTransformer([('numeric',make_pipeline(*num),[c for c in X if c not in CATS]),
            ('category',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(drop='if_binary',handle_unknown='ignore',sparse_output=False)),CATS)],verbose_feature_names_out=False)
        pipe=Pipeline([('prepare',pre),('select',clone(sel) if path!='Full' else sel),('model',model)])
        gs=GridSearchCV(pipe,grid,cv=cv,scoring=METRICS,refit='f1_macro',return_train_score=True,n_jobs=2,error_score='raise')
        start=perf_counter()
        with threadpool_limits(1): gs.fit(X,y)
        i=gs.best_index_; r=gs.cv_results_; best=gs.best_estimator_
        cols=best[:-1].get_feature_names_out().tolist()
        row=dict(path=path,model=name,k=len(cols),settings=str(gs.best_params_),seconds=round(perf_counter()-start,2),fit_seconds=gs.refit_time_,train=r['mean_train_f1_macro'][i])
        for m in METRICS:
            row[m]=r['mean_test_'+m][i];row[m+'_sd']=r['std_test_'+m][i]
        row['gap']=row['train']-row['f1_macro']
        rows.append(row);fits[name]=best
        print(path,name,round(row['f1_macro'],5),row['seconds'],flush=True)
    (OUT/(path+'_features.txt')).write_text('\n'.join(cols),encoding='utf8')
    pd.DataFrame(rows).to_csv(OUT/(path+'_cv.csv'),index=False)
    return rows,fits
