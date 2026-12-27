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


import matplotlib.pyplot as plt
def explore():
    X,T,y,t=split()
    summary=X.describe(include='all').T
    summary['missing_pct']=X.isna().mean()*100
    summary.to_csv(OUT/'dictionary_stats.csv')
    print('Training',X.shape,'target counts',y.value_counts().to_dict(),'duplicate rows with label',X.assign(y=y).duplicated().sum())
    print('Missing values:',X.isna().sum().loc[lambda z:z>0].to_dict())
    print(X.select_dtypes('number').agg(['min','max','median']).T)
    for c in CATS: print(c,X[c].unique())
    corr=X.corr(numeric_only=True)
    print(corr.where(np.triu(np.ones(corr.shape),1).astype(bool)).stack().sort_values().tail())
    delay=X['Arrival Delay in Minutes']
    print('Delay p99',delay.quantile(.99),'above 180 min',delay.gt(180).sum())
    fig,axes=plt.subplots(2,2,figsize=(11,6.4),layout='constrained')
    for ax,(col,title,xlab) in zip(axes.flat,[('target','A. Training classes','Survey label'),('Age','B. Passenger ages','Age (years)'),('Online boarding','C. Online boarding and satisfaction','Recorded rating (code)'),('Class','D. Satisfaction by cabin','Cabin class')]):
        if col=='Age': ax.hist(X.Age,bins=16,color='#156580',edgecolor='white')
        elif col=='target': ax.bar(['Neutral / dissatisfied','Satisfied'],y.value_counts().sort_index(),color=['#156580','#d37539'])
        else:
            rate=100*y.groupby(X[col]).mean()
            ax.bar(rate.index,rate,color='#156580')
            ax.set_ylim(0,100)
            print(rate)
        ax.set(title=title,xlabel=xlab,ylabel='Survey records (count)' if col in ['Age','target'] else 'Satisfied (%)')
        ax.spines[['right','top']].set_visible(False)
    fig.savefig(OUT/'training.png',dpi=160)
    plt.close(fig)

"""Read frozen results so the two notebooks never re-open the holdout for tuning."""
import pandas as pd

def comparison(path):
    data=pd.read_csv(OUT/'comparison.csv')
    s=data[data.path.isin(['Full',path])].reset_index(drop=True)
    best=s.loc[s.f1_macro.idxmax()]
    print(f"{best.model} ({best.path}) has the highest mean validation macro F1 here, {best.f1_macro:.4f}. "
          f"It gains {best.f1_macro-s.iloc[0].f1_macro:.4f} over the majority baseline. "
          f"Its training minus validation gap is {best.gap:.4f}. "
          "The final test scores were withheld during selection.")
    view=s[['path','model','k','seconds','fit_seconds','train','gap']].copy()
    winners={}
    for metric in METRICS:
        view[metric]=[f'{v:.4f} ± {sd:.4f}' for v,sd in zip(s[metric],s[metric+'_sd'])]
        view['test_'+metric]=s['test_'+metric]
        for key in [metric,'test_'+metric]:
            winners[key]=s[key].eq(s[key].max())
    styles=pd.DataFrame('',index=view.index,columns=view.columns)
    for col,mask in winners.items():styles.loc[mask,col]='background-color: #ceeee8; font-weight: bold'
    return view.style.apply(lambda df:styles,axis=None).format(precision=4)

"""Lock every configuration before evaluating the held-out records."""

from sklearn.metrics import f1_score, recall_score

PATHS=['Full', 'ANOVA']
def final(runs):
    X,T,y,t=split()
    rows=[r for path in PATHS for r in runs[path][0]]
    winner=max(rows,key=lambda r:r['f1_macro'])
    print('Selected by CV:',winner['path'],winner['model'])
    groups=[]
    for row in rows:
        p,m=row['path'],row['model']
        fit=runs[p][1][m]
        pred=fit.predict(T)
        for metric in METRICS:
            row['test_'+metric]=get_scorer(metric)(fit,T,t)
        row.update(dict(zip(['TN','FP','FN','TP'],confusion_matrix(t,pred).ravel())))
        if row is winner:
            names=fit[:-1].get_feature_names_out()
            imp=fit[-1].feature_importances_ if hasattr(fit[-1],'feature_importances_') else abs(fit[-1].coef_[0])
            pd.Series(imp,index=names,name='importance').sort_values(ascending=False).to_csv(OUT/'ANOVA_importance.csv')
            for field in ['Gender','Class','Online boarding']:
                for key in sorted(T[field].unique()):
                    mask=T[field]==key
                    tn,fp,fn,tp=confusion_matrix(t[mask],pred[mask]).ravel()
                    groups.append([field,key,int(mask.sum()),f1_score(t[mask],pred[mask],average='macro'),tp/(tp+fn),fp/(fp+tn),int(fp),int(fn)])
    pd.DataFrame(groups,columns=['feature','group','n','macro','recall','fpr','FP','FN']).to_csv(OUT/'ANOVA_audit.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'ANOVA_individual.csv',index=False)

if __name__=='__main__':
    explore()
    final({path:search(path) for path in PATHS})
