"""Lock every configuration before evaluating the held-out records."""
from common import *
from sklearn.metrics import f1_score, recall_score

PATHS=['Full','ANOVA','Tree']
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
            pd.Series(imp,index=names,name='importance').sort_values(ascending=False).to_csv(OUT/'importance.csv')
            for field in ['Gender','Class','Online boarding']:
                for key in sorted(T[field].unique()):
                    mask=T[field]==key
                    tn,fp,fn,tp=confusion_matrix(t[mask],pred[mask]).ravel()
                    groups.append([field,key,int(mask.sum()),f1_score(t[mask],pred[mask],average='macro'),tp/(tp+fn),fp/(fp+tn),int(fp),int(fn)])
    pd.DataFrame(groups,columns=['feature','group','n','macro','recall','fpr','FP','FN']).to_csv(OUT/'audit.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
if __name__=='__main__':
    final({path:search(path) for path in PATHS})
