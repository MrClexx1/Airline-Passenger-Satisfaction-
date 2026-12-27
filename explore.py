from common import *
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
if __name__=='__main__': explore()
