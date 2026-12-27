"""Read frozen results so the two notebooks never re-open the holdout for tuning."""
import pandas as pd
from common import METRICS, OUT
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
