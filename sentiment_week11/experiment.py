"""Paired five-fold experiments using original round-two split and inner semantic checkpoints."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ.setdefault(key,'1')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, ComplementNB, BernoulliNB
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score,confusion_matrix,classification_report
from threadpoolctl import threadpool_limits
from features import ROOT,make_features,processed,lm_features,NBWeight
sys.path.insert(0,str(ROOT.parent/'sentiment_round2'))
from run import data,choose_threshold,dump,save_csv,SEED

OLD=ROOT.parent/'sentiment_round2/results'
STYLES=['lemma','stop','lemma_stop','lm','lemma_stop_lm','pure_nb']
GRID=[{'C':c,'weight':w,'alpha':a} for a in [.5,1.] for c in [.5,2.,8.] for w in ['none','balanced']]
NBGRID=[{'kind':kind,'alpha':a} for kind in ['multinomial','complement','bernoulli'] for a in [.1,.5,1.,2.]]
def read(path):return json.loads(path.read_text())
def probabilities(model,X):return model.predict_proba(X)[:,list(model.classes_).index(1)]
def classifier(config,pure=False):
    if pure:return {'multinomial':MultinomialNB,'complement':ComplementNB,'bernoulli':BernoulliNB}[config['kind']](alpha=config['alpha'])
    return LogisticRegression(C=config['C'],class_weight=None if config['weight']=='none' else 'balanced',
                              solver='liblinear',max_iter=3000,random_state=SEED)
def transform_counts(train,valid,y,config,pure,extra_train=None,extra_valid=None):
    if pure:return train,valid
    weight=NBWeight(alpha=config['alpha']).fit(train,y)
    a,b=weight.transform(train),weight.transform(valid)
    if extra_train is not None:a=sparse.hstack([a,extra_train],format='csr');b=sparse.hstack([b,extra_valid],format='csr')
    return a,b
def best_search(style,texts,y,seed,key):
    path=ROOT/f'results/checkpoints/search_{key}_{style}.json'
    if path.exists():return read(path)
    pure=style=='pure_nb';grid=NBGRID if pure else GRID
    inner=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(texts,y));fold_ids=np.zeros(len(y),dtype=int)
    p=np.zeros((len(grid),len(y)));times=np.zeros(len(grid))
    for j,(tr,va) in enumerate(inner):
        fold_ids[va]=j;features=make_features('base' if pure else style)
        a=features.fit_transform(texts[tr],y[tr]);b=features.transform(texts[va])
        ea,eb=(lm_features(texts[tr]),lm_features(texts[va])) if 'lm' in style else (None,None)
        for k,config in enumerate(grid):
            start=time.perf_counter();X,V=transform_counts(a,b,y[tr],config,pure,ea,eb)
            model=classifier(config,pure);model.fit(X,y[tr]);p[k,va]=probabilities(model,V);times[k]+=time.perf_counter()-start
    rows=[]
    for config,probs,seconds in zip(grid,p,times):
        score,threshold=choose_threshold(y,probs,fold_ids)
        rows.append({'config':config,'inner_f1':score,'threshold':threshold,'inner_probabilities':probs.tolist(),'seconds_classifier':float(seconds)})
    result={'style':style,**max(rows,key=lambda r:r['inner_f1']),'inner_fold_ids':fold_ids.tolist(),'candidates':rows}
    dump(path,result);print(key,style,'INNER',result['inner_f1'],result['config'],flush=True)
    return result
def fit_predict(style,choice,texts,y,valid):
    pure=style=='pure_nb';features=make_features('base' if pure else style)
    a=features.fit_transform(texts,y);b=features.transform(valid)
    ea,eb=(lm_features(texts),lm_features(valid)) if 'lm' in style else (None,None)
    a,b=transform_counts(a,b,y,choice['config'],pure,ea,eb)
    model=classifier(choice['config'],pure);model.fit(a,y)
    return probabilities(model,b)
def blend(choice,semantic,y):
    fold_ids=np.asarray(choice['inner_fold_ids']);assert choice['inner_fold_ids']==semantic['inner_fold_ids']
    options=[]
    for w in [.25,.5,.75]:
        p=(1-w)*np.asarray(choice['inner_probabilities'])+w*np.asarray(semantic['inner_probabilities'])
        score,t=choose_threshold(y,p,fold_ids)
        options.append({'style':choice['style']+'_blend','inner_f1':score,'threshold':t,'semantic_weight':w})
    return max(options,key=lambda x:x['inner_f1'])
def metrics(y,p,t):
    pred=np.where(p>t,1,-1)
    return {'weighted_f1':float(f1_score(y,pred,average='weighted')),'confusion_matrix':confusion_matrix(y,pred,labels=[-1,1]).tolist()}
def aggregate(ids,texts,y):
    paths=list((ROOT/'results/checkpoints').glob('outer_*.json'));stages=sorted({read(p)['stage'] for p in paths})
    results=[]
    for stage in stages:
        folds=[read(ROOT/f'results/checkpoints/outer_{k}_{stage}.json') for k in range(1,6) if (ROOT/f'results/checkpoints/outer_{k}_{stage}.json').exists()]
        if len(folds)!=5:continue
        rows=[];pred=np.zeros(len(y),int)
        for fold in folds:
            for i,p in zip(fold['valid_indices'],fold['probabilities']):
                label=1 if p>fold['choice']['threshold'] else -1;pred[i]=label
                rows.append({'doc_id':int(ids[i]),'fold':fold['fold'],'text':texts[i],'true_label':int(y[i]),'predicted_label':label,'positive_probability':p,'threshold':fold['choice']['threshold']})
        scores=[f['metrics']['weighted_f1'] for f in folds]
        entry={'stage':stage,'fold_f1':scores,'mean_f1':float(np.mean(scores)),'std':float(np.std(scores,ddof=1)),
               'confusion_matrix':confusion_matrix(y,pred,labels=[-1,1]).tolist(),'classification_report':classification_report(y,pred,output_dict=True),
               'seconds':sum(f['seconds'] for f in folds)}
        for name,mask in [('cjk',np.asarray([any('\u3400'<=c<='\u9fff' for c in t) for t in texts]))]:
            entry[name+'_f1']=float(f1_score(y[mask],pred[mask],average='weighted'));entry['no_'+name+'_f1']=float(f1_score(y[~mask],pred[~mask],average='weighted'))
        results.append(entry);save_csv(ROOT/f'results/{stage}_oof.csv',rows)
    dump(ROOT/'results/comparison.json',results)
    if results:save_csv(ROOT/'results/comparison.csv',[{'stage':r['stage'],'mean_f1':r['mean_f1'],'std':r['std'],**{f'fold_{i}':v for i,v in enumerate(r['fold_f1'],1)}} for r in results])
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--style',choices=STYLES+['all'],default='all');args=parser.parse_args()
    ids,texts,y=data();styles=STYLES if args.style=='all' else [args.style]
    spec={'data_sha256':hashlib.sha256((ROOT.parent/'Subtask1-sentiment_analysis/training_news-sentiment.xlsx').read_bytes()).hexdigest(),
          'source_sha256':hashlib.sha256((ROOT/'features.py').read_bytes()+(ROOT/'experiment.py').read_bytes()).hexdigest(),
          'lm_sha256':hashlib.sha256((ROOT/'assets/LM_1993_2025.csv').read_bytes()).hexdigest(),
          'styles':STYLES,'grid':GRID,'nbgrid':NBGRID,'seed':SEED,'inner':3,'outer':5,
          'thresholds':[.35,.4,.45,.5,.55,.6,.65],'blend_weights':[.25,.5,.75],
          'caveat':'Development comparison on reused folds after previous error inspection; not fresh hidden-test evaluation'}
    path=ROOT/'results/protocol.json'
    if path.exists():assert read(path)==spec,'Source/protocol changed; use a separate experiment'
    else:dump(path,spec)
    with threadpool_limits(limits=1):
        # Pure deterministic token processing has no fitted statistics or course-label access.
        for style in styles:
            for text in texts:processed(text,lemma='lemma' in style,stop='stop' in style)
            for fold,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(texts,y),1):
                out=ROOT/f'results/checkpoints/outer_{fold}_{style}.json'
                if out.exists():continue
                start=time.perf_counter();choice=best_search(style,texts[tr],y[tr],SEED+fold,fold)
                p=fit_predict(style,choice,texts[tr],y[tr],texts[va])
                semantic=read(OLD/f'checkpoints/outer_{fold}_R4_semantic.json');assert va.tolist()==semantic['valid_indices']
                result={'stage':style,'fold':fold,'valid_indices':va.tolist(),'choice':{k:v for k,v in choice.items() if k not in ['inner_probabilities','inner_fold_ids','candidates']},
                        'probabilities':p.tolist(),'metrics':metrics(y[va],p,choice['threshold']),'seconds':time.perf_counter()-start}
                dump(out,result)
                option=blend(choice,semantic['best'],y[tr]);w=option['semantic_weight']
                bp=(1-w)*p+w*np.asarray(semantic['positive_probabilities'])
                br={**result,'stage':style+'_blend','choice':option,'probabilities':bp.tolist(),'metrics':metrics(y[va],bp,option['threshold'])}
                dump(ROOT/f'results/checkpoints/outer_{fold}_{style}_blend.json',br)
                print('OUTER',style,fold,result['metrics']['weighted_f1'],'BLEND',br['metrics']['weighted_f1'],flush=True)
                aggregate(ids,texts,y)
    aggregate(ids,texts,y)
if __name__=='__main__':main()
