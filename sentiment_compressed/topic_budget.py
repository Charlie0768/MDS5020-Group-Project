"""Small fixed-model topic experiments to estimate complexity and resource budget."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import time
import joblib
import numpy as np
from openpyxl import load_workbook
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/'Subtask2-topic_classification/training_news-topic.xlsx'
book=load_workbook(SOURCE,read_only=True,data_only=True)
rows=list(book.active.values)[1:]
book.close()
ids,texts,labels=zip(*rows)
texts=np.asarray(texts,dtype=object);labels=np.asarray(labels,dtype=str)
groups={}
for text,label in zip(texts,labels):
    key=re.sub(r'\s+','',text).casefold()
    groups.setdefault(key,[]).append(label)
lengths=np.asarray([len(x) for x in texts])
summary={'purpose':'Budget estimate using fixed lightweight baselines, not teammate final solution',
         'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'rows':len(rows),
         'label_counts':dict(Counter(labels)), 'characters':{'median':float(np.median(lengths)),
         'p95':float(np.percentile(lengths,95)), 'max':int(lengths.max())},
         'duplicate_groups':sum(len(x)>1 for x in groups.values()),
         'conflicting_duplicate_groups':sum(len(set(x))>1 for x in groups.values()),
         'models':[]}
(ROOT/'models/topic_probe').mkdir(exist_ok=True)
for name in ('sgd_10k','lr_40k'):
    def build():
        return Pipeline([('tfidf',TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,
                          max_features=10000 if name=='sgd_10k' else 40000,sublinear_tf=True,dtype=np.float32)),
                         ('classifier',SGDClassifier(loss='log_loss',alpha=1e-5,max_iter=1500,tol=1e-4,random_state=20261121)
                          if name=='sgd_10k' else OneVsRestClassifier(LogisticRegression(C=4,solver='liblinear',max_iter=1500,random_state=20261121)))])
    scores=[];oof=np.empty(len(labels),dtype=object);started=time.perf_counter()
    with threadpool_limits(limits=1):
        for fold,(train,valid) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261121).split(texts,labels),1):
            model=build();model.fit(texts[train],labels[train]);oof[valid]=model.predict(texts[valid])
            score=float(f1_score(labels[valid],oof[valid],average='weighted'));scores.append(score)
            print(name,fold,score,flush=True)
        final=build();final.fit(texts,labels)
    path=ROOT/f'models/topic_probe/{name}.joblib';joblib.dump(final,path,compress=3)
    summary['models'].append({'name':name,'fold_f1':scores,'mean_f1':float(np.mean(scores)),
                             'seconds_cv_and_fit':time.perf_counter()-started,'model_bytes':path.stat().st_size,
                             'confusion_matrix':confusion_matrix(labels,oof,labels=final.classes_).tolist(),
                             'classes':final.classes_.tolist()})
    (ROOT/'results/topic_budget.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
