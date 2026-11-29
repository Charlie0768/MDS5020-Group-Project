"""Full-data inner selection and candidate export; keeps original published packages intact."""
import json
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from experiment import ROOT,OLD,STYLES,data,best_search,blend,dump,SEED
from candidate_model import LexicalModel,predict_probabilities

def read(path):return json.loads(path.read_text())
_,texts,y=data()
original=joblib.load(ROOT.parent/'sentiment_round2/models/sentiment_round2.joblib')
semantic=read(OLD/'checkpoints/search_full_R4_semantic.json')
semantic=max(semantic['scores'],key=lambda x:x['inner_f1'])
# Full-data inner folds match the original search seed and ordering.
from sklearn.model_selection import StratifiedKFold
fold_ids=np.zeros(len(y),int)
for i,(_,va) in enumerate(StratifiedKFold(3,shuffle=True,random_state=SEED).split(texts,y)):fold_ids[va]=i
semantic['inner_fold_ids']=fold_ids.tolist()
choices=[{'style':'original_R5_blend','inner_f1':original['selection']['inner_f1'],'threshold':original['selection']['threshold']}]
bests={}
started=time.perf_counter()
with threadpool_limits(limits=1):
    for style in STYLES:
        choice=best_search(style,texts,y,SEED,'full');bests[style]=choice
        choices.append({k:v for k,v in choice.items() if k not in ['candidates','inner_probabilities','inner_fold_ids']})
        choices.append(blend(choice,semantic,y))
    selected=max(choices,key=lambda x:x['inner_f1']);payload={'selection':selected}
    if selected['style']=='original_R5_blend':payload['original']=original
    else:
        style=selected['style'].removesuffix('_blend');payload['lexical']=LexicalModel(style,bests[style]['config']).fit(texts,y)
        if selected['style'].endswith('_blend'):payload['semantic']=original['semantic']
    vectors=np.load(ROOT.parent/'sentiment_round2/assets/embeddings.npy')
    reference=predict_probabilities(payload,texts,vectors)
    (ROOT/'models').mkdir(exist_ok=True)
    joblib.dump(payload,ROOT/'models/candidate.joblib',compress=3)
    reloaded=joblib.load(ROOT/'models/candidate.joblib')
    np.testing.assert_allclose(predict_probabilities(reloaded,texts,vectors),reference,rtol=0,atol=1e-14)
dump(ROOT/'results/final_selection.json',{'best':selected,'choices':choices,'seconds_full_search_and_export':time.perf_counter()-started,
     'reload_all_rows_matched':len(y),'scope':'Research candidate; published deployment ZIPs unchanged. Production latency and Linux resources require separate verification.'})
print(json.dumps(selected,indent=2))
