"""Select only from inner scores and independently recompute paired comparisons."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,confusion_matrix
from experiment import ROOT,OLD,STYLES,data,aggregate,metrics,dump

def read(path):return json.loads(path.read_text())
def load_oof(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return {int(x['doc_id']):x for x in csv.DictReader(f)}
ids,texts,y=data()
for fold in range(1,6):
    candidates=[]
    for stage in ['R3_nb','R4_semantic','R5_blend']:
        old=read(OLD/f'checkpoints/outer_{fold}_{stage}.json')
        candidates.append({'stage':'original_'+stage,'choice':{k:v for k,v in old['best'].items() if k not in ['inner_probabilities','inner_fold_ids']},
                           'probabilities':old['positive_probabilities'],'valid_indices':old['valid_indices'],'fold':fold,'seconds':0,'metrics':old['metrics']})
    for style in STYLES:
        for stage in [style,style+'_blend']:
            candidates.append(read(ROOT/f'results/checkpoints/outer_{fold}_{stage}.json'))
    selected=max(candidates,key=lambda r:r['choice']['inner_f1'])
    dump(ROOT/f'results/checkpoints/outer_{fold}_selected.json',{**selected,'selected_stage':selected['stage'],'stage':'selected'})
aggregate(ids,texts,y)
old=load_oof(OLD/'R6_selected_oof.csv');oldlex=load_oof(OLD/'R3_nb_oof.csv')
oldmean={x['stage']:x['mean_f1'] for x in read(OLD/'comparison.json')}
audit=[]
for entry in read(ROOT/'results/comparison.json'):
    rows=load_oof(ROOT/f"results/{entry['stage']}_oof.csv");assert set(rows)==set(map(int,ids))
    labels=np.array([int(rows[int(i)]['true_label']) for i in ids]);pred=np.array([int(rows[int(i)]['predicted_label']) for i in ids]);folds=np.array([int(rows[int(i)]['fold']) for i in ids])
    np.testing.assert_array_equal(labels,y)
    assert all(rows[int(i)]['fold']==old[int(i)]['fold'] for i in ids)
    scores=[float(f1_score(y[folds==k],pred[folds==k],average='weighted')) for k in range(1,6)]
    np.testing.assert_allclose(scores,entry['fold_f1'],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(confusion_matrix(y,pred,labels=[-1,1]),entry['confusion_matrix'])
    prev=old if entry['stage'].endswith('_blend') or entry['stage']=='selected' else oldlex
    previous=np.array([int(prev[int(i)]['predicted_label']) for i in ids])
    delta=np.array(scores)-np.array([x['fold_f1'] for x in read(OLD/'comparison.json') if x['stage']==('R6_selected' if prev is old else 'R3_nb')][0])
    audit.append({'stage':entry['stage'],'reference':'original_blend' if prev is old else 'original_NB_LR',
                  'delta_mean_pp':float(np.mean(delta)*100),'delta_fold_pp':(delta*100).tolist(),
                  'corrected':int(np.sum((previous!=y)&(pred==y))),'new_errors':int(np.sum((previous==y)&(pred!=y))),
                  'errors':int(np.sum(pred!=y))})
snapshot_path=ROOT/'results/previous_snapshot.json'
preservation={'checked_previous_files':0,'all_previous_files_unchanged':None,
              'preservation_scope':'Original local archive unavailable in public clone; score audit remains independent.'}
if snapshot_path.exists():
    snapshot=read(snapshot_path)
    if all((ROOT.parent/name).is_file() for name in snapshot):
        assert all(hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==sha for name,sha in snapshot.items())
        preservation={'checked_previous_files':len(snapshot),'all_previous_files_unchanged':True}
dump(ROOT/'results/independent_audit.json',{'passed':True,**preservation,'rows_per_stage':len(y),'comparisons':audit})
print(json.dumps(audit,indent=2))
