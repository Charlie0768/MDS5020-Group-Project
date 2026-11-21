"""Check compression against original token IDs, vectors, final predictions and outer folds."""
import hashlib
import json
from pathlib import Path
import random
import socket
import time
import joblib
import numpy as np
from openpyxl import load_workbook
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer
from inference_runtime import NativeTokenizer, CompactSemanticEncoder
from r2_models import make_model, positive_probability

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'sentiment_round2'
def read(path):
    return json.loads(path.read_text())
def save(name,value):
    (ROOT/'results'/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))
book=load_workbook(ROOT.parent/'Subtask1-sentiment_analysis/training_news-sentiment.xlsx',read_only=True,data_only=True)
data=list(book.active.values)[1:];book.close()
texts=np.asarray([x[1] for x in data],dtype=object);labels=np.asarray([x[2] for x in data],dtype=int)
original_vectors=np.load(OLD/'assets/embeddings.npy')
old_tokenizer=Tokenizer.from_file(str(OLD/'assets/encoder/tokenizer.json'));old_tokenizer.no_padding()
new_tokenizer=NativeTokenizer(ROOT/'assets/encoder/tokenizer.model')
for text in texts:
    assert old_tokenizer.encode(text).ids==new_tokenizer.encode_ids(text)
rng=random.Random(20261121)
pieces=['A','hello','  ','\t','\n','净利润','增长','😀','𠮷','<mask>','<s>','</s>','<pad>','<unk>','。','\u00a0','\u200b','e\u0301','\u0085','＄','%.']
stress=[''.join(rng.choices(pieces,k=rng.randrange(1,30))) for _ in range(2000)]+['word '*200,'公司净利润增长。'*100]
for text in stress:
    assert old_tokenizer.encode(text).ids==new_tokenizer.encode_ids(text)
del old_tokenizer,new_tokenizer
original_connect,original_connect_ex=socket.socket.connect,socket.socket.connect_ex
def reject(*args,**kwargs):
    raise AssertionError('Network attempted')
socket.socket.connect=reject;socket.socket.connect_ex=reject
try:
    start=time.perf_counter();encoder=CompactSemanticEncoder(ROOT/'assets/encoder');vectors=encoder.encode(texts)
    seconds=time.perf_counter()-start
finally:
    socket.socket.connect=original_connect;socket.socket.connect_ex=original_connect_ex
delta=float(np.max(np.abs(vectors-original_vectors)))
np.testing.assert_allclose(vectors,original_vectors,rtol=2e-5,atol=2e-6)
report={'token_ids_match':len(texts),'additional_tokenizer_cases':len(stress),
        'offline_load_and_encoding_passed':True,'max_vector_absolute_difference':delta,
        'encoder_startup_and_all_rows_seconds':seconds,'outer_folds':[],'final_profiles':{}}
expected={}
for profile,filename in [('lightweight','sentiment_lightweight.joblib'),('medium','sentiment_medium.joblib'),('best','sentiment_round2.joblib')]:
    payload=joblib.load(ROOT/'models'/filename);selection=payload['selection']
    if profile=='best':
        a=positive_probability(payload['lexical'],texts);weight=selection['semantic_weight']
        old_p=(1-weight)*a+weight*positive_probability(payload['semantic'],original_vectors)
        new_p=(1-weight)*a+weight*positive_probability(payload['semantic'],vectors)
    else:
        old_p=positive_probability(payload['model'],texts if profile=='lightweight' else original_vectors)
        new_p=positive_probability(payload['model'],texts if profile=='lightweight' else vectors)
    threshold=selection['threshold'];before=np.where(old_p>threshold,1,-1);after=np.where(new_p>threshold,1,-1)
    np.testing.assert_array_equal(before,after)
    np.testing.assert_allclose(old_p,new_p,rtol=2e-5,atol=2e-6)
    expected[profile]=[{'sentiment':int(label),'probability':float(p if label==1 else 1-p)} for label,p in zip(before,old_p)]
    report['final_profiles'][profile]={'unchanged_labels':len(texts),'max_probability_difference':float(np.max(np.abs(old_p-new_p)))}
with threadpool_limits(limits=1):
    for fold,(train,valid) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261121).split(texts,labels),1):
        semantic=read(OLD/f'results/checkpoints/outer_{fold}_R4_semantic.json')
        selected=read(OLD/f'results/checkpoints/outer_{fold}_R6_selected.json')
        lexical=read(OLD/f"results/checkpoints/outer_{fold}_{selected['best']['lexical_stage']}.json")
        assert valid.tolist()==semantic['valid_indices']==selected['valid_indices']==lexical['valid_indices']
        model=make_model(semantic['best']['config'],seed=20261121+fold)
        model.fit(original_vectors[train],labels[train])
        new_p=positive_probability(model,vectors[valid]);old_p=np.asarray(semantic['positive_probabilities'])
        np.testing.assert_allclose(new_p,old_p,rtol=2e-5,atol=2e-6)
        weight=selected['best']['semantic_weight']
        blend=(1-weight)*np.asarray(lexical['positive_probabilities'])+weight*new_p
        result={'fold':fold}
        for name,p,reference in [('medium',new_p,semantic),('best',blend,selected)]:
            threshold=reference['best']['threshold']
            prediction=np.where(p>threshold,1,-1)
            np.testing.assert_array_equal(prediction,np.where(np.asarray(reference['positive_probabilities'])>threshold,1,-1))
            result[name+'_weighted_f1']=float(f1_score(labels[valid],prediction,average='weighted'))
        report['outer_folds'].append(result)
for profile in ['medium','best']:
    report[profile+'_mean_fold_f1']=float(np.mean([x[profile+'_weighted_f1'] for x in report['outer_folds']]))
save('compression_verification.json',report);save('expected_predictions.json',expected)
print(json.dumps(report,indent=2))
