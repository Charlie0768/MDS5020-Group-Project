"""Offline end-to-end candidate predictions using the preserved compressed encoder."""
import hashlib
import json
import socket
import sys
import time
import joblib
import numpy as np
from experiment import ROOT,data,dump
from candidate_model import predict_probabilities
from features import processed
sys.path.insert(0,str(ROOT.parent/'sentiment_compressed'))
from inference_runtime import CompactSemanticEncoder

def reject(*args,**kwargs):raise AssertionError('Unexpected network connection')
socket.socket.connect=reject;socket.socket.connect_ex=reject
_,texts,y=data()
payload=joblib.load(ROOT/'models/candidate.joblib')
vectors=np.load(ROOT.parent/'sentiment_round2/assets/embeddings.npy')
expected=predict_probabilities(payload,texts,vectors)
processed.cache_clear()
encoder=CompactSemanticEncoder(ROOT.parent/'sentiment_compressed/assets/encoder')
start=time.perf_counter();actual=[]
for text in texts:
    actual.append(float(predict_probabilities(payload,[text],encoder.encode([text]))[0]))
np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)
threshold=payload['selection']['threshold']
np.testing.assert_array_equal(np.asarray(actual)>threshold,expected>threshold)
result={'offline_socket_connections_blocked':True,'checked_rows':len(texts),
        'max_probability_difference':float(np.max(np.abs(np.asarray(actual)-expected))),
        'all_labels_match':True,'raw_text_loop_seconds':time.perf_counter()-start,
        'scope':'Research candidate direct inference; not production HTTP, startup memory, or Linux Docker measurement',
        'model_sha256':hashlib.sha256((ROOT/'models/candidate.joblib').read_bytes()).hexdigest()}
if 'lexical' in payload:result['lexical_config']=payload['lexical'].config
dump(ROOT/'results/candidate_verification.json',result)
print(json.dumps(result,indent=2))
