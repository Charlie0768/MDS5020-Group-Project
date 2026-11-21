"""Recreate deployment classifiers and source tokenizer files from the preserved round-two delivery."""
import json
from pathlib import Path
import shutil
import joblib

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'sentiment_round2'
(ROOT/'models').mkdir(exist_ok=True)
(ROOT/'assets/encoder/onnx').mkdir(parents=True,exist_ok=True)
for filename in ['sentiment_round2.joblib','sentiment_lightweight.joblib']:
    shutil.copyfile(SOURCE/'models'/filename,ROOT/'models'/filename)
for filename in ['tokenizer.json','APACHE-2.0.txt']:
    shutil.copyfile(SOURCE/'assets/encoder'/filename,ROOT/'assets/encoder'/filename)
payload=joblib.load(ROOT/'models/sentiment_round2.joblib')
state=json.loads((SOURCE/'results/checkpoints/search_full_R4_semantic.json').read_text())
best=max(state['scores'],key=lambda x:x['inner_f1'])
assert best['config']==payload['selection']['semantic_config']
selection={'stage':'R4_semantic',**{k:best[k] for k in ['config','threshold','inner_f1']}}
joblib.dump({'selection':selection,'classes':[-1,1],'signature':payload['signature'],'model':payload['semantic']},
            ROOT/'models/sentiment_medium.joblib',compress=3)
print('Prepared unchanged classifiers and tokenizer source; next run build_sentencepiece.py and split_embeddings.py.')
