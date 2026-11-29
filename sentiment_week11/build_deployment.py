"""Build an inference-only Week11 bundle; keep fitted parameters unchanged."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
TARGET=ROOT/'deploy/sentiment_week11'
if TARGET.exists():raise RuntimeError('Output already exists; retain it or choose a fresh output directory.')
TARGET.mkdir(parents=True)
for name in ['features.py','candidate_model.py']:
    text=(ROOT/name).read_text()
    if name=='features.py':
        text=text.replace("sys.path.insert(0,str(ROOT.parent/'sentiment_round2'))\n",'')
        text=text.replace('maxsize=50000','maxsize=1024')
    else:
        text=text.replace('from experiment import classifier\n','')
        text=text.replace('    def fit(self,texts,y):\n','    def fit(self,texts,y):\n        from experiment import classifier  # Training uses the research source, not this runtime bundle.\n')
    (TARGET/name).write_text(text)
for name in ['r2_models.py','sentiment_features.py']:
    shutil.copyfile(ROOT.parent/'sentiment_round2'/name,TARGET/name)
shutil.copyfile(ROOT.parent/'sentiment_compressed/inference_runtime.py',TARGET/'inference_runtime.py')
shutil.copytree(ROOT.parent/'sentiment_compressed/assets/encoder',TARGET/'assets/encoder',
                ignore=shutil.ignore_patterns('model_qint8_arm64.onnx','tokenizer.json','tokenizer_config.json','config.json',
                    'special_tokens_map.json','sentence_bert_config.json','1_Pooling','.cache','README.md','provenance.json'))
(TARGET/'models').mkdir()
shutil.copyfile(ROOT/'models/candidate.joblib',TARGET/'models/candidate.joblib')
with (ROOT/'assets/LM_1993_2025.csv').open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
categories=['Negative','Positive','Uncertainty','Litigious','Strong_Modal','Weak_Modal','Constraining']
active=[{k:r[k] for k in ['Word']+categories} for r in rows if any(float(r[k])>0 for k in categories)]
with (TARGET/'assets/LM_1993_2025.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['Word']+categories);writer.writeheader();writer.writerows(active)
for source,destination in [('corpora/wordnet.zip','corpora/wordnet.zip'),
                           ('corpora/stopwords/english','corpora/stopwords/english'),
                           ('corpora/stopwords/README','corpora/stopwords/README')]:
    dst=TARGET/'assets/nltk_data'/destination;dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/'assets/nltk_data'/source,dst)
shutil.copytree(ROOT/'assets/nltk_data/taggers/averaged_perceptron_tagger_eng',
                TARGET/'assets/nltk_data/taggers/averaged_perceptron_tagger_eng')
requirements=(ROOT.parent/'sentiment_compressed/requirements-semantic.txt').read_text()
requirements+='nltk==3.9.2\nregex==2026.11.25\ntqdm==4.70.1\n'
(TARGET/'requirements.txt').write_text(requirements)
modelinfo={'selection':json.loads((ROOT/'results/final_selection.json').read_text())['best'],
           'full_selection_cv':0.8769308503694736,'fixed_candidate_family_cv':0.8771035995273501,
           'lm_source':'https://sraf.nd.edu/loughranmcdonald-master-dictionary/',
           'lm_version':'1993-2025','lm_academic_use':True,'lm_active_rows':len(active),
           'lm_original_sha256':hashlib.sha256((ROOT/'assets/LM_1993_2025.csv').read_bytes()).hexdigest(),
           'runtime_changes':['Keep only active LM category entries; all-zero entries contribute zero',
                              'Bound deterministic token-processing cache to 1024 entries',
                              'Omit research imports and unused NLP languages'],
           'runtime_scope':'New optional Week11 package; previous v1.0.0 tiers unchanged. CPU macOS tested, final Linux required.'}
(TARGET/'MODEL_INFO.json').write_text(json.dumps(modelinfo,ensure_ascii=False,indent=2))
shutil.copyfile(ROOT/'runtime_predict.py',TARGET/'predict.py')
shutil.copyfile(ROOT.parent/'sentiment_compressed/app.py',TARGET/'app.py')
print('Built',TARGET,'files',len(list(TARGET.rglob('*'))),'active LM rows',len(active))
