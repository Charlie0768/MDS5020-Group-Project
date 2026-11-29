"""Download the exact public NLP resources used for this research, with SHA-256 checks."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parent
provenance=json.loads((ROOT/'results/resource_provenance.json').read_text())
items=[('assets/LM_1993_2025.csv',provenance['lm']['url'])]
for name in ['corpora/wordnet.zip','corpora/stopwords.zip','taggers/averaged_perceptron_tagger_eng.zip']:
    items.append(('assets/nltk_data/'+name,'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/'+name))
for relative,url in items:
    path=ROOT/relative;path.parent.mkdir(parents=True,exist_ok=True);expected=provenance['files'][relative]
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        with urllib.request.urlopen(url,timeout=90) as response:data=response.read()
        if hashlib.sha256(data).hexdigest()!=expected:
            raise RuntimeError('Public source changed: '+relative+'; do not silently change this experiment.')
        path.write_bytes(data)
    if path.name in ['stopwords.zip','averaged_perceptron_tagger_eng.zip']:
        with zipfile.ZipFile(path) as archive:
            for item in archive.namelist():
                if Path(item).is_absolute() or '..' in Path(item).parts:raise RuntimeError('Unsafe resource ZIP')
            archive.extractall(path.parent)
    print('Verified',relative)
