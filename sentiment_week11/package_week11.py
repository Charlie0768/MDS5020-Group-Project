"""Create optional Week11 runtime ZIP; check extracted predictions in clean offline Python."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parent;TARGET=ROOT/'deploy/sentiment_week11'
parser=argparse.ArgumentParser();parser.add_argument('--python',type=Path,required=True);args=parser.parse_args()
measurement=json.loads((ROOT/'results/deployment_measurement.json').read_text())
assert len(measurement['runs'])==2
assert all(x['all_6466_predictions_match'] and x['peak_rss_mb']<900 for x in measurement['runs'])
info=json.loads((TARGET/'MODEL_INFO.json').read_text());info['deployment_measurement']=measurement
(TARGET/'MODEL_INFO.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
single,joint=measurement['runs']
readme=f'''# Week11 情感优化：独立可选部署包

本包接口兼容原 `Round2Predictor().predict(news_text)`，只用于情感任务。旧三档包继续有效。

- 包含选模流程的外层五折平均 weighted F1：**0.8769308504**。
- 固定组合方案的外层均值：0.8771035995；内层调参分数不能替代外层成绩。
- 本地独立服务峰值：{single['peak_rss_mb']:.1f} MB，平均 HTTP {single['sentiment_http']['mean_ms']:.2f} ms。
- 与旧主题轻量基线同进程峰值：{joint['peak_rss_mb']:.1f} MB。不是组员最终主题模型的验收结果。
- 测量环境：macOS ARM64、CPU、单 worker，包含启动及长输入；最终 Linux 容器仍需确认总 RAM≤900 MB。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py '公司预计净利润增长30%'
python -m uvicorn app:app --host 0.0.0.0 --port 5020 --workers 1
```

启动时加载本地语义编码器、词性模型、WordNet、停用词、金融词典与分类器。推理不联网。
请求为 `POST /predict_sentiment`，JSON `{{"news_text":"..."}}`。输出整数 sentiment 与对应类别的浮点 probability。
正类阈值为 0.60；返回负类时给出 1−正类概率，概率可能低于 0.5。

本包仅包含一个版本，部署时无需同时加载旧高档。集成服务可将 SENTIMENT_DIR 指向本目录，保持原调用接口；额外依赖以本包 requirements.txt 为准。
`features.py` 的确定性缓存被限制为 1024 项，LM CSV 仅保留有效分类词，经过全部 6466 条概率核对。
包内不带原训练数据或实验日志。训练源码与资源校验值见 GitHub 分支 codex/week11-sentiment 的 sentiment_week11/。

## 资源来源

MiniLM 来自 sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2，固定 revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42，Apache-2.0 文本随编码器提供。
LM 词典来自 https://sraf.nd.edu/loughranmcdonald-master-dictionary/ ，1993–2025 版，作者允许学术研究使用；本包保留有效词的七类标记，并不授权商业用途。
NLTK 的 WordNet、averaged_perceptron_tagger_eng、英语 stopwords 来自 NLTK 官方数据仓库；WordNet 的许可保留在 wordnet.zip 中，stopwords README 随资源提供。
模型来源、变换与校验值详见 MODEL_INFO.json 和 CHECKSUMS.sha256。
'''
(TARGET/'README.md').write_text(readme,encoding='utf-8')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
files=sorted(p for p in TARGET.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='CHECKSUMS.sha256')
checksums=''.join(f'{sha(p)}  {p.relative_to(TARGET).as_posix()}\n' for p in files)
(TARGET/'CHECKSUMS.sha256').write_text(checksums)
archive=ROOT.parent/'sentiment_deploy_week11.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for file in files+[TARGET/'CHECKSUMS.sha256']:z.write(file,Path(TARGET.name)/file.relative_to(TARGET))
book=load_workbook(ROOT.parent/'Subtask1-sentiment_analysis/training_news-sentiment.xlsx',read_only=True,data_only=True)
texts=[r[1] for r in list(book.active.values)[1:]];book.close()
# Compare against recorded research-model probabilities, not against the exported runtime itself.
import sys
import joblib
import numpy as np
from candidate_model import predict_probabilities
payload=joblib.load(ROOT/'models/candidate.joblib')
p=predict_probabilities(payload,texts,np.load(ROOT.parent/'sentiment_round2/assets/embeddings.npy'))
indices=list(range(0,len(texts),25))
samples=[{'text':texts[i],'positive':float(p[i]),'label':1 if p[i]>.6 else -1} for i in indices]
with tempfile.TemporaryDirectory(prefix='week11-package-') as temporary:
    destination=Path(temporary)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;members=z.infolist();z.extractall(destination)
    for line in checksums.splitlines():
        digest,name=line.split('  ',1);assert sha(destination/TARGET.name/name)==digest
    samplefile=destination/'samples.json';samplefile.write_text(json.dumps(samples,ensure_ascii=False))
    code='''import socket,json,sys,importlib.util
for name in ['torch','transformers','onnx','tokenizers','openpyxl']:
    assert importlib.util.find_spec(name) is None,name
def reject(*args,**kwargs):raise AssertionError('Unexpected network connection')
socket.socket.connect=reject;socket.socket.connect_ex=reject
from predict import Round2Predictor
m=Round2Predictor()
samples=json.load(open(sys.argv[1]))
for sample in samples:
    actual=m.predict(sample['text']);assert actual['sentiment']==sample['label']
    expected=sample['positive'] if sample['label']==1 else 1-sample['positive']
    assert abs(actual['probability']-expected)<1e-10
print(len(samples))
'''
    result=subprocess.run([str(args.python.absolute()),'-c',code,str(samplefile)],cwd=destination/TARGET.name,text=True,capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr)
report={'zip':archive.name,'sha256':sha(archive),'zip_bytes':archive.stat().st_size,
        'uncompressed_bytes':sum(x.file_size for x in members),'members':len(members),
        'zip_and_all_checksums_passed':True,'extracted_offline_clean_environment_samples':int(result.stdout.strip())}
(ROOT/'results/deployment_package.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
