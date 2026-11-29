"""Measure fresh clean-environment services and compare every response to the research model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import tempfile
import httpx
import joblib
import numpy as np
from openpyxl import load_workbook
import psutil
from candidate_model import predict_probabilities

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--python',type=Path,required=True);args=parser.parse_args()
python=args.python.absolute()
def data(name):
    w=load_workbook(ROOT.parent/name,read_only=True,data_only=True);rows=list(w.active.values)[1:];w.close()
    return [r[1] for r in rows]
texts=data('Subtask1-sentiment_analysis/training_news-sentiment.xlsx')
topics=data('Subtask2-topic_classification/training_news-topic.xlsx')
vectors=np.load(ROOT.parent/'sentiment_round2/assets/embeddings.npy')
payload=joblib.load(ROOT/'models/candidate.joblib');reference=predict_probabilities(payload,texts,vectors)
expected=[{'sentiment':1 if p>payload['selection']['threshold'] else -1,'positive':float(p)} for p in reference]
report={'environment':'macOS ARM64 CPU; clean deployment Python 3.12; single worker',
        'scope':'Local RSS sampled every 10 ms including startup and stress; not final Linux cgroup or teammate final topic model',
        'runs':[]}
def timing(x):return {'n':len(x),'total_seconds':sum(x),'mean_ms':float(np.mean(x)*1000),'p95_ms':float(np.percentile(x,95)*1000)}
for joint in [False,True]:
    env={**os.environ,'WEEK11_DEPLOY_DIR':str(ROOT/'deploy/sentiment_week11'),'TOKENIZERS_PARALLELISM':'false',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'}
    env.pop('SENTIMENT_PROFILE',None);env.pop('WEEK11_TOPIC_MODEL',None)
    if joint:env['WEEK11_TOPIC_MODEL']=str(ROOT.parent/'sentiment_compressed/models/topic_probe/sgd_10k.joblib')
    samples=[];stop=threading.Event();started=time.perf_counter()
    with (ROOT/f'results/service_{joint}.log').open('w') as log:
        child=subprocess.Popen([str(python),'-m','uvicorn','probe_server:app','--app-dir',str(ROOT),'--host','127.0.0.1',
                                '--port','5020','--workers','1','--no-access-log'],cwd=ROOT/'deploy/sentiment_week11',env=env,stdout=log,stderr=log)
        process=psutil.Process(child.pid)
        def sample():
            while not stop.is_set():
                try:samples.append(process.memory_info().rss)
                except psutil.Error:break
                stop.wait(.01)
        thread=threading.Thread(target=sample,daemon=True);thread.start()
        result={'joint_topic_probe':joint}
        try:
            with httpx.Client(base_url='http://127.0.0.1:5020',trust_env=False,timeout=60) as client:
                for _ in range(400):
                    if child.poll() is not None:raise RuntimeError(Path(log.name).read_text())
                    try:
                        r=client.post('/predict_sentiment',json={'news_text':texts[0]})
                        if r.status_code==200:break
                    except httpx.ConnectError:pass
                    time.sleep(.1)
                else:raise RuntimeError('Server did not start')
                result['startup_seconds']=time.perf_counter()-started;result['startup_peak_mb']=max(samples)/1e6
                durations=[];delta=0.
                for text,value in zip(texts,expected):
                    before=time.perf_counter();r=client.post('/predict_sentiment',json={'news_text':text});durations.append(time.perf_counter()-before)
                    assert r.status_code==200,r.text
                    actual=r.json();assert actual['sentiment']==value['sentiment']
                    expected_probability=value['positive'] if value['sentiment']==1 else 1-value['positive']
                    delta=max(delta,abs(actual['probability']-expected_probability));assert delta<1e-10
                result['sentiment_http']=timing(durations);result['max_probability_difference']=delta
                if joint:
                    durations=[]
                    for text in topics:
                        before=time.perf_counter();r=client.post('/predict_topic',json={'news_text':text});durations.append(time.perf_counter()-before)
                        assert r.status_code==200
                        actual=r.json();assert actual['topic'] in {str(i) for i in range(1,19)} and 0<=actual['probability']<=1
                    result['topic_http']=timing(durations)
                for i in range(100):
                    text=('公司净利润增长30%，但营业成本上升。 Company profits were rising but costs did not decline. '*30)+str(i)
                    assert client.post('/predict_sentiment',json={'news_text':text}).status_code==200
                for bad in [{},{'news_text':None},{'news_text':1},{'news_text':''},{'news_text':'  '}]:
                    assert client.post('/predict_sentiment',json=bad).status_code==422
                result['peak_rss_mb']=max(samples)/1e6;result['peak_rss_mib']=max(samples)/1024**2
                result['rss_samples']=len(samples);result['all_6466_predictions_match']=True;result['invalid_inputs_checked']=5
        finally:
            stop.set();thread.join();child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
    report['runs'].append(result)
    (ROOT/'results/deployment_measurement.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(result),flush=True)
