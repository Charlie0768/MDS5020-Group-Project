"""Measure fresh single-worker processes, including startup and long-input stress."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import httpx
import numpy as np
from openpyxl import load_workbook
import psutil

ROOT=Path(__file__).resolve().parent
def load(name):
    w=load_workbook(ROOT.parent/name,read_only=True,data_only=True)
    rows=list(w.active.values)[1:];w.close()
    return [x[1] for x in rows]
sentiment=load('Subtask1-sentiment_analysis/training_news-sentiment.xlsx')
topics=load('Subtask2-topic_classification/training_news-topic.xlsx')
expected=json.loads((ROOT/'results/expected_predictions.json').read_text())
def timing(durations):
    return {'n':len(durations),'total_seconds':float(sum(durations)),
            'mean_ms':float(np.mean(durations)*1000),'p95_ms':float(np.percentile(durations,95)*1000)}
def measure(profile,topic,original=False):
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',5020))
    log=(ROOT/f'results/bench_{profile}_{topic}_{original}.log').open('w')
    env={**os.environ,'SENTIMENT_PROFILE':profile,'TOPIC_PROBE':topic,'TOKENIZERS_PARALLELISM':'false',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'}
    child=subprocess.Popen([sys.executable,'-m','uvicorn','app:app' if original else 'budget_server:app','--host','127.0.0.1',
                            '--port','5020','--workers','1','--no-access-log'],cwd=ROOT.parent/'sentiment_round2' if original else ROOT,env=env,stdout=log,stderr=log)
    process=psutil.Process(child.pid);stop=threading.Event();samples=[]
    def sample():
        while not stop.is_set():
            try:samples.append((time.perf_counter(),process.memory_info().rss))
            except psutil.Error:break
            stop.wait(.02)
    thread=threading.Thread(target=sample,daemon=True);thread.start();started=time.perf_counter()
    result={'profile':profile,'topic_probe':topic,'original_round2':original,'rss_sampling_interval_ms':20}
    try:
        with httpx.Client(base_url='http://127.0.0.1:5020',trust_env=False,timeout=30) as client:
            endpoint='/predict_sentiment' if profile!='none' else '/predict_topic'
            for _ in range(300):
                if child.poll() is not None:raise RuntimeError('Server exited; see '+log.name)
                try:
                    response=client.post(endpoint,json={'news_text':'公司净利润增长；公司年度报告全文'})
                    if response.status_code==200:break
                except httpx.ConnectError:pass
                time.sleep(.1)
            else:raise RuntimeError('Startup timed out')
            ready=time.perf_counter();result['startup_seconds']=ready-started
            result['startup_peak_rss_mib']=max(v for t,v in samples)/1024**2
            if profile!='none':
                durations=[]
                for text,reference in zip(sentiment,expected[profile]):
                    before=time.perf_counter();response=client.post('/predict_sentiment',json={'news_text':text});durations.append(time.perf_counter()-before)
                    assert response.status_code==200
                    value=response.json();assert value['sentiment']==reference['sentiment']
                    assert abs(value['probability']-reference['probability'])<2e-6
                result['sentiment_http']=timing(durations);result['all_sentiment_predictions_match']=True
            if topic!='none':
                durations=[]
                for text in topics:
                    before=time.perf_counter();response=client.post('/predict_topic',json={'news_text':text});durations.append(time.perf_counter()-before)
                    assert response.status_code==200
                    value=response.json();assert value['topic'] in [str(i) for i in range(1,19)] and 0<=value['probability']<=1
                result['topic_http']=timing(durations)
            result['normal_workload_peak_rss_mib']=max(v for t,v in samples)/1024**2
            if profile!='none':
                # Deliberately exceed 128 tokens and mix languages, while keeping a single request.
                for i in range(100):
                    text=('公司净利润增长30%，但是营业成本下降。 Company forecasts revenue growth despite higher costs. '*30)+str(i)
                    response=client.post('/predict_sentiment',json={'news_text':text})
                    assert response.status_code==200
                for invalid in ({},{'news_text':None},{'news_text':1},{'news_text':''},{'news_text':'  '}):
                    assert client.post('/predict_sentiment',json=invalid).status_code==422
            result['peak_rss_including_startup_and_stress_mib']=max(v for t,v in samples)/1024**2
            result['peak_rss_decimal_mb']=max(v for t,v in samples)/1_000_000
            result['final_rss_mib']=process.memory_info().rss/1024**2
            result['rss_samples']=len(samples)
    finally:
        stop.set();thread.join();child.terminate()
        try:child.wait(timeout=10)
        except subprocess.TimeoutExpired:child.kill();child.wait()
        log.close()
    return result

parser=argparse.ArgumentParser()
parser.add_argument('--baseline-only',action='store_true')
args=parser.parse_args()
results=json.loads((ROOT/'results/runtime_tiers.json').read_text())['runs'] if args.baseline_only else []
cases=[('best','none')] if args.baseline_only else [('none','sgd_10k'),('none','lr_40k'),('lightweight','none'),('medium','none'),('best','none'),('best','sgd_10k')]
for profile,topic in cases:
    result=measure(profile,topic,original=args.baseline_only);results.append(result)
    (ROOT/'results/runtime_tiers.json').write_text(json.dumps({'environment':'macOS ARM64, local CPU, single worker',
        'scope':'RSS includes interpreter/server/model; not Linux cgroup memory or built Docker image',
        'runs':results},indent=2))
    print(json.dumps(result),flush=True)
