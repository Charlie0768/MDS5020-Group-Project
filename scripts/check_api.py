"""检查两个接口的字段和类型；这是接口检查，不替代全数据 F1 与资源验收。"""
import argparse
import json
import math
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--base-url', default='http://127.0.0.1:5020')
parser.add_argument('--sentiment-only', action='store_true')
args = parser.parse_args()
cases = [('sentiment', '公司预计净利润增长30%')]
if not args.sentiment_only:cases.append(('topic', '某公司2025年年度报告全文'))
for task, text in cases:
    request = urllib.request.Request(args.base_url.rstrip('/')+'/predict_'+task,
        data=json.dumps({'news_text': text},ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type':'application/json; charset=utf-8'}, method='POST')
    with urllib.request.urlopen(request, timeout=30) as response:result=json.load(response)
    assert set(result) == {task,'probability'}, result
    p = result['probability']; assert type(p) is float and math.isfinite(p) and 0 <= p <= 1, result
    if task == 'sentiment':assert type(result[task]) is int and result[task] in (-1,1), result
    else:assert type(result[task]) is str and result[task] in {str(i) for i in range(1,19)}, result
    print(task, '接口格式通过', json.dumps(result,ensure_ascii=False))
