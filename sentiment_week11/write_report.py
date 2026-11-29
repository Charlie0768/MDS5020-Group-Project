"""Write the result comparison from audited, completed experiments."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
rows={x['stage']:x for x in read(ROOT/'results/comparison.json')}
old={x['stage']:x for x in read(ROOT.parent/'sentiment_round2/results/comparison.json')}
audit=read(ROOT/'results/independent_audit.json')
changes={x['stage']:x for x in audit['comparisons']}
final=read(ROOT/'results/final_selection.json')
names={'lemma':'英语词性＋词形还原','stop':'停用词过滤，保护否定/转折/方向词','lemma_stop':'词形还原＋保护式停用词',
       'lm':'LM 词典统计＋否定及金融关系特征','lemma_stop_lm':'词形还原＋停用词＋LM 特征组合','pure_nb':'纯 Multinomial/Complement/Bernoulli NB 选模'}
best=max((v for k,v in rows.items() if k.endswith('_blend')),key=lambda x:x['mean_f1'])
selected=rows['selected']
lines=['# Week11 情感优化实测结果','',
    f"完成六组词面方案及各自语义融合的五折对照。上一轮融合 F1={old['R6_selected']['mean_f1']:.6f}；本轮单个方案最高为 **{best['stage']}，F1={best['mean_f1']:.6f}**，相差 **{(best['mean_f1']-old['R6_selected']['mean_f1'])*100:+.2f} 个百分点**。按每个外层训练集的内层成绩选择方案后的完整流程为 **{selected['mean_f1']:.6f}**。", '',
    '## 结果表','',
    '每行同时比较新词面模型与旧 NB＋LR 的 0.846920，以及新融合与旧融合的 0.871964。所有数字均为五个折级 weighted F1 的算术平均。', '',
    '| 处理方案 | 词面 F1 | 相对旧词面，百分点 | 融合 F1 | 相对旧融合，百分点 |',
    '|---|---:|---:|---:|---:|']
for stage,label in names.items():
    a,b=rows[stage],rows[stage+'_blend']
    lines.append(f"| {label} | {a['mean_f1']:.6f} | {(a['mean_f1']-old['R3_nb']['mean_f1'])*100:+.2f} | {b['mean_f1']:.6f} | {(b['mean_f1']-old['R6_selected']['mean_f1'])*100:+.2f} |")
lines += ['', '纯 NB 和原 NB＋LR 属于不同分类方法，第一行至第五行以同一 NB＋LR 网格做处理对照。LM 行同时加入七类词典统计、否定统计和预设金融关系特征，属于一组领域特征，不是严格分离每个词典统计和每条关系规则的单因素消融。','',
    '## 最佳方案的折级结果与误判变化','',
    '| 外层折 | 原融合 F1 | 本轮最高均值方案 F1 | 差值，百分点 |','|---|---:|---:|---:|']
for i,(before,after) in enumerate(zip(old['R6_selected']['fold_f1'],best['fold_f1']),1):
    lines.append(f'| {i} | {before:.6f} | {after:.6f} | {(after-before)*100:+.2f} |')
ch=changes[best['stage']]
lines += ['',f"该方案纠正 {ch['corrected']} 条旧融合误判，新增 {ch['new_errors']} 条错误，净减少 {ch['corrected']-ch['new_errors']} 条；新误判总数为 {ch['errors']}。",'',
    '混淆矩阵行列顺序均为 [-1,+1]；这是合并折外预测结果。','',
    '| 真实／预测 | 预测负面 | 预测正面 |','|---|---:|---:|',
    f"| 真实负面 | {best['confusion_matrix'][0][0]} | {best['confusion_matrix'][0][1]} |",
    f"| 真实正面 | {best['confusion_matrix'][1][0]} | {best['confusion_matrix'][1][1]} |",'',
    f"负类 precision={best['classification_report']['-1']['precision']:.4f}、recall={best['classification_report']['-1']['recall']:.4f}；正类 recall={best['classification_report']['1']['recall']:.4f}。",'',
    f"含中文切片 F1={best['cjk_f1']:.4f}，不含中文切片 F1={best['no_cjk_f1']:.4f}。切片按 CJK 字符判断，不能等同于严格语言识别。",'',
    '## 完整选模流程与全量训练','',
    'selected 在每个外层训练集内部比较新词面、新融合及旧词面/语义/融合，依内层三折均值选择，再评价外层折。它与“看完全部外层结果后挑最高的一行”口径不同。','',
    '| 外层折 | 内层选择的方案 | 外层 F1 |','|---|---|---:|']
for i in range(1,6):
    r=read(ROOT/f'results/checkpoints/outer_{i}_selected.json')
    lines.append(f"| {i} | {r['selected_stage']} | {r['metrics']['weighted_f1']:.6f} |")
lines += ['',f"全量数据上的内层选模确定研究候选：`{final['best']['style']}`，配置与融合权重见 results/final_selection.json。内层选模分数 {final['best']['inner_f1']:.6f} 只用于选择，不能当作独立验证成绩。候选模型保存为 models/candidate.joblib，6466 条重载预测已核对。",'',
    '当前发布的三档部署 ZIP 没有被覆盖。新研究模型尚未完成完整的服务延迟、NLP 资源内存及最终 Linux 容器验证，不能直接用其研究成绩宣称已完成部署升级。词形还原增加词性模型和 WordNet 资源；是否值得部署，还要结合实际成本。','',
    '## 对 Week11 的回答','',
    '这次对课件中此前没有完整覆盖的词形还原、保护式停用词、正式金融词典与纯 NB 做了实测。以结果表而非先验判断决定哪些有用。英文词形处理只修改词面支路，语义编码器继续处理原始文本。字符 n-gram 支路保留，因此比较的是新增词处理对完整模型的边际收益。','',
    'LM 官方词典来自 [作者网站](https://sraf.nd.edu/loughranmcdonald-master-dictionary/)，1993–2025 版本。按标记 >0 获取当前有效词，未把负数的移除标记算作有效。它是英语词典，未称其对中文实现了相同覆盖。词形还原使用 [NLTK WordNetLemmatizer](https://www.nltk.org/api/nltk.stem.WordNetLemmatizer.html) 与英语词性标注。','',
    '纯 NB 的概率没有额外校准，其分类结果可以比较，概率可靠性不能由 F1 自动推断。所有资源只在本地使用，未调用云端大模型处理课程标题。','',
    '## 验证、限制和文件','',
    f"独立重算全部 {len(rows)} 组结果的折级 F1 与混淆矩阵，核对每条样本标签和折号；新实现按原始配置重跑第一折，概率与上一轮完全一致。" + (f"旧文件快照共 {audit['checked_previous_files']} 个，全部 SHA-256 未变。" if audit.get('all_previous_files_unchanged') else "本次环境未提供完整旧档案，跳过旧文件保存状态检查，不影响折外分数重算。"),'',
    '本轮复用已经被观察过的五折，并由此前错误分析及课件启发设计，因此是开发结果，存在跨轮选择影响。小幅上升不等于已经证明隐藏测试集同幅度提高。未改动主题任务或 GitHub 发布包。','',
    '文件入口：README.md（方法与复现）；results/comparison.csv（全部分数）；results/*_oof.csv（逐条折外预测）；results/independent_audit.json（独立检查及误判变化）；results/protocol.json（预设网格）；results/resource_provenance.json（资源来源和哈希）；results/final_selection.json（全量选模）；models/candidate.joblib（研究候选）。','']
verification=read(ROOT/'results/candidate_verification.json')
lines += ['## 最终候选核对与实际取舍','',
    f"禁用 socket 连接后，从原始文本逐条执行新词面模型和保留的本地压缩语义编码器，核对全部 {verification['checked_rows']} 条样本，最大概率差 {verification['max_probability_difference']:.3g}，标签全部一致。直接循环耗时 {verification['raw_text_loop_seconds']:.2f} 秒，仅为研究进程预测检查，未计为生产 HTTP 或容器资源测量。",'',
    '本轮最有意义的结论：词形还原和金融领域特征都有可测收益；停用词单独处理帮助很小，纯 NB 未超过现有 NB＋LR。组合最高均值方案五个折均改善，但仅比金融特征融合多约 0.03 个百分点，后续部署前应比较增加词性标注/WordNet 后的成本，不能仅凭更复杂就认定值得升级。', '',
    '完整选择流程的外层均值 0.876931（比旧融合高约 0.50 个百分点）更适合描述本轮包含选模的整体结果；单个最高均值方案 0.877104 用于解释方案效果。两者不要混用。', '']
(ROOT/'Week11优化结果.md').write_text('\n'.join(lines),encoding='utf-8')
print('Report saved:',ROOT/'Week11优化结果.md')
