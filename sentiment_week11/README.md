# Week11 情感分析补充实验

本轮只优化情感任务。主题任务及现有发布包保持原样。

候选在运行前固定：英语词性辅助词形还原、保护否定/转折/方向词的英语停用词处理、两者组合、LM 七类金融词典统计与否定/关系特征、组合处理加词典，以及纯 Multinomial/Complement/Bernoulli NB。

词面基准为上一轮 NB 加权字符＋词特征与逻辑回归。每种处理均保留同一字符特征支路，只改变词支路或添加词典统计。每种配置再与上一轮的冻结语义分类器做内层选择的概率融合。纯 NB 是单独分类器对照，其概率未经额外校准，不能把其输出当成已经校准的可靠置信度。

分层外层五折、内层三折与上一轮一致。词表、NB 监督权重、分类器都在相应训练折拟合；阈值及融合比例只用内层折外预测选择。外部词典和 POS/WordNet 为固定公开资源，没有使用课程标签拟合。文本的确定性处理结果可以缓存，缓存不学习全数据词频或标签统计。

LM 来自作者官方页面的 1993–2025 版本，七类标记按数值 >0 判断；负数表示被移除，不能当作仍在词典内。词典为英语金融文档资源，未将其当成中文词典，也未直接凭词典正负分数替代新闻标签。

来源：https://sraf.nd.edu/loughranmcdonald-master-dictionary/ 。该词典允许学术研究使用；本轮资源保存在本地，未自动上传公共仓库。NLTK 使用 3.9.2，WordNet、averaged_perceptron_tagger_eng、stopwords 离线保存于 assets/nltk_data。资源 SHA-256 见 results/resource_provenance.json。

```bash
# 仓库工作目录中，用原研究环境安装 nltk==3.9.2 后运行
.venv-sentiment-r2/bin/python 'MDS5020-Group Project/sentiment_week11/experiment.py'
.venv-sentiment-r2/bin/python 'MDS5020-Group Project/sentiment_week11/summarize.py'
```

`features.py` 提供新文本处理与词典特征；`experiment.py` 固定候选、验证流程、检查点和全部折外预测；`summarize.py` 在新旧候选间按内层成绩选择，独立核算各折分数、混淆矩阵与误判变化，并核对旧文件哈希。

最终分数见 results/comparison.csv；逐条结果为 results/*_oof.csv。实验可续跑，代码与协议变化时需新建实验目录。可使用 --style 单独运行某种候选。

本轮继续使用之前已检查过的五折，方案也受前轮错误分析和课件启发，因此属于开发阶段对照。不能把它称为新增的独立测试集，也不能通过不断挑最好的一行来保证隐藏测试收益。selected 行表示在每个外层训练集内部选择候选后的流程成绩。

## 可选部署升级

新增的大小、内存、干净环境检查与组内协作流程见 [部署检查与协作说明](部署检查与协作说明.md)。旧发布包保持不变，新版本通过独立 PR 与预发布 Release 提供。
