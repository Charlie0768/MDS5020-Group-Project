# MDS5020 小组项目：任务拆解、情感分析交接与后续协作

> 更新：2026-11-21。本仓库由**情感分析部分负责人**整理，交接已完成的情感模型、低/中/高三个部署档位、验证记录，以及给其他组员的接口和交付要求。
>
> **当前状态：情感分析已完成本地训练、对比、压缩和接口验证；主题分类只做了初步轻量基线与资源探测，尚未系统优化，需要主题负责人继续完成；最终双任务 Linux Docker、ACR 发布和课程提交尚未完成。**

快速入口：

- [三个部署包下载：v1.0.0](https://github.com/Charlie0768/MDS5020-Group-Project/releases/tag/v1.0.0)
- [运行资源与压缩详细报告](sentiment_compressed/三档部署与资源预算.md)
- [五篇参考文献的选型与作业边界](sentiment_round2/参考文献与作业边界.md)
- [资源原始记录](sentiment_compressed/results/runtime_tiers.json) · [压缩一致性验证](sentiment_compressed/results/compression_verification.json)
- [双任务接口模板](integration/app.py) · [主题负责人待实现的适配器](integration/topic_adapter.py)

## Week11 可选升级（2026-11-29，待组内审阅）

新增 [Week11 情感优化与部署检查](sentiment_week11/部署检查与协作说明.md)：包含选模流程的五折 F1 为 **0.8769308504**，比原高档约高 **0.50 个百分点**；新包 ZIP **92.18 MB**、应用解压 **142.28 MB**、本地独立服务峰值约 **681 MB**，加旧主题轻量基线约 **682 MB**。内存成本高于旧高档，需与组员最终主题模型在 Linux 容器实测后再取舍。

此升级通过独立分支/PR 交接，**原三档包、v1.0.0 稳定发布及现有默认配置继续有效**。可选包下载见 [v1.1.0-week11 预发布](https://github.com/Charlie0768/MDS5020-Group-Project/releases/tag/v1.1.0-week11)；审阅后可运行 `python scripts/download_week11.py`，具体步骤与新增依赖见上述说明。新文件集中于 `sentiment_week11/`，主题成员仍按既有分工继续工作。

## 1. 组员先看：我完成了什么，大家还要做什么

### 情感分析负责人已经完成的工作

| 工作 | 已完成的内容与证据 |
|---|---|
| 作业和数据核对 | 核对接口、输出、五折评分和资源限制；审计实际 6466 条情感标题的类别、重复项与语言切片 |
| 第一轮基线 | 字符/词 TF-IDF、逻辑回归、校准 SVM，建立可复现的训练、选模和预测流程；保留旧版本 |
| 第二轮改进 | 比较类别权重/阈值、金融分词、否定处理、领域特征、NB 特征加权、多语言语义向量、概率融合及近邻检索 |
| 模型验证 | 外层分层五折、内层三折选模；记录逐折分数、混淆矩阵、误判变化和语言切片差异 |
| 内存优化 | 保留原 INT8 权重，替换分词实现、拆分只读量化词表、调整 ONNX 内存设置；在所测数据上保持向量与概率不变 |
| 三档部署交付 | 提供低、中、高三个可直接运行的情感包，各自带模型、代码、依赖、默认配置、来源和校验文件 |
| 运行与包验证 | 离线预测、全部 6466 条结果核对、真实 HTTP 测试、启动/长输入内存采样、干净环境解压验证 |
| 主题资源预估 | 对 20000 条主题标题跑了两种固定轻量基线，探测其 F1、速度与内存；用于预算估算，未完成主题任务系统选模 |
| 协作交接 | 整理本中文 README、结果记录、运行步骤、双任务接口模板和后续验收条件 |

这些是情感部分的工作产物及辅助资源探测。**当前没有把主题部分标记为最终完成，也没有把本地接口测试等同于整个小组项目已经交付。**

### 接下来需要组员接手的工作

| 角色（请在组内落实到姓名） | 下一步负责内容 | 交接给整合人员的产物 |
|---|---|---|
| 主题分类负责人 | 审计数据、分析错误与弱类别、比较候选、确定最终模型并独立验证 | 模型与预处理、18 类 ID 映射、预测适配器、依赖、五折结果、时间/内存记录、复现脚本 |
| 服务与容器整合负责人 | 两个任务放进同一个服务，启动时加载模型；构建目标 Linux 架构镜像 | 两个可用接口、Dockerfile、统一依赖、断网与资源测试记录 |
| 发布与提交负责人 | 创建公开 ACR 仓库、推送冻结版本、验证公开拉取、准备课程材料 | ACR 镜像 URL、镜像 digest、两项 CV、分工表、提交确认 |
| 全体组员 | 复核分工和实验结论，完成个人互评，处理整合问题 | 真实分工记录、互评、最终版本确认 |

角色可以由同一人兼任，但需要明确谁负责。不要只交一个模型文件就认为另一个任务已经可以接入；详细交接清单见第 9 节。

## 2. 作业到底要求完成什么

依据课程发放的 `Group Project Description-MDS5020.pdf` 第 1–4 页整理。原始 PDF、数据和分工表由组员从课程渠道获取，本公开仓库提供任务说明、代码和汇总实验结果。

### 两个独立的文本挖掘任务

| 项目 | 子任务 1：情感分析 | 子任务 2：主题分类 |
|---|---|---|
| 输入 | 一条金融新闻文本/标题 | 一条金融新闻文本/标题 |
| 目标 | 判断正面或负面 | 判断属于哪一个主题类别 |
| 类别 | 正面 `1`、负面 `-1` | 18 个预定义主题 |
| 输出标签类型 | 整数 | 字符串 ID，例如 `"17"` |
| 额外输出 | 所选情感类别的概率 | 所选主题类别的概率 |
| 数据文件 | `training_news-sentiment.xlsx` | `training_news-topic.xlsx` |
| 接口 | `POST /predict_sentiment` | `POST /predict_topic` |

两项任务不要求使用相同模型。可以分别训练，共用一个 Python 服务进程；若选择共享编码器，也必须保证两条流水线的训练、标签和验证逻辑正确。

**实际数据与说明书有一处差异：**说明书写情感数据有 4200 条 `news_text`，实际发放文件读取到 6466 条，文本列名为 `news_title`；主题数据为 20000 条。实验以实际文件为准，接口请求字段仍必须叫 `news_text`，不要把训练列名直接当接口字段名。

### 主题 ID 必须按课程表映射

| ID | 类别 | ID | 类别 |
|---|---|---|---|
| `"1"` | 上市保荐书 | `"10"` | 发行保荐书 |
| `"2"` | 保荐/核查意见 | `"11"` | 年度报告全文 |
| `"3"` | 公司章程 | `"12"` | 年度报告摘要 |
| `"4"` | 公司章程修订 | `"13"` | 独立董事候选人声明 |
| `"5"` | 关联交易 | `"14"` | 独立董事提名人声明 |
| `"6"` | 分配方案决议公告 | `"15"` | 独立董事述职报告 |
| `"7"` | 分配方案实施 | `"16"` | 股东大会决议公告 |
| `"8"` | 分配预案 | `"17"` | 诉讼仲裁 |
| `"9"` | 半年度报告全文 | `"18"` | 高管人员任职变动 |

主题 Excel 当前使用中文标签。模型的 `classes_` 顺序不一定等于 ID 顺序，不能直接把 `argmax` 的索引当主题 ID。

### 接口协议

同一个容器在 **5020** 端口提供两个 POST 接口。请求和响应使用 UTF-8 JSON。

请求：

```json
{"news_text": "某公司公告标题"}
```

情感响应格式示例：

```json
{"sentiment": -1, "probability": 0.98}
```

主题响应格式示例：

```json
{"topic": "17", "probability": 0.63}
```

概率必须是 `[0,1]` 的浮点数，并对应实际返回的类别。情感标签不能返回字符串；主题标签不能返回整数或中文名称。上面只是格式示例，不是这些输入的真实模型预测。

### 必须满足的运行约束

| 约束 | 含义 |
|---|---|
| 镜像解压后不超过 4 GB | 计算最终 Docker 镜像，不是 ZIP 下载大小 |
| 容器运行 RAM 不超过 900 MB | 包括两项模型、Python、服务、缓存、临时数组与进程开销 |
| 运行时不需要 GPU | 必须能在 CPU 上推理 |
| 运行时不需要互联网 | 模型、分词资源和依赖必须提前放进镜像；不能在线调用大模型 API |
| 端口 5020 | 两个接口都在该服务上提供 |
| 启动时加载全部模型 | 首次请求才加载会被计入预测时间，也会影响启动与内存评估 |

**900 MB 限制针对整个容器，不是每个模型各有 900 MB。** 模型文件大小、进程内存和镜像体积是三个不同指标。

说明书允许探索不同模型和训练时的外部资源，没有指定必须用 SVM、逻辑回归或某个神经网络。生成式 AI 辅助作业的完整披露规则仍应按课程其他通知执行；这里不额外推断课程未写出的规定。

## 3. 怎么评分，最终交什么

| 评分项 | 情感分析 | 主题分类 |
|---|---:|---:|
| 隐藏测试集 weighted F1 | 30% | 30% |
| 隐藏测试集总预测时间 | 5% | 5% |
| 提交的 CV 与隐藏测试 F1 的接近程度 | 5% | 5% |

两项共 80%；互评与工作分工占 20%。评测会**逐条、顺序发送请求**，统计全部请求的总墙钟时间，不含正常容器启动时间。不能只测大批量预测来代表评分中的速度。

每项提交的 CV 应为：**分层五折中，五个折级 weighted F1 的算术平均**。不要替换为训练集分数、调参时最好的内层分数，或把全部折外预测合并后只算一次 F1。

| 正式交付 | 截止时间（按课程说明，变更以课程通知为准） |
|---|---|
| 可公开拉取的阿里云 ACR Docker 镜像 URL | **2026-12-15 23:59** |
| 情感与主题两项分层五折平均 weighted F1 | **2026-12-15 23:59** |
| 按 `Job Duty Allocation_Form.xlsx` 填写的工作分工表 | **2026-12-15 23:59** |
| 每位同学的在线互评 | **2026-12-20 23:59** |

材料通过 Blackboard/课程指定平台提交。若老师要求，需在 **24 小时内提供可运行 Python 代码，复现提交镜像/API 的预测**；说明书写明未能做到会扣项目成绩的 50%。

**GitHub 用于组内交接与版本管理，课程最终模型交付是 ACR 镜像 URL。上传 GitHub 不等于已经完成课程提交。**

## 4. 情感分析已完成的模型流程与效果

训练流程：原始 Excel → 外层分层五折 → 每个外层训练折内部三折选参数/阈值 → 仅在对应训练范围拟合特征和分类器 → 外层验证 → 汇总五折。全量训练时再次通过内层选择最终配置。

本轮比较了：

| 方案 | 平均 weighted F1 |
|---|---:|
| 第一轮完整选模流程 | 0.8368 |
| 第一轮最终固定配置的直接对照 | 0.8384 |
| 调整类别权重和阈值 | 0.8372 |
| 金融分词、否定、词组和关系特征候选 | 0.8395 |
| NB 加权词面特征＋逻辑回归 | 0.8469 |
| 冻结多语言 MiniLM 向量＋逻辑回归 | 0.8559 |
| 词面＋语义概率融合 | **0.8720** |
| 向量近邻检索＋标签投票，不使用大模型 | 0.8419 |

第一轮完整流程与固定配置的分数口径不同。第二轮利用过第一轮错误信息并沿用外层划分，因此这些是开发阶段的配对验证结果，不应描述为完全未接触的独立测试成绩。

高档最终模型为 **25% NB 词面支路＋75% 语义支路**。语义编码器冻结，没有用课程标签微调 Transformer。高档的负类召回率约为 0.8320；整体改善主要来自不含中文的样本，含中文切片曾出现小幅退步，因此不能承诺所有语言和类别都同幅度提高。

## 5. 三个档位分别是什么，怎么选

表中 MB 为十进制单位。内存是本机 macOS ARM64、CPU、单 worker 的采样峰值，覆盖启动、6466 条请求和长输入压力测试。Linux 容器仍需最终实测。

| 档位 | 配置 | 可提交的本档 CV | 服务峰值 RAM | 平均 HTTP 延迟 | ZIP 大小 | 解压应用文件 |
|---|---|---:|---:|---:|---:|---:|
| 低 `low` | NB 特征＋LR | **0.8469199849** | **251.2 MB** | 0.75 ms | 1.74 MB | 1.75 MB |
| 中 `medium` | 压缩语义编码器＋LR | **0.8558792011** | **360.1 MB** | 4.09 ms | 78.19 MB | 124.02 MB |
| 高 `high` | NB＋压缩语义融合 | **0.8719640258** | **470.5 MB** | 4.76 ms | 79.92 MB | 125.75 MB |

对应代码 profile 分别为 `lightweight`、`medium`、`best`。每个 ZIP 的 `deployment.json` 已设置默认档位。

- **优先评估高档**：当前准确率最好，压缩后内存已有明显余量。
- **中档用于中间取舍**：比高档少约 110 MB，但 F1 下降约 1.61 个百分点；仍有语义编码器，所以磁盘大小接近高档。
- **低档用于内存紧张或速度优先**：无语义编码器，最快、最小；比高档少约 219 MB，F1 下降约 2.50 个百分点。

**只选一个档位放进最终服务，不要同时加载三套。提交低档模型时必须填写低档 CV，不能填写高档的 0.8720。**

### 压缩做了什么

原 MiniLM 已采用 INT8 量化。本次主要减少分词器和加载实现的内存开销：保留词表 ID/分数/规范化规则，转换为原生 SentencePiece；把完整量化词表拆为只读内存映射；关闭部分 ONNX 内存保留与 prepacking。在启动时触碰整个词表并预热，没有删除未知词来缩减词表。

在相同测试方法下，旧融合服务峰值约 **945.8 MB**，压缩后约 **470.5 MB**，降低约 **50%**；平均延迟由约 3.71 ms 增至 4.76 ms。全部 6466 条样本的 token ID、向量、概率和五折分类结果保持一致，并补测了 2002 条特殊字符/长输入案例。具体验证边界见[详细报告](sentiment_compressed/三档部署与资源预算.md)。

低档包只有 11 个文件，中、高档各 15 个文件。部署包包括本档模型、必要代码、依赖清单、来源信息和校验文件；完整训练记录保留在研究材料中。

## 6. 主题轻量基线做到什么程度

**这里只做了两个固定配置的初步基线及资源探测，还没有系统调参、充分错误分析或完成主题最终方案。需要其他组员继续做。**

实际主题数据有 20000 条、18 类，标题长度中位数 26 字符、95 分位数 59、最长 105。许多标题直接包含“年度报告”“独立董事述职报告”等线索，因此轻量字符特征已有较好的起点。

| 初步主题模型 | 五折 weighted F1 | 模型文件 | 独立完整服务峰值 | 平均 HTTP 延迟 |
|---|---:|---:|---:|---:|
| 字符 TF-IDF（最多 1 万特征）＋SGD log-loss | **0.9841** | 0.57 MB | **138.1 MB** | 0.61 ms |
| 字符 TF-IDF（最多 4 万特征）＋LR | 0.9822 | 3.96 MB | 162.6 MB | 0.94 ms |

SGD 基线按规范化标题分组后的诊断分数约 0.9839，说明已检查重复标题的部分影响。但“分配预案”类别的 F1 约 0.8645，整体高分不意味着每类都已做好。

主题负责人后续应重点分析相近类别，如分配预案/决议/实施、章程/章程修订，以及标题同时含多个主题词的情况。需要查看每类 precision、recall、F1 和混淆矩阵，再决定分词、特征和模型是否值得升级。不要只追整体 weighted F1 而忽略弱类别。

**资源规划建议先给主题任务预留 200–250 MB。** 这基于初步服务约 138 MB 的实测再留余量，不是对组员未来模型的保证。若选择更大的编码器，必须重新测量并与情感档位一起权衡。

同进程加载“高档情感＋主题 SGD 基线”，连续完成两项请求和压力测试，峰值约 **472.1 MB**。这是当前基线组合的测量；共享依赖使内存不必简单相加，仍不能代替组员最终模型的组合验收。

## 7. 怎么下载并运行情感部署包

### 需要准备

- Python **3.12**、Git；安装依赖时需要网络，推理时不需要网络。
- 一个可写的工作目录，供环境安装与临时分词缓存使用。
- 若仅运行情感部署包：无需课程训练数据、PyTorch、Transformers 或 Hugging Face 在线服务。
- 若训练/复现实验：另备课程 Excel，按第 12 节路径放置。

### 下载一个档位

```bash
git clone https://github.com/Charlie0768/MDS5020-Group-Project.git
cd MDS5020-Group-Project

# 可改成 low 或 medium；脚本会核对 SHA-256 后解压
python3 scripts/download_tier.py --tier high
```

也可直接从 Release 下载：

- [低档 ZIP](https://github.com/Charlie0768/MDS5020-Group-Project/releases/download/v1.0.0/sentiment_deploy_low.zip)
- [中档 ZIP](https://github.com/Charlie0768/MDS5020-Group-Project/releases/download/v1.0.0/sentiment_deploy_medium.zip)
- [高档 ZIP](https://github.com/Charlie0768/MDS5020-Group-Project/releases/download/v1.0.0/sentiment_deploy_high.zip)

手动下载时，将包解压到仓库的 `deploy/` 下，得到 `deploy/sentiment_high/` 等目录。[RELEASE_SHA256SUMS](RELEASE_SHA256SUMS) 提供原始包哈希。

### 安装并启动高档示例

在仓库根目录执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r deploy/sentiment_high/requirements.txt

cd deploy/sentiment_high
python predict.py '公司预计净利润增长30%'
python -m uvicorn app:app --host 0.0.0.0 --port 5020 --workers 1
```

低/中档将路径里的 `sentiment_high` 替换为 `sentiment_low`/`sentiment_medium` 即可。默认档位已经写在包内，不能仅修改配置就变出本包没有的模型。

Windows 可用 `py -3.12 -m venv .venv` 创建环境，再用 `.venv\Scripts\Activate.ps1` 激活。锁定依赖已在 macOS Python 3.12 干净环境验证；其他系统仍需安装与推理验证。

另开终端测试：

```bash
curl -X POST http://127.0.0.1:5020/predict_sentiment \
  -H 'Content-Type: application/json' \
  -d '{"news_text":"公司预计净利润增长30%"}'
```

或者在仓库根目录运行：

```bash
python scripts/check_api.py --sentiment-only
```

程序内调用：在部署包所在目录/模块搜索路径中，启动时创建一次实例，后续复用。

```python
from predict import Round2Predictor

sentiment_model = Round2Predictor()  # 启动时加载与预热
result = sentiment_model.predict("公司预计净利润增长30%")
```

高/中档阈值为 0.60，低档为 0.65。返回概率对应被选中的类别，调整阈值后它可能小于 0.5；不要擅自改成另一类别的概率。模型概率不是保证正确率。

## 8. 怎么把两个任务整合到同一服务

本仓库提供集成模板：

- `integration/app.py`：两个端点；启动时各创建一次模型实例。
- `integration/topic_adapter.py`：**需要主题负责人实现**。当前会明确抛出 `NotImplementedError`，不会用假预测冒充完成。
- `integration/topic-requirements.txt`：主题模型需要的额外依赖。
- `topic_model/`：放置最终主题模型、预处理与标签映射文件。
- `integration/Dockerfile`：待主题接入后构建验收的模板。

主题负责人需实现的最小接口：

```python
class TopicPredictor:
    def __init__(self, model_dir):
        # 在这里完成模型、预处理器、标签映射加载和预热
        ...

    def predict(self, news_text: str) -> dict:
        # 返回真实模型结果；不要把中文类名或类别数组索引直接返回
        return {"topic": predicted_topic_id_string,
                "probability": predicted_topic_probability_float}
```

适配器完成后，在仓库根目录启动：

```bash
source .venv/bin/activate
python -m pip install -r integration/topic-requirements.txt
python -m uvicorn integration.app:app --host 0.0.0.0 --port 5020 --workers 1
python scripts/check_api.py
```

最后一条检查命令需在另一个终端运行。集成模板默认使用 `deploy/sentiment_high`；切换时可设置 `SENTIMENT_DIR` 为所选包的绝对路径。`TOPIC_MODEL_DIR` 可指定主题模型目录。

不要在每次请求中重新加载模型；先用一个 worker 避免模型多份驻留。两项可以共享基础依赖，不必各自启动一个 Python 服务。模型内部和外部 API 的标签类型都应检查。

## 9. 主题负责人交接时必须提供什么

请一起交付以下内容，整合工作才能继续：

1. **可加载的最终模型**：包括文本预处理、特征提取器、分类器、词典或编码器等全部推理资源，不能遗漏训练时使用的对象。
2. **完整 18 类映射**：中文名称、课程 ID、模型 `classes_` 顺序之间的对应关系。
3. **可调用的预测适配器**：实现上面的 `TopicPredictor`；启动时加载；输入非空字符串；返回字符串 ID 和对应类别浮点概率。
4. **依赖版本与启动方式**：指出 Python 版本、额外依赖、目标架构及任何系统依赖，并与情感环境合并检查。
5. **五折记录**：每一折的 weighted F1、五折均值、随机种子和划分方法。若调参，说明调参范围，避免验证数据泄漏。
6. **错误分析**：各类指标和混淆矩阵，尤其是弱类别；说明做过哪些改进、哪些有效、哪些无效。
7. **资源记录**：模型文件大小、启动时间、完整服务峰值 RAM、逐条 HTTP 时间；写明系统、架构、线程/worker 数、测试样本量。
8. **复现材料**：运行脚本、配置、数据文件校验值、模型校验值、保存/重载后预测一致性记录。
9. **离线验证**：预测过程中不能依赖网络下载或 API；首次请求不能承担模型加载工作。

已有轻量基线是起点。主题负责人需要自行复核数据、评估弱类别和最终方案，再确认是否沿用或替换；不能把这里的初步探测结果直接当作未经自己验证的最终交付。

## 10. 双任务 Docker 如何验收

**当前尚未完成最终 Linux 镜像构建。** 以下是整合负责人后续执行的步骤；必须先完成主题适配器和模型文件。

### 构建

```bash
# 在仓库根目录，确保 deploy/sentiment_high 和 topic_model 已准备好
docker build -f integration/Dockerfile \
  --build-arg SENTIMENT_TIER=high \
  -t mds5020-group:v1 .
```

先确认课程评测机器的 CPU 架构，再决定是否指定构建平台。当前语义文件来自官方 ARM64 量化导出，ONNX 图的其他架构执行情况尚未实测；不要把 macOS ARM64 成功直接视为 Linux/amd64 成功。

### 断网与内存限制验证

为了避免 MB/MiB 混淆，本地建议先按更保守的 **900000000 字节**限制，并禁用额外 swap：

```bash
docker run -d --name mds5020-check \
  --network none \
  --memory=900000000 --memory-swap=900000000 \
  mds5020-group:v1

# 先查看日志，等待启动完成；断网容器通过 docker exec 内部回环接口检查
docker logs mds5020-check
docker exec mds5020-check python scripts/check_api.py
docker stats --no-stream mds5020-check
docker inspect mds5020-check --format '{{.State.OOMKilled}}'
docker image inspect mds5020-group:v1 --format '{{.Size}}'
```

`docker stats --no-stream` 只是一张快照。还需在启动和连续请求时持续采样，检查 cgroup 峰值/统计记录，不能仅看闲置状态。内存参数解释见 [Docker 官方资源限制说明](https://docs.docker.com/engine/containers/resource_constraints/)。

应完整测试两项训练集或代表性测试集的逐条顺序请求，同时覆盖最长输入、中文、英文、特殊字符、空字段及错误类型。接口检查脚本只验证格式，不能替代全量预测、资源与准确率验证。

验证完成后可停止并移除本次测试容器：

```bash
docker rm -f mds5020-check
```

需要从主机访问接口时，另行以 `-p 5020:5020` 启动；不要把这种有网络的运行方式当作断网测试证据。

### 达到什么条件才算可以发布

- [ ] 两项模型都在启动时加载，两个端点均返回符合课程定义的标签与概率。
- [ ] 两个模型保存/重载后预测一致，必要依赖和所有模型资源完整。
- [ ] 目标 Linux 架构、CPU、无 GPU、断网条件下可运行。
- [ ] 启动、长输入与连续请求时容器总 RAM 均未超限，无 OOM。
- [ ] 镜像解压体积符合 4 GB 限制；记录实际字节数。
- [ ] 按逐条 HTTP 请求记录两项耗时，而不是只报告批处理速度。
- [ ] 提交的两项 CV 与实际部署版本一一对应。
- [ ] 源码、依赖、模型哈希、镜像标签和 digest 已冻结，可在要求时复现。

当前可先按情感 550 MB、主题 250 MB、整合余量 100 MB 进行保守规划。主题成员完成后测实际组合，再决定保留高档、换中档或换低档；本地单进程测量不是容器内存上限保证。

## 11. 后续如何发布与交付课程

发布负责人需要准备：阿里云账号、可公开拉取的 ACR 仓库、实际 registry 地址/命名空间、推送权限、Docker 环境及课程提交权限。密码或 token 只在本地登录时使用，不写入代码、镜像层或本仓库。

从 ACR 控制台复制实际仓库地址，再执行以下通用流程（示例变量必须替换）：

```bash
ACR_HOST='替换为实际registry域名'
ACR_NAMESPACE='替换为命名空间'
ACR_REPOSITORY='替换为镜像仓库名'
ACR_TAG='v1-final'
ACR_IMAGE="$ACR_HOST/$ACR_NAMESPACE/$ACR_REPOSITORY:$ACR_TAG"

docker login "$ACR_HOST"
docker tag mds5020-group:v1 "$ACR_IMAGE"
docker push "$ACR_IMAGE"
```

仓库需设置为课程要求的公开拉取方式。使用没有 ACR 登录凭据的干净环境验证匿名拉取，再运行同样的接口检查。说明书将拉取复测列为可选项，本组建议做一次，以确认老师能访问。

最终交接/提交清单：

1. 实际可公开拉取的 **ACR 镜像完整 URL**，包括冻结标签；另保存镜像 digest。
2. 实际情感档位与其 CV，例如高档 `0.8719640258`。
3. 主题最终模型对应的分层五折均值，不能误填旧基线成绩。
4. 按课程模板填写的工作分工 Excel，真实反映每位成员贡献。
5. 记录提交时间与平台确认，通知组员完成个人互评。
6. 保留可复现源码、模型及环境，准备应对老师 24 小时内复现的要求。

建议按以下顺序推进，不依赖某位成员先完成所有细节：

| 阶段 | 完成条件 | 后续才能开始的工作 |
|---|---|---|
| A：领取情感包 | 组员成功运行一个档位并核对接口 | 建立共享服务骨架 |
| B：主题候选交接 | 第 9 节材料齐全，有可用适配器 | 双模型资源与依赖整合 |
| C：组合验收 | 目标容器断网、内存、体积、输出、时间检查通过 | 冻结最终模型与 CV |
| D：发布与提交 | ACR 可公开拉取，材料与版本对应 | 课程提交和个人互评 |

## 12. 源码、数据与实验复现

仓库结构：

```text
MDS5020-Group-Project/
├── README.md                         # 本中文交接说明
├── RELEASE_SHA256SUMS                 # 三个发布 ZIP 的校验值
├── scripts/                          # 下载校验、接口检查
├── integration/                      # 双任务服务与 Docker 模板，主题适配器待实现
├── topic_model/                      # 主题成员的最终推理资源（本地放置）
├── sentiment_round2/                 # 情感选模、训练、编码与推理源码
├── sentiment_compressed/             # 压缩源码、主题预算探测与汇总结果
├── reports/                          # 第一轮汇总指标
├── Subtask1-sentiment_analysis/       # 本地放课程情感 Excel，Git 忽略数据
├── Subtask2-topic_classification/     # 本地放课程主题 Excel，Git 忽略数据
├── deploy/                           # 下载后生成的部署目录，Git 忽略
└── downloads/                        # 下载的 ZIP，Git 忽略
```

若只部署，使用 Release 即可。若重新训练，从课程渠道取得以下文件并保持路径：

```text
Subtask1-sentiment_analysis/training_news-sentiment.xlsx
Subtask2-topic_classification/training_news-topic.xlsx
```

已使用数据的 SHA-256：

```text
情感：8813fe36a59f89b4d77d5b627b0da9df1a037dc0273c613d326e3b49a1097924
主题：4baf5fa90644317eac86ba8d1405570cd83ba102bf0fe729afb7bb4e54702a51
```

在仓库根目录建立独立研究环境，避免把训练工具加入部署环境：

```bash
python3.12 -m venv .venv-research
source .venv-research/bin/activate
python -m pip install -r sentiment_round2/requirements-lock.txt
python -m pip install 'onnx==1.19.1' 'ml_dtypes==0.5.3' 'sentencepiece==0.2.1' 'numpy==1.26.4'

# 首次联网下载固定 revision 的公开编码器；课程标题不上传到模型服务
python sentiment_round2/download_encoder.py
python sentiment_round2/prepare_embeddings.py
python sentiment_round2/run.py --stage all
python sentiment_round2/export_lightweight.py

# 从上一步的完整训练输出重建压缩资源与中档分类头
python sentiment_compressed/prepare_assets.py
python sentiment_compressed/build_sentencepiece.py
python sentiment_compressed/split_embeddings.py
python sentiment_compressed/verify_compression.py

# 主题负责人可复现初步预算基线，再继续优化
python sentiment_compressed/topic_budget.py
```

完整选模比加载模型慢得多。训练文件缺失时不能进行这部分复现。参数、特征、阈值或编码器修改后，需要重新验证并更新与最终部署一致的 CV；不要只沿用旧分数。

公开仓库保留可运行源码与汇总结果，未上传课程原始 Excel、PDF、参考论文全文或逐条标题预测。完整本地实验档案、第一轮和第二轮旧 ZIP 由情感负责人保留。模型二进制通过 Release 发布，来源与第三方说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 13. 还未验证的边界

- 本地测试系统为 macOS ARM64，不能自动代表最终 Linux 容器或其他 CPU 架构。
- 尚未完成组员最终主题模型的整合，也未发布课程要求的 ACR 镜像。
- 当前主题基线只做了有限配置探测，需要组员继续优化并确认最终交付。
- 隐藏测试集成绩未知；情感第二轮存在跨轮开发选择影响，不能把当前 CV 说成完全独立测试结果。
- 部署包和 GitHub Release 的大小不等于 Docker 镜像体积；进程 RSS 也不等于 Linux cgroup 的全部内存记账。

接下来最重要的推进条件是：**主题负责人交齐第 9 节材料，整合负责人据此完成双任务容器验收，然后共同冻结档位、CV 和提交镜像。**
