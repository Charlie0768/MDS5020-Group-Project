# 第三方资源与修改说明

中、高档语义编码器来自 [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)，固定 revision 为 `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`，模型页面标注 Apache-2.0。

原始文件为官方 `onnx/model_qint8_arm64.onnx`。本项目保留其已有量化权重，将词表查找从 ONNX 图移到 NumPy 只读内存映射，并将原 tokenizer 的 Unigram 词表、分数、ID 和规范化信息转换为原生 SentencePiece 表示。没有重新训练预训练编码器。修改脚本位于 `sentiment_compressed/`；来源与 SHA-256 记录在部署包 `MODEL_INFO.json`。

Apache-2.0 文本位于 `sentiment_round2/assets/encoder/APACHE-2.0.txt`，并随中、高档部署包提供。原模型说明保留在 `sentiment_round2/assets/encoder/README.md`。

NumPy、SciPy、scikit-learn、Jieba、SentencePiece、ONNX Runtime、FastAPI 等依赖分别遵循各自许可证；安装包携带其许可证与元数据。课程原始数据、作业 PDF、原始参考论文不在此公开仓库重新分发，组员通过课程渠道取得。
