"""由主题分类负责人实现。当前故意不提供占位预测，避免误提交假结果。"""
from pathlib import Path


class TopicPredictor:
    def __init__(self, model_dir: Path):
        # TODO：在这里加载最终主题模型、预处理器、标签映射并预热。
        # model_dir 默认指向仓库根目录 topic_model/。
        # 禁止把加载操作推迟到 predict 或调用网络服务。
        raise NotImplementedError('主题负责人尚未接入最终模型：请实现 integration/topic_adapter.py')

    def predict(self, news_text: str) -> dict:
        # TODO：返回模型真实预测；topic 必须是 "1" 到 "18" 的字符串 ID。
        # probability 必须对应返回的该类别，且是 [0,1] 的浮点数。
        raise NotImplementedError
