"""Memory-conscious ONNX session; identical tokenizer, model and encoding math."""
import json
from pathlib import Path

from r2_models import SemanticEncoder


class CompactSemanticEncoder(SemanticEncoder):
    def __init__(self, directory, threads=2):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        directory = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        token_config = json.loads((directory / "tokenizer_config.json").read_text())
        pad_token = token_config["pad_token"]
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad_token), pad_token=pad_token)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        # Avoid holding a large CPU arena after variable-length single requests.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(directory / "onnx/model_qint8_arm64.onnx"), options,
                                           providers=["CPUExecutionProvider"])
        self.input_names = [node.name for node in self.session.get_inputs()]
