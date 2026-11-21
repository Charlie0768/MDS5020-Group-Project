"""Compact native Unigram tokenizer and existing INT8 ONNX encoder."""
import re
from pathlib import Path
import numpy as np


class NativeTokenizer:
    SPECIAL = {'<s>': 0, '<pad>': 1, '</s>': 2, '<unk>': 3, '<mask>': 250001}
    SPLIT = re.compile(r'(<s>|<pad>|</s>|<unk>|<mask>)')
    WHITESPACE = re.compile(r'[\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+')

    def __init__(self, path):
        import sentencepiece as sp
        self.processor = sp.SentencePieceProcessor(model_file=str(path))

    def encode_ids(self, text):
        parts = self.SPLIT.split(text)
        ids = []
        for i, part in enumerate(parts):
            if part in self.SPECIAL:
                ids.append(self.SPECIAL[part])
            elif part:
                if i+1 < len(parts) and parts[i+1] == '<mask>':
                    part = part.rstrip()
                # Original fast tokenizer performs Unicode WhitespaceSplit before Metaspace.
                part = self.WHITESPACE.sub(' ', part)
                ids.extend(self.processor.encode(part))
        return [0] + ids[:126] + [2]


class CompactSemanticEncoder:
    def __init__(self, directory, threads=2):
        import onnxruntime as ort
        directory = Path(directory)
        self.tokenizer = NativeTokenizer(directory / 'tokenizer.model')
        self.word_table = np.load(directory / 'word_embeddings_uint8.npy', mmap_mode='r', allow_pickle=False)
        # Touch every page at startup: measurements include the entire vocabulary residency.
        # This also avoids treating the first user request as a model-loading phase.
        self._startup_checksum = int(self.word_table.reshape(-1)[::4096].sum())
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        # Avoid holding a large CPU arena after variable-length single requests.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry('session.disable_prepacking', '1')
        self.session = ort.InferenceSession(str(directory / "onnx/encoder_without_word_table.onnx"), options,
                                           providers=["CPUExecutionProvider"])
        self.input_names = [node.name for node in self.session.get_inputs()]

    def encode(self, texts, batch_size=1):
        if batch_size != 1:
            raise ValueError('Use one item per ONNX call to match dynamic quantization evaluation.')
        vectors = []
        for text in texts:
            ids = np.asarray([self.tokenizer.encode_ids(text)], dtype=np.int64)
            mask = np.ones_like(ids)
            inputs = {'input_ids': ids, 'attention_mask': mask, 'token_type_ids': np.zeros_like(ids)}
            inputs['/embeddings/word_embeddings/Gather_output_0_quantized'] = self.word_table[ids]
            hidden = self.session.run(None, {name: inputs[name] for name in self.input_names})[0]
            mask = mask[..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            vectors.append(pooled)
        return np.concatenate(vectors).astype(np.float32)
