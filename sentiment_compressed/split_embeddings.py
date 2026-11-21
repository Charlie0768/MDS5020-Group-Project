"""Keep the original UINT8 vocabulary on disk; gather only requested rows before ONNX."""
import hashlib
import json
from pathlib import Path
import onnx
from onnx import helper, numpy_helper, TensorProto
import numpy as np

ROOT = Path(__file__).resolve().parent
source = ROOT.parent/'sentiment_round2/assets/encoder/onnx/model_qint8_arm64.onnx'
model = onnx.load(source)
name = 'embeddings.word_embeddings.weight_quantized'
initializer = next(x for x in model.graph.initializer if x.name == name)
users = [x for x in model.graph.node if name in x.input]
assert len(users) == 1 and users[0].op_type == 'Gather'
gather = users[0]
assert list(gather.input) == [name, 'input_ids']
axis = next((helper.get_attribute_value(a) for a in gather.attribute if a.name == 'axis'), 0)
assert axis == 0
matrix = numpy_helper.to_array(initializer)
assert matrix.dtype == np.uint8 and matrix.shape == (250037, 384)
directory = ROOT/'assets/encoder'
np.save(directory/'word_embeddings_uint8.npy', matrix, allow_pickle=False)
model.graph.input.append(helper.make_tensor_value_info(gather.output[0], TensorProto.UINT8,
                                                       ['batch_size', 'sequence_length', 384]))
model.graph.node.remove(gather)
model.graph.initializer.remove(initializer)
onnx.checker.check_model(model)
target = directory/'onnx/encoder_without_word_table.onnx'
onnx.save(model,target)
record = {'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
          'source_bytes':source.stat().st_size, 'encoder_bytes':target.stat().st_size,
          'table_bytes':(directory/'word_embeddings_uint8.npy').stat().st_size,
          'encoder_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
          'table_sha256':hashlib.sha256((directory/'word_embeddings_uint8.npy').read_bytes()).hexdigest(),
          'shape':list(matrix.shape),'dtype':str(matrix.dtype),
          'change':'Move axis-0 Gather of unchanged UINT8 table to numpy memory-mapped lookup; remaining ONNX operators unchanged'}
(ROOT/'results/embedding_split.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
