"""Convert the existing Unigram vocabulary, scores and normalization map without retraining."""
import base64
import hashlib
import json
from pathlib import Path
from sentencepiece import sentencepiece_model_pb2 as pb

ROOT = Path(__file__).resolve().parent
source = ROOT / 'assets/encoder/tokenizer.json'
spec = json.loads(source.read_text())
assert spec['model']['type'] == 'Unigram'
assert spec['normalizer']['type'] == 'Precompiled'
model = pb.ModelProto()
for index, (text, score) in enumerate(spec['model']['vocab']):
    piece = model.pieces.add()
    piece.piece = text
    piece.score = score
    piece.type = pb.ModelProto.SentencePiece.NORMAL
    if index == 3:
        piece.type = pb.ModelProto.SentencePiece.UNKNOWN
    elif index in (0, 1, 2, 250001):
        piece.type = pb.ModelProto.SentencePiece.CONTROL
model.trainer_spec.model_type = pb.TrainerSpec.UNIGRAM
model.trainer_spec.vocab_size = len(model.pieces)
model.trainer_spec.unk_id = 3
model.trainer_spec.bos_id = 0
model.trainer_spec.eos_id = 2
model.trainer_spec.pad_id = 1
model.trainer_spec.unk_piece = '<unk>'
model.trainer_spec.bos_piece = '<s>'
model.trainer_spec.eos_piece = '</s>'
model.trainer_spec.pad_piece = '<pad>'
model.normalizer_spec.name = 'precompiled_from_original'
model.normalizer_spec.precompiled_charsmap = base64.b64decode(spec['normalizer']['precompiled_charsmap'])
model.normalizer_spec.add_dummy_prefix = True
model.normalizer_spec.remove_extra_whitespaces = True
model.normalizer_spec.escape_whitespaces = True
target = source.with_name('tokenizer.model')
target.write_bytes(model.SerializeToString())
metadata = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'output_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
            'bytes': target.stat().st_size, 'vocabulary': len(model.pieces),
            'training_performed': False, 'ids_scores_and_normalization_map_preserved': True}
(ROOT/'results/tokenizer_conversion.json').write_text(json.dumps(metadata,indent=2))
print(metadata)
