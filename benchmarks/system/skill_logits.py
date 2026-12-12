"""Score fixed choices with a local model. Requires only the planning packet and MLX."""

import argparse
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter


def checksum(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def score(packet, weights):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    mx.set_cache_limit(64 * 1024**2)
    mx.set_memory_limit(4 * 1024**3)
    model, tokenizer = load(str(weights))
    letters = [tokenizer.encode(value, add_special_tokens=False) for value in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ']
    if any(len(ids) != 1 for ids in letters):
        raise ValueError('One token per letter required')
    cache = make_prompt_cache(model)
    previous = []
    for row in packet['prompts']:
        started = perf_counter()
        ids = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                            tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if not isinstance(ids, list):
            ids = list(ids['input_ids'])
        if len(ids) >= model.args.max_position_embeddings:
            raise ValueError('The complete skill documents must fit without truncation')
        common = 0
        for before, after in zip(previous, ids[:-1]):
            if before != after:
                break
            common += 1
        discard = len(previous) - common
        if discard and trim_prompt_cache(cache, discard) != discard:
            raise RuntimeError('Prompt cache contains unrelated context')
        for start in range(common, len(ids)-1, 256):
            part = ids[start:min(start+256, len(ids)-1)]
            mx.eval(model.model(mx.array([part]), cache=cache))
            if mx.get_peak_memory() > 4 * 1024**3:
                raise MemoryError('MLX working set crossed 4 GiB')
            if start % 4096 == 0:
                print('prefix', start, len(ids), mx.get_peak_memory(), flush=True)
        logits = model(mx.array([[ids[-1]]]), cache=cache)[0, -1]
        scores = logits[mx.array([item[0] for item in letters[:len(row['order'])]])].tolist()
        previous = ids
        print(row['case'], row['arm'], len(ids), common, flush=True)
        yield {'arm': row['arm'], 'case': row['case'], 'order': row['order'],
               'prompt_sha256': sha256(row['prompt'].encode()).hexdigest(),
               'logits': scores, 'tokens': len(ids), 'reused_tokens': common,
               'peak_mlx_bytes': mx.get_peak_memory(), 'seconds': round(perf_counter()-started, 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('weights', type=Path)
    args = parser.parse_args()
    inputs = args.directory / 'prompts.json'
    registration = json.loads((args.directory / 'registration.json').read_bytes())
    files = {path.name: checksum(path) for path in sorted(args.weights.iterdir()) if path.is_file()}
    if files['model.safetensors'] != registration['weights_sha256']:
        raise ValueError('Unexpected model weights')
    packet = json.loads(inputs.read_bytes())
    header = {'prompts_sha256': checksum(inputs), 'model_files': files, 'script_sha256': checksum(Path(__file__)),
              'versions': {key: version(key) for key in ('mlx', 'mlx-lm', 'transformers', 'tokenizers')}}
    with (args.directory / 'votes.jsonl').open('x') as output:
        print(json.dumps(header), file=output, flush=True)
        for row in score(packet, args.weights):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)


if __name__ == '__main__':
    main()
