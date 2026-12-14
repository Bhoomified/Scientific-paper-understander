"""Fine-tune full M1, export auditable evidence and a native checkpoint per seed."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
# isort: split
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch

from papertrace.common.config import load_config, resolve_path
from papertrace.roles.dataset import LABELS, class_weights, label_counts, load_csabstruct
from papertrace.roles.train import train


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--no-context', action='store_true')
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required: select a GPU runtime in Colab.')
    cfg = load_config('configs/m1_phase2.yaml', {'train': {'batch_size': args.batch_size, 'eval_batch_size': args.batch_size, 'epochs': args.epochs}, 'model': {'use_context': not args.no_context}})
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = ('no_context' if args.no_context else 'context') + f'_seed{args.seed}'
    dest = root / name
    if dest.exists():
        raise FileExistsError(f'{dest} already exists; use a new output directory or retain the completed run.')
    dest.mkdir()
    ckpt = dest / 'checkpoint'
    stats = {}
    for split, filename in cfg['data'].items():
        p = resolve_path(filename)
        docs = load_csabstruct(p)
        counts = label_counts(docs)
        stats[split] = {'abstracts': len(docs), 'sentences': sum(counts.values()), 'classes': {lab: counts[i] for i, lab in enumerate(LABELS)}, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    print(json.dumps(stats, indent=2), flush=True)
    dump(dest / 'dataset.json', stats)
    weights = class_weights(load_csabstruct(resolve_path(cfg['data']['train']))).tolist()
    start = time.perf_counter()
    r = train(cfg, seed=args.seed, output_dir=ckpt)
    report = {k: v for k, v in r['test'].items() if k not in ('gold', 'pred')}
    report.update({'seed': args.seed, 'variant': name, 'dev_macro_f1': r['dev']['macro_f1'], 'params': r['params'], 'train_time_s': r['train_time_s'], 'infer_ms_per_sentence': r['infer_ms_per_sentence'], 'device': torch.cuda.get_device_name(0), 'class_weights': dict(zip(LABELS, weights, strict=False)), 'config': cfg, 'wall_time_s': time.perf_counter()-start, 'torch_version': str(torch.__version__)})
    dump(dest / 'metrics.json', report)
    dump(dest / 'history.json', r['history'])
    errors = []
    offset = 0
    for doc in r['test_docs']:
        for sentence in doc.sentences:
            g = r['test']['gold'][offset]
            p = r['test']['pred'][offset]
            offset += 1
            if g != p:
                errors.append({'abstract_id': doc.doc_id, 'sentence': sentence, 'gold': LABELS[g], 'prediction': LABELS[p]})
    dump(dest / 'errors.json', errors)
    fig, ax = plt.subplots(figsize=(7, 5))
    cm = np.array(report['confusion_matrix'])
    im = ax.imshow(cm, cmap='Blues')
    fig.colorbar(im, ax=ax)
    ax.set(xticks=range(5), yticks=range(5), xticklabels=LABELS, yticklabels=LABELS, xlabel='Predicted', ylabel='Gold', title='CSAbstruct held-out test')
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max()/2 else 'black')
    fig.tight_layout()
    fig.savefig(dest/'confusion.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots()
    h = r['history']
    ax.plot([x['epoch'] for x in h], [x['train_loss'] for x in h], 'o-', label='train')
    ax.plot([x['epoch'] for x in h], [x['dev_loss'] for x in h], 'o-', label='dev')
    ax.set(xlabel='Epoch', ylabel='Weighted CE')
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest/'loss.png', dpi=160)
    plt.close(fig)
    # Checkpoint export chosen only by validation score, never by test score.
    runs = [json.loads(p.read_text()) for p in root.glob('context_seed*/metrics.json')]
    if runs:
        best = max(runs, key=lambda x: (x['dev_macro_f1'], -x['seed']))
        best_dir = root / best['variant']
        stage = root / '_export'
        shutil.rmtree(stage, ignore_errors=True)
        (stage/'checkpoints').mkdir(parents=True)
        shutil.copytree(best_dir/'checkpoint', stage/'checkpoints'/'m1_phase2')
        evidence = stage/'results'/'phase2'
        evidence.mkdir(parents=True)
        dump(evidence/'m1_summary.json', {'selected': best, 'runs': runs, 'macro_mean': float(np.mean([x['macro_f1'] for x in runs])), 'macro_std': float(np.std([x['macro_f1'] for x in runs], ddof=1)) if len(runs)>1 else None, 'micro_mean': float(np.mean([x['micro_f1'] for x in runs])), 'ablation_runs': [json.loads(p.read_text()) for p in root.glob('no_context_seed*/metrics.json')]})
        for f in ('dataset.json','history.json','errors.json','confusion.png','loss.png'):
            shutil.copy2(best_dir/f, evidence/f)
        for f in ('m1_phase2_leakage.json', 'leakage_exclusions.json'):
            source = resolve_path('data') / f
            if source.is_file():
                shutil.copy2(source, evidence/f)
        shutil.make_archive(str(root/'papertrace_m1_trained'), 'zip', stage)
        shutil.rmtree(stage)
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    main()
