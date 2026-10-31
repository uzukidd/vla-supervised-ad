"""Audit exported scene membership against official nuScenes splits.
English report and Chinese notes are saved; the downloaded Python is parsed, never executed.
"""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
URL='https://raw.githubusercontent.com/nutonomy/nuscenes-devkit/master/python-sdk/nuscenes/utils/splits.py'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export-root',type=Path,default=ROOT/'output/bev_dataset/20261026_095449_949291_60a8')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--split-source',type=Path,help='Optional locally downloaded official splits.py; parsed, never executed')
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    raw=args.split_source.read_bytes() if args.split_source else urllib.request.urlopen(URL,timeout=40).read()
    (args.output_dir/'official_splits_source.py.txt').write_bytes(raw)
    tree=ast.parse(raw.decode('utf-8'))
    lists={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.value,(ast.List,ast.Tuple)):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ('train_detect','train_track','val','test','mini_train','mini_val'):
                    lists[target.id]=ast.literal_eval(node.value)
    lists['train']=sorted(set(lists['train_detect']+lists['train_track']))
    assert len(lists['train'])==700 and len(lists['val'])==150 and len(lists['test'])==150
    assert len(set(lists['train']+lists['val']+lists['test']))==1000
    meta=json.loads((args.export_root/'dataset.json').read_text(encoding='utf-8'))
    rows=[json.loads(s) for s in (args.export_root/meta['sample_index']).read_text(encoding='utf-8').splitlines() if s.strip()]
    counts=Counter(row['scene'] for row in rows)
    membership={s:next((k for k in ('train','val','test') if s in lists[k]),'unlisted') for s in counts}
    groups={k:{'scenes':sorted(s for s in counts if membership[s]==k),
               'scene_count':sum(membership[s]==k for s in counts),
               'frame_count':sum(n for s,n in counts.items() if membership[s]==k)} for k in ('train','val','test','unlisted')}
    previews=[]
    for name in ('scene0001_default_verified','scene0001_frame10_single_sweep'):
        path=ROOT/'outputs/bevfusion_default'/name/'run.json'
        run=json.loads(path.read_text(encoding='utf-8'))
        previews.append({'run':name,'sample_token':run['sample_token'],'scene':run['scene'],
                         'official_split':membership.get(run['scene'],'unlisted'),
                         'interpretation':'execution preview on official training scene; not held-out evaluation'})
    val_tokens=[row['sample_token'] for row in rows if membership[row['scene']]=='val']
    train_tokens=[row['sample_token'] for row in rows if membership[row['scene']]=='train']
    (args.output_dir/'train_sample_tokens.txt').write_text('\n'.join(train_tokens)+'\n',encoding='utf-8')
    (args.output_dir/'val_sample_tokens.txt').write_text('\n'.join(val_tokens)+'\n',encoding='utf-8')
    report={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'official_source':URL,
            'source_sha256':hashlib.sha256(raw).hexdigest(),'source_executed':False,
            'official_sizes':{k:len(lists[k]) for k in ('train','val','test','mini_train','mini_val')},
            'export_root':str(args.export_root),'export_split_counts':groups,'preview_runs':previews,
            'checkpoint_provenance':'Checkpoint contains state_dict only; exact training sample manifest cannot be proven from weights.',
            'notes_en':['The standard BEVFusion converter uses official scene-level splits.',
                        'Both existing previews belong to official train and cannot establish held-out generalization.',
                        'Using official-val samples for local head training contaminates subsequent official-val evaluation.',
                        'Scene-fused future-frame labels are supervision only and must not become student inputs.'],
            'notes_zh':['原转换器使用官方按场景划分。','此前两帧均属于官方训练集，只能说明推理跑通，不能证明未见场景泛化。',
                        '权重只有state_dict，无法仅凭权重证明完整训练样本清单。','若用官方val训练任务头，不能再把同一val当独立评估集。']}
    (args.output_dir/'split_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
