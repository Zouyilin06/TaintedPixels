"""Evaluate all existing matched MuseTalk output pairs through the running local API."""
import argparse
import csv
import math
import re
import statistics
from pathlib import Path

DETECTORS = ('npr', 'deepfake-v2', 'lipfd', 'xception-c40')
DEFAULT_DETECTORS = ('npr', 'deepfake-v2', 'lipfd')
PATTERN = re.compile(r'(.+)_(original|protected)_musetalk\.mp4$', re.I)
FIELDS = ['clip', 'detector', 'original_score', 'protected_score', 'score_change',
          'original_fake_rate', 'protected_fake_rate', 'original_units', 'protected_units', 'status', 'error']


def discover(folder):
    found = {}
    for path in sorted(folder.glob('*.mp4')):
        match = PATTERN.fullmatch(path.name)
        if match:
            clip, version = match.groups()
            if version.lower() in found.setdefault(clip, {}):
                raise ValueError(f'Duplicate {clip}: {version}')
            found[clip][version.lower()] = path
    if not found:
        raise ValueError('No matched naming pattern found')
    incomplete = [k for k,v in found.items() if set(v) != {'original','protected'}]
    if incomplete:
        raise ValueError('Incomplete pairs: ' + ', '.join(incomplete))
    return found


def score(result):
    value = float(result['mean_fake_score'])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'Invalid score: {value}')
    return value


def detect(api, path, detector, frames):
    import requests
    with path.open('rb') as f:
        response = requests.post(api.rstrip('/') + '/detect',
                                 files={'file': (path.name, f, 'video/mp4')},
                                 data={'detector': detector, 'frames': frames, 'batch_size': 8},
                                 timeout=(10, 360))
    if not response.ok:
        raise RuntimeError(f'HTTP {response.status_code}: {response.text[:500]}')
    result = response.json()
    if result.get('status') != 'completed':
        raise RuntimeError(f'Unexpected response: {result}')
    score(result)
    return result


def summarize(rows):
    from scipy.stats import wilcoxon
    summary = []
    for detector in sorted({r['detector'] for r in rows}):
        group = [r for r in rows if r['detector'] == detector and r['status'] == 'ok']
        a = [float(r['original_score']) for r in group]
        b = [float(r['protected_score']) for r in group]
        d = [y-x for x,y in zip(a,b)]
        summary.append(dict(detector=detector, pairs=len(d),
                            failed_pairs=sum(r['detector']==detector and r['status']!='ok' for r in rows),
                            original_mean=statistics.mean(a) if d else '',
                            protected_mean=statistics.mean(b) if d else '',
                            mean_change=statistics.mean(d) if d else '',
                            median_change=statistics.median(d) if d else '',
                            increased=sum(x>0 for x in d), decreased=sum(x<0 for x in d),
                            unchanged=sum(x==0 for x in d),
                            wilcoxon_p=float(wilcoxon(d).pvalue) if len(d)>=2 and any(d) else (1.0 if len(d)>=2 else '')))
    return summary


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def plot(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for detector in sorted({r['detector'] for r in rows}):
        group=[r for r in rows if r['detector']==detector and r['status']=='ok']
        if not group: continue
        fig, ax=plt.subplots(figsize=(6,5))
        for r in group:
            ax.plot([0,1], [float(r['original_score']), float(r['protected_score'])], 'o-', alpha=.55)
        ax.set_xticks([0,1], ['Unprotected source', 'Protected source'])
        ax.set_ylabel('Mean fake score (raw model output)')
        ax.set_ylim(0,1)
        ax.set_title(f'{detector}: {len(group)} matched MuseTalk pairs')
        fig.tight_layout(); fig.savefig(out/f'{detector}_paired.png',dpi=200); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--api',default='http://127.0.0.1:8001')
    p.add_argument('--detectors',nargs='+',choices=DETECTORS,default=list(DEFAULT_DETECTORS))
    p.add_argument('--frames',type=int,default=20)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if not 1<=args.frames<=200: p.error('frames must be 1–200')
    pairs=discover(args.input_dir)
    print(f'{len(pairs)} matched pairs; detectors: {args.detectors}',flush=True)
    if args.dry_run:
        for clip, pair in pairs.items(): print(clip, pair['original'].name, pair['protected'].name)
        return
    args.output_dir.mkdir(parents=True,exist_ok=True)
    target=args.output_dir/'paired_scores.csv'
    if target.exists(): p.error('Output already exists; choose a new directory')
    rows=[]
    for clip, pair in pairs.items():
        for detector in dict.fromkeys(args.detectors):
            row=dict(clip=clip,detector=detector,status='error',error='')
            print(f'{clip}: {detector}',flush=True)
            try:
                a=detect(args.api,pair['original'],detector,args.frames)
                b=detect(args.api,pair['protected'],detector,args.frames)
                av,bv=score(a),score(b)
                row.update(original_score=av,protected_score=bv,score_change=bv-av,
                           original_fake_rate=a.get('fake_rate',''),protected_fake_rate=b.get('fake_rate',''),
                           original_units=a.get('frames_tested',a.get('windows_tested','')),
                           protected_units=b.get('frames_tested',b.get('windows_tested','')),status='ok')
            except Exception as e:
                row['error']=str(e); print('FAILED:',e,flush=True)
            rows.append(row); write_csv(target,rows,FIELDS)
    summary=summarize(rows)
    write_csv(args.output_dir/'summary.csv',summary,list(summary[0]))
    plot(rows,args.output_dir)
    print('Results:',args.output_dir)
    if any(r['status']!='ok' for r in rows): raise SystemExit(1)

if __name__=='__main__': main()
