"""Source-side quality ablation, not a downstream detection experiment."""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

VARIANTS = {
    'encoding_control': {},
    'full': {},
    'no_face_allocation': {'face_allocation': False},
    'no_motion_scaling': {'motion_scaling': False},
    'no_visibility_loss': {'visibility_loss': False},
}


def variant_config(base, name):
    config = copy.deepcopy(base)
    config['ablation'] = dict(VARIANTS[name])
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--config', default='configs/default.yaml', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    inputs = sorted(args.input.glob('*.mp4')) if args.input.is_dir() else [args.input]
    if not inputs or not all(p.is_file() for p in inputs):
        parser.error('No input videos found')
    if args.dry_run:
        print(f'{len(inputs)} videos; {len(args.variants)} variants; {len(inputs)*len(args.variants)} runs')
        return
    import yaml
    import numpy as np
    from protect.pipeline import protect_video, resolve_device
    from protect.video import load_video, save_video
    from protect.evaluation import evaluate_videos
    base = yaml.safe_load(args.config.read_text(encoding='utf-8-sig'))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    fields = [
        'video', 'variant', 'status', 'error', 'processing_seconds',
        'initial_loss', 'final_loss', 'face_rms', 'background_rms',
        'face_to_background_ratio', 'max_perturbation', 'mse', 'psnr',
        'ssim', 'v_lpips'
    ]
    with (args.output_dir/'ablation_scores.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for source in inputs:
            for name in args.variants:
                row = {'video': source.name, 'variant': name}
                try:
                    frames, fps = load_video(source)
                    config = variant_config(base, name)
                    video_cfg = config.get('video', {})
                    start = time.perf_counter()
                    if name == 'encoding_control':
                        output, report = frames.copy(), {'protection_applied': False}
                    else:
                        output, report = protect_video(frames, config)
                    target = args.output_dir/name/source.name
                    save_video(
                        output,
                        target,
                        fps,
                        source_path=source,
                        crf=video_cfg.get('crf', 16),
                        pix_fmt=video_cfg.get('pix_fmt', 'yuv420p'),
                    )
                    row.update(
                        processing_seconds=time.perf_counter()-start,
                        initial_loss=report.get('initial_loss', ''),
                        final_loss=report.get('final_loss', ''),
                        face_rms=report.get('face_rms', ''),
                        background_rms=report.get('background_rms', ''),
                        face_to_background_ratio=report.get('face_to_background_ratio', ''),
                        max_perturbation=float(np.abs(output-frames).max()),
                    )
                    quality = evaluate_videos(source, target, device=str(resolve_device(config)))
                    row.update({k:quality[k] for k in ('mse','psnr','ssim','v_lpips')}, status='ok')
                    target.with_suffix('.json').write_text(json.dumps({'config':config,'report':report,'quality':quality},indent=2),encoding='utf-8')
                except Exception as exc:
                    row.update(status='error', error=str(exc))
                writer.writerow(row)
                file.flush()
                print(source.name, name, row['status'], row.get('error',''), flush=True)
    print('Saved', args.output_dir/'ablation_scores.csv')

if __name__ == '__main__':
    main()
