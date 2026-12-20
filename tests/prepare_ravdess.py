import argparse
import csv
import json
import random
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path('data')
BASE = 'https://zenodo.org/records/1188976'
SEED = 42
FPS, SIZE, DURATION = 25, 512, 5

def run(*args):
    subprocess.run([str(a) for a in args], check=True)

def probe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))

def build_video_filter(size=SIZE, fps=FPS, pad_to_seconds=None):
    # Use center crop instead of letterbox padding so zero black bars enter face detectors.
    vf = (
        f'scale={size}:{size}:force_original_aspect_ratio=increase:force_divisible_by=2,'
        f'crop={size}:{size},setsar=1,fps={fps}'
    )
    if pad_to_seconds is not None and pad_to_seconds > 0:
        vf += f',tpad=stop_mode=clone:stop_duration={pad_to_seconds}'
    return vf

def main():
    parser = argparse.ArgumentParser(description='Prepare RAVDESS subset without black letterboxing.')
    parser.add_argument(
        '--pad-to-seconds',
        type=float,
        default=None,
        help='Optional frozen tail padding duration in seconds (disabled by default).',
    )
    args = parser.parse_args()

    for tool in ('ffmpeg','ffprobe'):
        if not shutil.which(tool):
            raise SystemExit(f'Missing {tool}; install FFmpeg first.')
    for folder in ('raw','processed','audio','downloads'):
        (ROOT/folder).mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    actors = sorted(rng.sample(range(1,25),5))
    rows = []
    for actor in actors:
        name = f'Video_Speech_Actor_{actor:02d}.zip'
        archive = ROOT/'downloads'/name
        url = f'{BASE}/files/{name}?download=1'
        if not archive.exists():
            print(f'Downloading {name}', flush=True)
            tmp = archive.with_suffix('.part')
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(archive)
        with zipfile.ZipFile(archive) as z:
            candidates = sorted(n for n in z.namelist() if Path(n).name.startswith('01-01-') and n.lower().endswith('.mp4'))
            for member in rng.sample(candidates, 5):
                raw = ROOT/'raw'/Path(member).name
                with z.open(member) as src, raw.open('wb') as dst:
                    shutil.copyfileobj(src,dst)
                meta = probe(raw)
                if not any(s['codec_type']=='audio' for s in meta['streams']):
                    raise RuntimeError(f'No audio: {raw}')
                video_stream = next(s for s in meta['streams'] if s['codec_type']=='video')
                duration = float(video_stream.get('duration') or meta['format']['duration'])
                target_duration = float(args.pad_to_seconds) if args.pad_to_seconds else min(duration, float(DURATION))
                ident = f'clip_{len(rows)+1:03d}'
                video = ROOT/'processed'/f'{ident}.mp4'
                audio = ROOT/'audio'/f'{ident}.wav'
                vf = build_video_filter(SIZE, FPS, pad_to_seconds=args.pad_to_seconds)
                cmd = ['ffmpeg','-hide_banner','-loglevel','error','-y','-i',raw,'-map','0:v:0','-map','0:a:0','-vf',vf]
                if args.pad_to_seconds:
                    cmd += ['-af','apad','-t',args.pad_to_seconds]
                else:
                    cmd += ['-t',target_duration]
                cmd += ['-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-c:a','aac','-ar','16000','-ac','1','-movflags','+faststart',video]
                run(*cmd)
                run('ffmpeg','-hide_banner','-loglevel','error','-y','-i',video,'-vn','-ac','1','-ar','16000','-c:a','pcm_s16le',audio)
                checked = probe(video)
                v = next(s for s in checked['streams'] if s['codec_type']=='video')
                if (v['width'],v['height'],v['avg_frame_rate']) != (SIZE,SIZE,'25/1'):
                    raise RuntimeError(f'Unexpected video properties: {video}')
                pad_seconds = round(max(0.0, (args.pad_to_seconds or 0.0) - duration), 3)
                rows.append(dict(clip_id=ident,actor_id=actor,source_file=raw.name,raw_path=raw.as_posix(),video_path=video.as_posix(),audio_path=audio.as_posix(),source_video_duration_seconds=duration,video_padding_seconds=pad_seconds,width=SIZE,height=SIZE,fps=FPS,duration_seconds=round(target_duration,3),source_url=url,license='CC BY-NC-SA 4.0',visual_review='pending'))
                print(f'Prepared {ident}: {raw.name}',flush=True)
    with (ROOT/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (ROOT/'README_RAVDESS.md').write_text('''# RAVDESS subset\n\nSource: Livingstone & Russo (2018), https://doi.org/10.1371/journal.pone.0196391. Dataset: https://zenodo.org/records/1188976. CC BY-NC-SA 4.0.\n\nFive randomly selected actors, five audiovisual speech clips per actor, seed 42. Processed to 512x512 with aspect-ratio-preserving padding, 25 FPS, five seconds, mono 16 kHz audio. Short videos are extended with their last frame and short audio with silence; longer media are trimmed. Matching WAV files are extracted from processed MP4 files.\n\nRAVDESS is a fallback dataset, not an exact reproduction of the original dataset. Visual and speech quality review and integration testing remain required. Do not publish manipulated participant footage without appropriate permissions.\n''',encoding='utf-8')
    print('Done: 25 clips, matching WAVs and data/manifest.csv. Manually review face visibility and speech quality.')

if __name__ == '__main__':
    main()