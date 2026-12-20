"""Prepare local FaceForensics++ clips for the agreed A2 experiment."""
import argparse
import csv
import json
import shutil
import subprocess
import wave
from pathlib import Path

ROOT = Path('data')
BASE = ROOT / 'faceforensics'
SOURCE = BASE / 'original_sequences/youtube/raw/videos'
OUT = BASE / 'processed'
AUDIO = ROOT / 'audio'
SIZE, FPS, SECONDS, COUNT = 512, 25, 5, 25


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def probe(path):
    return json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_streams', '-show_format',
        '-of', 'json', str(path)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--pad-to-seconds',
        type=float,
        default=None,
        help='Optional frozen tail padding duration in seconds (disabled by default).',
    )
    args = parser.parse_args()

    for tool in ('ffmpeg', 'ffprobe'):
        if not shutil.which(tool):
            raise SystemExit(f'{tool} not found on PATH. Refresh PATH first.')
    videos = sorted(SOURCE.glob('*.mp4'))
    audios = sorted(AUDIO.glob('clip_*.wav'))
    if len(videos) != COUNT or len(audios) != COUNT:
        raise SystemExit(f'Expected 25 videos and 25 WAVs; found {len(videos)} and {len(audios)}.')
    with (ROOT / 'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        ravdess = {Path(r['audio_path']).name: r for r in csv.DictReader(f)}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # Use center crop instead of letterbox padding to avoid black bars.
    vf = ('scale=512:512:force_original_aspect_ratio=increase:force_divisible_by=2,'
          'crop=512:512,setsar=1,fps=25')
    if args.pad_to_seconds is not None and args.pad_to_seconds > 0:
        vf += f',tpad=stop_mode=clone:stop_duration={args.pad_to_seconds}'
    for source, audio in zip(videos, audios):
        meta = probe(source)
        v = next(s for s in meta['streams'] if s['codec_type'] == 'video')
        duration = float(v.get('duration') or meta['format']['duration'])
        with wave.open(str(audio), 'rb') as wav:
            if (wav.getnchannels(), wav.getframerate()) != (1, 16000):
                raise RuntimeError(f'Unexpected audio format: {audio}')
            audio_duration = wav.getnframes() / wav.getframerate()
            if abs(audio_duration - SECONDS) > 0.05:
                raise RuntimeError(f'Unexpected audio duration: {audio}: {audio_duration}')
        record = ravdess[audio.name]
        dest = OUT / f'ffpp_{source.stem}.mp4'
        temp = dest.with_suffix('.tmp.mp4')
        target_duration = float(args.pad_to_seconds) if args.pad_to_seconds else min(duration, float(SECONDS))
        print(f'[{len(rows)+1}/{COUNT}] Checking and processing {source.name}', flush=True)
        # Decode the entire original to catch incomplete downloads.
        run('ffmpeg', '-v', 'error', '-xerror', '-i', source, '-map', '0:v:0', '-f', 'null', '-')
        run('ffmpeg', '-v', 'error', '-xerror', '-y', '-i', source,
            '-map', '0:v:0', '-an', '-vf', vf, '-t', target_duration,
            '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', temp)
        out = next(s for s in probe(temp)['streams'] if s['codec_type'] == 'video')
        if (out['width'], out['height'], out['avg_frame_rate']) != (SIZE, SIZE, '25/1'):
            raise RuntimeError(f'Unexpected output properties: {temp}')
        temp.replace(dest)
        pad_seconds = round(max(0.0, (args.pad_to_seconds or 0.0) - duration), 3)
        rows.append(dict(clip_id=dest.stem, source_dataset='FaceForensics++',
                         source_file=source.name, raw_path=source.as_posix(), video_path=dest.as_posix(),
                         audio_path=audio.as_posix(), audio_dataset='RAVDESS',
                         audio_source_file=record['source_file'], audio_role='separate driving audio, not original speech',
                         audio_duration_seconds=audio_duration,
                         source_has_audio=any(s['codec_type']=='audio' for s in meta['streams']),
                         source_duration_seconds=duration, video_padding_seconds=pad_seconds,
                         width=SIZE, height=SIZE, fps=FPS, duration_seconds=round(target_duration, 3),
                         codec='H.264 CRF 16 yuv420p', visual_review='pending', speech_review='pending'))
    with (BASE / 'manifest.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (BASE / 'README.md').write_text(
        '# FaceForensics++ experimental subset\n\n'
        'First 25 original raw videos from the authorized downloader; not a random sample. '
        'First five seconds resized with aspect-ratio-preserving padding, 25 FPS, H.264 CRF 18, yuv420p. '
        'Short videos are extended with their last frame. Original videos are unchanged. '
        'Processed clips are silent; separate RAVDESS WAVs are paired by sorted filename and are not original speech. '
        'Use identical driving audio in both clean and protected experiments. '
        'RAVDESS source: https://zenodo.org/records/1188976 (CC BY-NC-SA 4.0). '
        'Follow both datasets’ terms; do not redistribute restricted footage. '
        'This pairing and encoding are reproduction decisions. Manual face/speech review and pipeline compatibility remain pending.\n', encoding='utf-8')
    print('Done: 25 processed videos and data/faceforensics/manifest.csv', flush=True)


if __name__ == '__main__':
    main()
