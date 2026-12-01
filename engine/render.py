"""Encode a wallpaper animation with FFmpeg."""

import subprocess


def encode(animation, destination, preview):
    width, height = animation.source_size
    duration = animation.duration
    fps = 24 if preview else animation.fps
    size = '960:540' if preview else '1920:1080'
    args = [
        'ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', f'{width}x{height}', '-framerate', str(fps), '-i', '-', '-an', '-filter_threads', '2',
        '-vf', f'scale={size}:flags=lanczos:out_color_matrix=bt709,setsar=1', '-c:v', 'libx264',
        '-threads', '5', '-crf', '16' if preview else '13', '-preset', 'veryfast' if preview else 'medium',
        '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', '-movflags', '+faststart', str(destination),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for number in range(round(duration * fps)):
            process.stdin.write(animation.frame(number / fps).tobytes())
            if number % fps == fps - 1:
                print(f'{(number + 1) // fps}/{duration:g} s', flush=True)
        process.stdin.close()
        if process.wait():
            raise SystemExit(process.returncode)
