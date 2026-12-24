"""Render stored DyStream motion to a silent 25 FPS MP4 using ffmpeg."""
import argparse
import subprocess

import numpy as np

from .renderer import BridgeLPRenderer


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('image', help='Raw portrait or clean GPT-Live crop when using --anchor')
    cli.add_argument('motion', help='NumPy [1,T,512] or [T,512] array')
    cli.add_argument('output', help='New MP4 file')
    cli.add_argument('--anchor', help='NumPy 512-D LIA reference, skips app import')
    cli.add_argument('--chunk', type=int, default=5)
    args = cli.parse_args()
    motion = np.load(args.motion, allow_pickle=False)
    if motion.ndim == 2:
        motion = motion[None]
    if motion.ndim != 3 or motion.shape != (1, motion.shape[1], 512) or not motion.shape[1]:
        cli.error('Expected non-empty [1,T,512] or [T,512]')
    if args.chunk < 1:
        cli.error('chunk must be positive')
    anchor = np.load(args.anchor, allow_pickle=False) if args.anchor else None
    renderer = BridgeLPRenderer(args.image, anchor=anchor)
    cmd = ['ffmpeg', '-n', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
           '512x512', '-r', '25', '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '14',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', args.output]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for i in range(0, motion.shape[1], args.chunk):
            frames = renderer.render(motion[:, i:i + args.chunk])
            writer.stdin.write(frames.tobytes())
    if writer.returncode:
        raise SystemExit(writer.returncode)


if __name__ == '__main__':
    main()
