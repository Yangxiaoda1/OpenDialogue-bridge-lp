"""GPT-Live render process. No audio, GPT or WebRTC dependencies at import time."""
import os
from pathlib import Path
from queue import Empty, Full


class RenderStream:
    """Single queue consumer. Track generations independently from turn IDs."""

    def __init__(self, renderer, stride=1):
        self.renderer = renderer
        self.stride = max(1, int(stride))
        self.generation = -1
        self.count = 0
        self.held = None

    def reset(self, generation):
        if generation >= self.generation:
            self.renderer.reset()
            self.generation = generation
            self.count = 0
            self.held = None

    def consume(self, item):
        generation = int(item.get('generation', self.generation if item.get('type') == 'reset' else 0))
        if generation < self.generation:
            return []
        if item.get('type') == 'reset':
            self.reset(generation)
            return []
        chunk = item['motion_np']
        start = int(item['produced_start'])
        end = int(item['produced_end'])
        n = end - start
        if n <= 0 or chunk.shape != (1, n, 512):
            raise ValueError('Expected [1, produced_end - produced_start, 512]')
        if generation > self.generation:
            self.reset(generation)

        # Keep all 25 Hz inputs for Bridge, even when the host skips expensive W/G calls.
        offsets = list(range((-self.count) % self.stride, n, self.stride))
        decoded = self.renderer.render(chunk, offsets=offsets)
        selected = dict(zip(offsets, decoded, strict=True))
        frames = []
        for i in range(n):
            if i in selected:
                self.held = selected[i]
            frames.append(dict(frame=self.held, generation=generation, frame_idx=start + i,
                               mode=str(item.get('mode', '')), turn_id=int(item.get('turn_id', 0)),
                               visible=bool(item.get('visible', False))))
        self.count += n
        return frames


def _put_latest(queue, frame):
    try:
        queue.put_nowait(frame)
    except Full:
        try:
            queue.get_nowait()
        except Empty:
            pass
        try:
            queue.put_nowait(frame)
        except Full:
            pass


def render_worker(args, anchor_q, motion_q, frame_q):
    """Drop-in spawn target for DyStreamWorkerManager in GPT-Live."""
    os.environ.update(TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1')
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_device(args.render_gpu)
    import app
    from .renderer import BridgeLPRenderer

    default = Path(app.__file__).resolve().parent / 'assets/demo_avatar/ref.png'
    renderer = BridgeLPRenderer(os.getenv('DYSTREAM_REF_IMAGE', str(default)))
    stride = int(os.getenv('PIPE_FRAME_STRIDE', '1'))
    stream = RenderStream(renderer, stride)
    warm = max(1, round(args.hop_ms * 25 / 1000))
    renderer.render(renderer.anchor.reshape(1, 1, 512).repeat(warm, axis=1))
    renderer.reset()
    anchor_q.put(renderer.anchor)
    print(f'[Bridge LP] step 20000 ready, stride={stream.stride}', flush=True)
    while True:
        item = motion_q.get()
        if item is None:
            return
        for frame in stream.consume(item):
            _put_latest(frame_q, frame)
