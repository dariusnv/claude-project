"""Reads a play session's logs and says, minute by minute, what limited it and where.

A session is given as its frame log (logs/perf-<date>-<time>.csv) or as the logs folder (its newest session). Beside
the frame log it reads, where they are there:

  perf-<date>-<time>.sec.csv   the once-a-second record: where the player was, what streamed, whose processor time,
                               memory (crates/larp-gpu/src/persecond.rs)
  larp-*.log                   the launcher's log of the same start (UTF-16 or UTF-8): its session line, and its
                               warnings and errors counted

  python -I tools/playlog.py <session> [--worst N] [--stretch S]

Prints the session line, then per minute: frame rate, 1% low, the frames over 33 ms, the share of frames the card
held back (gpu_lag_ms of 1 ms or more), the card's frame-to-frame time (its busy time only when it held frames
back) and the processor's time per frame, the layer's time, the
pipelines waited for and shaders translated, then from the record the player's place and speed, the most card
memory in use, what streamed in and whose processor time it was. Each minute and stretch says what limited it (the card,
the frame-rate cap, or whose processor time) and what its frames over 33 ms waited on (pipelines, the card,
streaming, or whose processor time). Last the worst stretches of S seconds (10 by default), ranked by their 1% low. Logs from before the card's columns and the record
give what they have.
"""

import os
import sys

CARD_BOUND_MS = 1.0
LONG_MS = 1000.0 / 30.0


def low(frames):
    """The 1% low: the rate of the 99th percentile frame time."""
    if not frames:
        return 0.0
    s = sorted(frames)
    return 1000.0 / s[min(len(s) - 1, round((len(s) - 1) * 0.99))]


def number(text):
    return float(text) if text else None


def find_session(arg):
    if os.path.isdir(arg):
        csvs = sorted(f for f in os.listdir(arg) if f.startswith('perf-') and f.endswith('.csv') and f.count('.') == 1)
        if not csvs:
            sys.exit(f'no frame log in {arg}')
        return os.path.join(arg, csvs[-1])
    return arg


def read_text(path):
    with open(path, 'rb') as f:
        raw = f.read()
    for bom, codec in ((b'\xff\xfe', 'utf-16-le'), (b'\xfe\xff', 'utf-16-be'), (b'\xef\xbb\xbf', 'utf-8')):
        if raw.startswith(bom):
            return raw[len(bom):].decode(codec, 'replace')
    return raw.decode('utf-16-le' if raw[1:2] == b'\0' else 'utf-8', 'replace')


def find_log(csv):
    """The launcher's log of the same start: the last one whose stamp is not after the frame log's."""
    folder, name = os.path.split(csv)
    stamp = name[len('perf-'):-len('.csv')]
    stamped = [(f[-len('yyyymmdd-hhmmss.log'):-len('.log')], f) for f in os.listdir(folder or '.') if f.startswith('larp-') and f.endswith('.log')]
    before = [s for s in stamped if s[0] <= stamp]
    return os.path.join(folder, max(before)[1]) if before else None


def read_log(path):
    session, warnings, errors = None, 0, 0
    for line in read_text(path).splitlines():
        if 'perf           session:' in line:
            session = line.split('session:', 1)[1].strip()
        elif ' WARN ' in line:
            warnings += 1
        elif ' ERROR ' in line:
            errors += 1
    return session, warnings, errors


# A frame's fields as read_frames gives them.
T, FRAME, PACE, BUSY, CPU, LAYER, STALLS, TRANSLATIONS, PIPELINE_MS, WAIT_MS, GPU, LAG = range(12)


def read_frames(path):
    """Per frame: t_s, frame_ms, pace_ms, busy_ms, cpu_ms, the layer's ms, stalls, translations, the ms waited for
    pipelines and translating, the ms waited for the card, gpu_ms, gpu_lag_ms."""
    with open(path, encoding='utf-8', errors='replace') as f:
        head = f.readline().strip().split(',')
        at = {name: i for i, name in enumerate(head)}
        layer = [at[n] for n in ('draw_ms', 'state_ms', 'copy_ms', 'list_ms', 'submit_ms', 'present_ms', 'stall_ms', 'translate_ms', 'wait_ms') if n in at]
        t, fr, pace, busy, cpu = at['t_s'], at['frame_ms'], at['pace_ms'], at['busy_ms'], at['cpu_ms']
        stalls, trans = at['stalls'], at['translations']
        stall_ms, translate_ms, wait_ms = at['stall_ms'], at['translate_ms'], at['wait_ms']
        gpu, lag = at.get('gpu_ms'), at.get('gpu_lag_ms')
        rows = []
        for line in f:
            v = line.rstrip('\n').split(',')
            if len(v) < len(head) - 2:
                continue
            rows.append((
                float(v[t]), float(v[fr]), float(v[pace]), float(v[busy]), float(v[cpu]),
                sum(float(v[i]) for i in layer), int(v[stalls]), int(v[trans]),
                float(v[stall_ms]) + float(v[translate_ms]), float(v[wait_ms]),
                number(v[gpu]) if gpu is not None and gpu < len(v) else None,
                number(v[lag]) if lag is not None and lag < len(v) else None,
            ))
    return rows


def read_seconds(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8', errors='replace') as f:
        head = f.readline().strip().split(',')
        return [dict(zip(head, line.rstrip('\n').split(','))) for line in f]


class Stretch:
    def __init__(self, rows, seconds):
        self.rows, self.seconds = rows, seconds
        frames = [r[FRAME] for r in rows]
        n = len(rows) or 1
        self.fps = len(rows) * 1000.0 / (sum(frames) or 1)
        self.low = low(frames)
        self.long = [r for r in rows if r[FRAME] > LONG_MS]
        self.worst = max(frames, default=0.0)
        self.pace = sum(r[PACE] for r in rows) / n
        self.busy = sum(r[BUSY] for r in rows) / n
        self.layer = sum(r[LAYER] for r in rows) / n
        self.stalls = sum(r[STALLS] for r in rows)
        self.translations = sum(r[TRANSLATIONS] for r in rows)
        carded = [r for r in rows if r[GPU] is not None and r[LAG] is not None]
        self.carded = len(carded)
        self.gpu = sum(r[GPU] for r in carded) / (len(carded) or 1)
        self.card_bound = sum(1 for r in carded if r[LAG] >= CARD_BOUND_MS) / (len(carded) or 1)

    def total(self, key):
        return sum(float(s[key]) for s in self.seconds if s.get(key))

    def most(self, key):
        return max((float(s[key]) for s in self.seconds if s.get(key)), default=0.0)

    def place(self):
        placed = [s for s in self.seconds if s.get('x')]
        if not placed:
            return '-'
        s = placed[len(placed) // 2]
        how = 'car' if s['vehicle'] == '1' else 'foot'
        if s['interior'] == '1':
            how += ' in'
        speed = max(float(p['speed_kmh']) for p in placed)
        return f"({s['x']},{s['y']},{s['z']}) {how} {speed:.0f}km/h {s['clock']}"

    def cpu_owner(self):
        classes = {c: self.total(f'{c}_cpu_ms') for c in ('title', 'layer', 'driver', 'other')}
        return 'cpu:' + max(classes, key=classes.get) if any(classes.values()) else 'cpu'

    def limit(self):
        """What held the stretch's frames back: the card (it was behind on half of them or more), the cap (the
        title slept on its frame clock, 1 ms a frame or more), else the processor, by whose threads ran most."""
        if self.carded and self.card_bound >= 0.5:
            return 'card'
        if self.pace >= 1.0:
            return 'cap'
        return self.cpu_owner()

    def hitches(self):
        """What the frames over 33 ms waited on, by the largest share of their time over 16.7 ms: pipelines (waited
        for or translated), the card (waited for, or the card behind), else streaming where reads were late, else the
        processor."""
        if not self.long:
            return ''
        over = sum(r[FRAME] - 1000.0 / 60.0 for r in self.long) or 1.0
        pipelines = sum(r[PIPELINE_MS] for r in self.long) / over
        card = sum(max(r[WAIT_MS], r[LAG] or 0.0) for r in self.long) / over
        if max(pipelines, card) >= 0.3:
            return 'pipelines' if pipelines >= card else 'card'
        if self.seconds and self.total('disk_late'):
            return 'streaming'
        return self.cpu_owner()

    def cells(self):
        card = f'{self.card_bound * 100:3.0f}% {self.gpu:5.1f}' if self.carded else '    -     -'
        cells = f'{self.fps:5.1f} {self.low:5.1f} {len(self.long):4d} {card} {self.busy:5.1f} {self.layer:5.1f} {self.stalls:4d} {self.translations:4d}'
        if self.seconds:
            n = len(self.seconds) or 1
            cpu = '/'.join(f"{self.total(f'{c}_cpu_ms') / n:.0f}" for c in ('title', 'layer', 'driver'))
            cells += (f" {self.most('vram_mb') / 1024:5.1f} {self.total('disk_mb'):6.0f} {self.total('texture_up_mb') + self.total('buffer_up_mb'):6.0f}"
                      f" {self.total('pipelines_made'):4.0f} {cpu:>9}  {self.place()}")
        return cells


HEAD = '  fps   1%lo >33ms card  gpu   busy layer stal tran'
HEAD_SECONDS = '  vram  diskMB   upMB mkPS cpu t/l/d   place'


def main():
    args = sys.argv[1:]
    worst, stretch = 10, 10.0
    if '--worst' in args:
        i = args.index('--worst')
        worst = int(args[i + 1])
        del args[i:i + 2]
    if '--stretch' in args:
        i = args.index('--stretch')
        stretch = float(args[i + 1])
        del args[i:i + 2]
    if len(args) != 1:
        sys.exit(__doc__)
    csv = find_session(args[0])
    rows = read_frames(csv)
    seconds = read_seconds(csv[:-len('.csv')] + '.sec.csv')
    log = find_log(csv)
    print(f'frame log {os.path.basename(csv)}: {len(rows)} frames, {rows[-1][0] / 60 if rows else 0:.1f} min')
    if log:
        session, warnings, errors = read_log(log)
        print(f'log {os.path.basename(log)}: {warnings} warnings, {errors} errors')
        if session:
            print(f'session: {session}')
    if not rows:
        return
    whole = Stretch(rows, seconds)
    print(f'whole: {whole.fps:.1f} fps, 1% low {whole.low:.1f}, {len(whole.long)} frames over 33 ms, worst {whole.worst:.0f} ms')

    def cut(width):
        """The session in stretches of `width` seconds: (start, Stretch)."""
        out, by = [], {}
        for r in rows:
            by.setdefault(int(r[0] // width), []).append(r)
        sec_by = {}
        for s in seconds:
            sec_by.setdefault(int(float(s['t_s']) // width), []).append(s)
        for k in sorted(by):
            out.append((k * width, Stretch(by[k], sec_by.get(k, []))))
        return out

    print()
    print(' min' + HEAD + (HEAD_SECONDS if seconds else '') + '  limit hitches')
    for start, s in cut(60.0):
        print(f'{start / 60:4.0f}{s.cells()}  {s.limit()} {s.hitches()}')
    print()
    print(f'worst {worst} stretches of {stretch:.0f} s by 1% low:')
    print('   at s' + HEAD + (HEAD_SECONDS if seconds else '') + '  limit hitches')
    ranked = sorted((c for c in cut(stretch) if len(c[1].rows) >= 10), key=lambda c: c[1].low)
    for start, s in ranked[:worst]:
        print(f'{start:7.0f}{s.cells()}  {s.limit()} {s.hitches()}')


if __name__ == '__main__':
    main()
