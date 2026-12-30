"""Test screen_to_pgn.py on made-up screen recordings of games from a PGN file, where every move is known.

Usage: .venv/bin/python -I tools/screen_to_pgn_test.py <folder> [case ...] [--seed N] [--plies 90] [--jobs 10]
       [--pgn games.pgn] [--pieces folder]
  --pgn: games of 50 half-moves or more, for example your own from Lichess.
  --pieces: the folder img/pieces of Scid (https://scid.sourceforge.net), which has the drawings.
Cases (default: all): see CASES below. The videos stay in <folder>, to look at what went wrong.
The pieces are real drawings (from Scid), but no site looks exactly like this: also try real recordings.
"""
import argparse, concurrent.futures, glob, os, pickle, random, re, subprocess, sys, time
import chess, chess.pgn, cv2
import numpy as np

PGN = PIECES = None  # set from the options
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS, W, H = 30, 1280, 720
GREEN, BROWN, BLUE = ((208, 238, 235), (82, 149, 115)), ((181, 217, 240), (99, 136, 181)), ((230, 227, 222), (173, 162, 140))
# pace = seconds between moves
CASES = {
    'plain':    dict(pieces='Cburnett', colours=BROWN, size=600.4, pace=(.5, 1.2)),
    'fast':     dict(pieces='Cburnett', colours=GREEN, size=616, pace=(.03, .5)),
    'noslide':  dict(pieces='Merida', colours=BLUE, size=560, pace=(.15, .8), slide=0),
    'drag':     dict(pieces='Alpha', colours=GREEN, size=640, pace=(.5, 1.2), drag=.6),
    'arrows':   dict(pieces='Cburnett', colours=BROWN, size=600, pace=(.6, 1.4), arrows=.5),
    'black':    dict(pieces='Merida', colours=GREEN, size=533.3, pace=(.4, 1), flip=True),
    'small':    dict(pieces='Cburnett', colours=BROWN, size=251, pace=(.4, 1), crf=33),
    'wood':     dict(pieces='Good Companion', colours=BROWN, size=600, pace=(.4, 1), wood=True, crf=28),
    'analysis': dict(pieces='Cburnett', colours=GREEN, size=600, pace=(.4, 1), analysis=.12),
    'two':      dict(pieces='Alpha', colours=BROWN, size=600, pace=(.3, .8), games=2, dialog=True),
    'promote':  dict(pieces='Merida', colours=GREEN, size=600, pace=(.4, .9), promote=True),
    'cut':      dict(pieces='Alpha', colours=BLUE, size=600, pace=(.4, 1), cut=True),
    'middle':   dict(pieces='Cburnett', colours=BLUE, size=600, pace=(.4, 1), middle=True),
}
UNDER = 'e4 d5 exd5 c6 dxc6 Nf6 cxb7 Nbd7 bxa8=N e5 Nf3 e4 Nd4 e3 fxe3 g6 g4 h5 gxh5 Rxh5 h4 g5 hxg5 Rh1 g6 Rh2 g7 Rh1 gxf8=R+'


class Video:
    def __init__(self, path, o, rng):
        self.o, self.rng, self.n = o, rng, 0
        self.size, self.x, self.y = o['size'], rng.uniform(30, 200), rng.uniform(20, H - o['size'] - 20)
        self.S = 100  # drawn at 100 pixels a square, then placed at the real size
        light, dark = (np.array(c, float) for c in o['colours'])
        yy, xx = np.mgrid[0:800, 0:800] // 100
        self.bare = np.where(((xx + yy) % 2 == 0)[..., None], light, dark)
        if o.get('wood'):
            grain = cv2.resize(np.random.default_rng(1).normal(0, 1, (160, 8)), (800, 800), interpolation=cv2.INTER_CUBIC)
            self.bare = np.clip(self.bare + grain[..., None] * 14, 0, 255)
        self.bare = self.bare.astype(np.uint8)
        self.flip = o.get('flip', False)
        for i in range(8):  # coordinates in the corners, like the sites do
            r, f = (i + 1, 'hgfedcba'[i]) if self.flip else (8 - i, 'abcdefgh'[i])
            cv2.putText(self.bare, str(r), (4, i * 100 + 22), 0, .6, tuple(map(float, dark if i % 2 == 0 else light)), 2, cv2.LINE_AA)
            cv2.putText(self.bare, f, (i * 100 + 84, 794), 0, .6, tuple(map(float, light if i % 2 == 0 else dark)), 2, cv2.LINE_AA)
        im = cv2.imread(glob.glob(f"{PIECES}/{o['pieces']}/*_100.png")[0], cv2.IMREAD_UNCHANGED)
        im = im.astype(np.float64)
        self.piece = {(t, c): im[:, (t - 1 + (0 if c else 6)) * 100:][:, :100] for c in (True, False) for t in range(1, 7)}
        self.page = np.full((H, W, 3), (33, 30, 38), np.uint8)
        for i in range(12): cv2.putText(self.page, f'{i}. text beside the board', (900, 60 + i * 40), 0, .7, (190, 190, 190), 1, cv2.LINE_AA)
        self.ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS),
                                    '-i', '-', '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', str(o.get('crf', 23)),
                                    '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)

    def at(self, s):
        f, r = chess.square_file(s), chess.square_rank(s)
        return (7 - f, r) if self.flip else (f, 7 - r)

    def put(self, im, piece, x, y, alpha=1.):
        """x, y in squares, from the top left"""
        x, y = int(round(x * 100)), int(round(y * 100))
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + 100, 800), min(y + 100, 800)
        if x0 >= x1 or y0 >= y1: return
        p = self.piece[piece.piece_type, piece.color][y0 - y:y1 - y, x0 - x:x1 - x]
        a = p[..., 3:] / 255 * alpha
        im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - a) + p[..., :3] * a

    def board(self, board, last=None, without=(), arrows=()):
        im = self.bare.astype(np.float64)
        for s in ([last.from_square, last.to_square] if last else []):
            x, y = self.at(s); q = im[y * 100:y * 100 + 100, x * 100:x * 100 + 100]; q[:] = q * .5 + np.array((60, 235, 245)) * .5
        for s, p in board.piece_map().items():
            if s not in without: self.put(im, p, *self.at(s))
        for a, b in arrows:
            (x, y), (u, w) = self.at(a), self.at(b); over = im.astype(np.uint8)
            cv2.arrowedLine(over, (x * 100 + 50, y * 100 + 50), (u * 100 + 50, w * 100 + 50), (30, 150, 40), 20, cv2.LINE_AA, 0, .2)
            im = im * .35 + over * .65
        return im

    def show(self, im, seconds=None):
        k = self.size / 800
        M = np.float32([[k, 0, self.x + k / 2 - .5], [0, k, self.y + k / 2 - .5]])
        small = cv2.GaussianBlur(im, (0, 0), max(.4 / k * .7, .1)) if k < .9 else im
        warped = cv2.warpAffine(np.clip(small, 0, 255).astype(np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
        frame = self.page.copy()
        x0, y0, x1, y1 = (int(round(v)) for v in (self.x, self.y, self.x + self.size, self.y + self.size))
        frame[y0:y1, x0:x1] = warped[y0:y1, x0:x1]
        data = frame.tobytes()
        for _ in range(1 if seconds is None else max(1, round(seconds * FPS))): self.ff.stdin.write(data); self.n += 1

    def slide(self, before, after, move, seconds):
        """a piece (or king and rook) moving from one square to the other"""
        old, new = before.piece_map(), after.piece_map()
        gone = [s for s in old if new.get(s) != old[s]]; came = [s for s in new if old.get(s) != new[s]]
        moving = []
        for b in came:
            a = next((s for s in gone if s not in came and old[s].color == new[b].color and (old[s] == new[b] or old[s].piece_type == 1)), None)
            if a is not None: moving.append((old[a], a, b))
        n = round(seconds * FPS)
        back = self.board(before, move, {a for _, a, _ in moving} | {b for _, _, b in moving}) if n else None
        for i in range(1, n):
            im = back.copy()
            for p, a, b in moving:
                (x, y), (u, w) = self.at(a), self.at(b); self.put(im, p, x + (u - x) * i / n, y + (w - y) * i / n)
            self.show(im)

    def drag(self, board, move):
        """held by the mouse: wanders over other squares, sometimes stopping exactly on one"""
        p, (x, y), (u, w) = board.piece_at(move.from_square), self.at(move.from_square), self.at(move.to_square)
        back = self.board(board, board.peek() if board.move_stack else None, {move.from_square})
        self.put(back, p, x, y, .3 * (self.rng.random() < .5))  # some sites leave a ghost behind
        stops = [(x, y)]
        others = [m for m in board.legal_moves if m.from_square == move.from_square and m != move and not m.promotion]
        if others and self.rng.random() < .5: stops.append(self.at(self.rng.choice(others).to_square))
        stops.append((u, w))
        for (a, b), (c, d) in zip(stops, stops[1:]):
            for i in range(1, 11): im = back.copy(); self.put(im, p, a + (c - a) * i / 10, b + (d - b) * i / 10); self.show(im)
            for _ in range(self.rng.randrange(1, 9)): self.show(im)

    def close(self): self.ff.stdin.close(); self.ff.wait()


def games(rng, o, plies):
    if o.get('promote'):
        b = chess.Board()
        for s in UNDER.split(): b.push_san(s)
        out = [list(b.move_stack)]
    else: out = []
    with open(PGN) as f:
        texts = f.read().split('\n\n[Event ')
    while len(out) < o.get('games', 1) + bool(o.get('promote')):
        t = rng.choice(texts)
        if o.get('promote') and '=Q' not in t: continue
        g = chess.pgn.read_game(__import__('io').StringIO('[Event ' * (not t.startswith('[Event')) + t))
        m = list(g.mainline_moves()) if g else []
        if len(m) >= 50: out.append(m if o.get('promote') else m[:plies])
    return out


def make(path, o, seed, plies):
    """draws the video; returns the lines that must be in the PGN, one list per game, and the FEN if any"""
    rng = random.Random(seed); v = Video(path, o, rng); truth, fen = [], None
    v.show(np.full((800, 800, 3), 60.), 1)  # something else first
    for number, moves in enumerate(games(rng, o, plies)):
        b, lines = chess.Board(), []
        if o.get('middle'):
            for m in moves[:20]: b.push(m)
            moves = moves[20:]; b = chess.Board(b.fen()); fen = b.fen()
        v.show(v.board(b), 1.5)

        def play(m, slide=o.get('slide', .2)):
            old = b.copy()
            dragged = rng.random() < o.get('drag', 0)
            if dragged: v.drag(b, m)
            b.push(m)
            if slide and not dragged: v.slide(old, b, m, slide)
            wait = rng.uniform(*o['pace']); im = v.board(b, m)
            if rng.random() < o.get('arrows', 0) and wait > .5:
                v.show(im, .3)
                im = v.board(b, m, arrows=[tuple(rng.sample(range(64), 2)) for _ in range(rng.randrange(1, 4))]); wait -= .3
            v.show(im, wait)
        for i, m in enumerate(moves):
            if o.get('cut') and 20 <= i < 36:  # a jump in the video. The rest must come as a game of its own
                b.push(m)
                if i == 35: truth.append([moves[:20]]); v.show(v.board(b, m), 4)
                continue
            if i > 10 and rng.random() < o.get('analysis', 0):  # look at something else, then come back
                back = rng.randrange(0, 5); undone = [b.pop() for _ in range(back)][::-1]
                if back: v.show(v.board(b, b.peek()), .5)
                side = 0
                for _ in range(rng.randrange(1, 6)):
                    options = [x for x in b.legal_moves if not (side == 0 and x == (undone[0] if undone else m))]
                    if not options: break
                    play(rng.choice(options)); side += 1
                lines.append(list(b.move_stack))
                for _ in range(side): b.pop()
                for x in undone: b.push(x)
                v.show(v.board(b, b.peek()), .5)
            play(m)
        lines.insert(0, list(b.move_stack)[36 if o.get('cut') else 0:]); truth.append(lines)
        v.show(v.board(b, b.peek()), .6)
        if o.get('dialog'):  # "you won", over the middle of the board
            im = v.board(b, b.peek()); im[230:570, 200:600] = (60, 60, 65); v.show(im, 1.5)
    v.close()
    return truth, fen, (v.x, v.y, v.size), v.n / FPS


def every_line(game):
    out, todo = [], [game]
    while todo:
        n = todo.pop(); todo += n.variations
        if not n.variations: out.append(list(n.board().move_stack))
    return out


def run(case, folder, seed, plies, pgn, pieces):
    global PGN, PIECES
    PGN, PIECES = pgn, pieces
    path = f'{folder}/{case}-{seed}.mp4'
    for f in glob.glob(glob.escape(path[:-4]) + '*.pgn') + [path[:-4] + '.box.json']:
        if os.path.exists(f): os.remove(f)
    about, made = path[:-4] + '.truth', repr((CASES[case], seed, plies, pgn, os.path.getmtime(__file__)))
    if os.path.exists(about) and (old := pickle.load(open(about, 'rb')))[0] == made: truth, fen, (x, y, s), long = old[1]
    else:  # drawing takes much longer than converting, so a video is only drawn again if this file changed
        truth, fen, (x, y, s), long = drawn = make(path, CASES[case], seed, plies)
        pickle.dump((made, drawn), open(about, 'wb'))
    r = random.Random(seed); off = lambda: r.uniform(-.03, .03) * s  # nobody drags exactly
    t = time.time()
    p = subprocess.run([sys.executable, '-I', f'{BASE}/tools/screen_to_pgn.py', path, '--box', f'{x + off()},{y + off()},{s + off()}']
                       + (['--fen', fen] if fen else []), capture_output=True, text=True)
    took = time.time() - t
    open(path[:-4] + '.log', 'w').write(p.stdout + p.stderr)
    found = []
    if os.path.exists(path[:-4] + '.pgn'):
        with open(path[:-4] + '.pgn') as f:
            while g := chess.pgn.read_game(f): found.append(g)
    ok, words = len(found) == len(truth), []
    if not ok: words.append(f'{len(found)} games instead of {len(truth)}')
    for g, lines in zip(found, truth):
        got, want = list(g.mainline_moves()), lines[0]
        same = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        if got != want: ok = False; words.append(f'main line differs after {same} of {len(want)} half-moves (has {len(got)})')
        all_lines = every_line(g)
        has = lambda line: any(l[:len(line)] == line for l in all_lines)
        missing, extra = sum(not has(l) for l in lines), sum(not any(l == w[:len(l)] for w in lines) for l in all_lines)
        if missing or extra: ok = False; words.append(f'variations: {missing} missing, {extra} invented, of {len(lines) - 1}')
    doubts = len(re.findall(r'\{ *check', open(path[:-4] + '.pgn').read())) if found else 0
    if not found: words.append((p.stdout + p.stderr).strip().splitlines()[-1][-150:])
    return f"{'ok   ' if ok else 'WRONG'} {case:9} {sum(len(l[0]) for l in truth):4} half-moves, video {long:4.0f} s, converted in {took:4.1f} s, {doubts} marked  {'; '.join(words)}", ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder'); ap.add_argument('cases', nargs='*'); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--plies', type=int, default=90); ap.add_argument('--jobs', type=int, default=10)
    ap.add_argument('--pgn', default=f'{BASE}/lichess_blitz.pgn'); ap.add_argument('--pieces', default=f'{BASE}/scid_linux/scid/img/pieces')
    a = ap.parse_args()
    for p in (a.pgn, a.pieces):
        if not os.path.exists(p): sys.exit(f"{p} doesn't exist: see --pgn and --pieces at the top of this file")
    cv2.setNumThreads(1); os.makedirs(a.folder, exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        jobs = [pool.submit(run, c, a.folder, a.seed, a.plies, a.pgn, a.pieces) for c in a.cases or CASES]
        good = 0
        for j in concurrent.futures.as_completed(jobs): text, ok = j.result(); good += ok; print(text, flush=True)
    print(f'{good} of {len(jobs)} right')
    sys.exit(good < len(jobs))


if __name__ == '__main__': main()
