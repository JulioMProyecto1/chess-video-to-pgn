"""Test video_to_pgn.py on made-up videos of games from a PGN file, where every move is known.

Usage: .venv/bin/python -I tools/video_to_pgn_test.py <folder> [angle ...] --pgn games.pgn [--games N] [--fast] [--dull]
  --pgn: a file with at least 60 games of more than 50 half-moves, for example your own from Lichess.
  angle: camera height in degrees (90 = straight above). --fast: replies often come before the
  first hand has left. --dull: dark pieces nearly the colour of the dark squares.
The drawn pieces, hands, shadows and noise are cruder than real life: passing here means the
method works, not that every real video will.
"""
import argparse, importlib.util, json, math, multiprocessing, os, random, subprocess, sys, time
import chess, chess.pgn, cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, FPS = 1280, 720, 15
# (height fraction, radius); on purpose not the same as in video_to_pgn.py
LATHE = {1: (.8, [(0, .29), (.12, .28), (.2, .18), (.6, .1), (.65, .17), (.85, .16), (1, .03)]),
         2: (1.0, [(0, .33), (.15, .3), (.3, .2), (.7, .17), (.9, .2), (1, .12)]),
         3: (1.3, [(0, .32), (.1, .3), (.25, .16), (.6, .1), (.75, .17), (.95, .06), (1, .04)]),
         4: (.9, [(0, .33), (.1, .32), (.2, .23), (.7, .2), (.75, .25), (1, .25)]),
         5: (1.6, [(0, .37), (.1, .34), (.2, .2), (.7, .12), (.9, .23), (.95, .2), (1, .05)]),
         6: (1.8, [(0, .37), (.1, .35), (.2, .21), (.7, .13), (.85, .22), (.9, .08), (1, .07)])}


class Scene:
    def __init__(self, angle, rng, dull):
        self.rng, self.side = rng, rng.choice([-90, 0, 180, 90]) + rng.uniform(-20, 20)
        f, dist = 1.0 * W, 17
        a, b = math.radians(angle), math.radians(self.side)
        eye = np.array([4 + dist * math.cos(a) * math.sin(b), 4 - dist * math.cos(a) * math.cos(b), dist * math.sin(a)])
        z = np.array([4, 4, .3]) - eye; z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
        self.R, self.eye = np.array([x, np.cross(z, x), z]), eye
        self.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        self.light, self.dark = np.array([165, 205, 225.]), np.array([60, 95, 135.])
        self.white, self.black = np.array([185, 220, 235.]), np.array([38, 48, 62.])
        if dull: self.black, self.white = np.array([45, 70, 100.]), np.array([160, 200, 222.])
        self.table = cv2.resize(np.random.default_rng(1).normal(90, 12, (9, 16, 3)), (W, H), interpolation=cv2.INTER_CUBIC)
        self.cache = {}

    def p(self, pts):
        q = (self.K @ self.R @ (np.atleast_2d(np.float64(pts)) - self.eye).T).T
        return q[:, :2] / q[:, 2:]

    def poly(self, im, pts, colour, soft=1.):
        q = np.int32(np.round(self.p(pts) * 8))
        if soft < 1:
            m = np.zeros(im.shape[:2], np.uint8); cv2.fillConvexPoly(m, q, 1, cv2.LINE_AA, 3)
            im[m > 0] *= soft
        else: cv2.fillConvexPoly(im, q, tuple(map(float, colour)), cv2.LINE_AA, 3)

    def piece(self, im, x, y, kind, white, lift=0.):
        height, outline = LATHE[kind]
        base = self.white if white else self.black
        turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        zs = np.linspace(0, 1, 40); rad = np.interp(zs, *zip(*outline))
        for z, r in zip(zs, rad):
            flat = .45 if kind == 2 and z > .3 else 1  # knights are thin and look sideways
            ring = np.c_[x + r * np.cos(turn) * (1.25 if flat < 1 else 1), y + r * flat * np.sin(turn), np.full(24, lift + z * height)]
            self.poly(im, ring, base * (.62 + .45 * z))
            shine = ring.copy(); shine[:, 0] = x + (shine[:, 0] - x) * .35 - r * .3; shine[:, 1] = y + (shine[:, 1] - y) * .5
            self.poly(im, shine, np.minimum(base * (.8 + .5 * z) + 8, 255))

    def draw(self, board):
        key = board.board_fen()
        if key in self.cache: return self.cache[key]
        im = self.table.astype(np.float32)
        self.poly(im, [[-.6, -.6, 0], [8.6, -.6, 0], [8.6, 8.6, 0], [-.6, 8.6, 0]], (40, 60, 85))
        for s in chess.SQUARES:
            f, r = chess.square_file(s), chess.square_rank(s)
            c = (self.light if (f + r) % 2 else self.dark) * (1 + .05 * math.sin(s * 7.3))
            self.poly(im, [[f, r, 0], [f + 1, r, 0], [f + 1, r + 1, 0], [f, r + 1, 0]], c)
        items = []
        for s, pc in board.piece_map().items():
            j = random.Random(s * 131 + pc.piece_type * 7 + pc.color)  # nobody centres pieces perfectly
            items.append((chess.square_file(s) + .5 + j.uniform(-.11, .11), chess.square_rank(s) + .5 + j.uniform(-.11, .11), pc))
        items.sort(key=lambda i: -math.hypot(i[0] - self.eye[0], i[1] - self.eye[1]))
        for x, y, pc in items:  # shadows
            h = LATHE[pc.piece_type][0]
            self.poly(im, [[x - .25, y - .1, 0], [x + .2, y - .25, 0], [x + .5 * h + .1, y + .3 * h - .1, 0], [x + .5 * h - .1, y + .3 * h + .15, 0]], None, .78)
        for x, y, pc in items: self.piece(im, x, y, pc.piece_type, pc.color)
        if len(self.cache) > 8: self.cache.clear()
        self.cache[key] = im = np.clip(im, 0, 255).astype(np.uint8)
        return im

    def arm(self, im, white, x, y, z, held=None):
        """a forearm and hand reaching from the player's edge to (x, y)"""
        if held: self.piece(im, x, y, held.piece_type, held.color, z)
        away = -3.5 if white else 11.5
        a, b = self.p([[x * .6 + 2.2, away, 1.6], [x, y + (-.35 if white else .35), z + 1.5]])
        size = self.K[0, 0] / 17
        a, b = a.astype(int).tolist(), b.astype(int).tolist()
        cv2.line(im, a, b, (118, 150, 205), int(size * .95), cv2.LINE_AA)
        cv2.circle(im, b, int(size * .62), (125, 158, 215), -1, cv2.LINE_AA)

    def corners(self, noise):
        return ' '.join(f'{x + self.rng.gauss(0, noise):.1f},{y + self.rng.gauss(0, noise):.1f}'
                        for x, y in self.p([[0, 0, 0], [8, 0, 0], [8, 8, 0], [0, 8, 0]]))


def film(path, moves, scene, rng, fast, reset):
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    noise = [cv2.merge([x, x, x]) for x in np.random.default_rng(2).normal(0, 4, (12, H, W)).astype(np.int16)]
    n = 0
    def shot(im):
        nonlocal n
        light = 1 + .05 * math.sin(n / 400)  # a cloud passes
        out.write(cv2.add(cv2.convertScaleAbs(im, alpha=light), noise[rng.randrange(12)], dtype=cv2.CV_8U)); n += 1
    b = chess.Board()
    for _ in range(FPS): shot(scene.draw(b))
    for move in moves:
        white, pc = b.turn, b.piece_at(move.from_square)
        think = rng.uniform(.0, .5) if fast else rng.uniform(.5, 2.5)
        for _ in range(int(think * FPS)): shot(scene.draw(b))
        lifted = b.copy(stack=False); lifted.remove_piece_at(move.from_square)
        after = b.copy(stack=False); after.push(move)
        a = np.array([chess.square_file(move.from_square), chess.square_rank(move.from_square)]) + .5
        z = np.array([chess.square_file(move.to_square), chess.square_rank(move.to_square)]) + .5
        home = np.array([4, -2.5 if white else 10.5])
        k = 3 if fast else 5
        for i in range(k):
            im = scene.draw(b).copy(); scene.arm(im, white, *(home + (a - home) * i / k), .8); shot(im)
        for i in range(k + 1):
            im = scene.draw(lifted).copy(); scene.arm(im, white, *(a + (z - a) * i / k), .5, pc); shot(im)
        for _ in range(rng.choice([0, 0, 6]) if not fast else 0):  # sometimes the hand rests on the piece
            im = scene.draw(after).copy(); scene.arm(im, white, *z, .3); shot(im)
        for i in range(k):
            im = scene.draw(after).copy(); scene.arm(im, white, *(z + (home - z) * i / k), .8); shot(im)
        b = after
    for _ in range(2 * FPS): shot(scene.draw(b))
    if reset:  # kings to the centre, then every piece goes home, one at a time
        goal, order = chess.Board(), []
        for king, to in ((b.king(True), chess.E4), (b.king(False), chess.D5)): order.append((king, to))
        for s, to in order:
            pc = b.remove_piece_at(s); b.set_piece_at(to, pc)
            for _ in range(FPS): shot(scene.draw(b))
        todo = list(chess.SQUARES); rng.shuffle(todo)
        for s in todo:
            if b.piece_at(s) == goal.piece_at(s): continue
            b.set_piece_at(s, goal.piece_at(s))
            for i in range(3):
                im = scene.draw(b).copy(); scene.arm(im, rng.random() < .5, chess.square_file(s) + .5, chess.square_rank(s) + .5, .4); shot(im)
            for _ in range(rng.choice([0, 6, 12])): shot(scene.draw(b))
        for _ in range(2 * FPS): shot(scene.draw(b))
    out.release()


def one(job):
    """film a game (once: it is kept in the folder), read it back and compare"""
    a, angle, g, moves = job
    cv2.setNumThreads(1)
    rng = random.Random(a.seed * 1000 + angle * 10 + g)
    stem = f"{a.folder}/a{angle}_s{a.seed}_g{g}_p{a.plies}_n{a.noise:g}{'_fast' * a.fast}{'_dull' * a.dull}{'_reset' * a.reset}{'_phone' * a.phone}"
    if not os.path.exists(stem + '.truth.json'):
        scene = Scene(angle, rng, a.dull)
        film(stem + '.mp4', moves, scene, rng, a.fast, a.reset)
        if a.phone:
            os.rename(stem + '.mp4', stem + '_even.mp4')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', stem + '_even.mp4', '-vf', "select='lt(t,20)+not(mod(n,3))'",
                            '-fps_mode', 'vfr', stem + '.mp4'], check=True)
        json.dump(dict(moves=[m.uci() for m in moves], corners=scene.corners(a.noise)), open(stem + '.truth.json', 'w'))
    truth = json.load(open(stem + '.truth.json')); moves = [chess.Move.from_uci(m) for m in truth['moves']]
    if os.path.exists(stem + '.pgn'): os.remove(stem + '.pgn')
    began = time.time()
    run = subprocess.run([sys.executable, '-I', f'{BASE}/tools/video_to_pgn.py', stem + '.mp4', '--corners',
                          truth['corners']], capture_output=True, text=True)
    open(stem + '.log', 'w').write(run.stdout + run.stderr)
    name = f'{os.path.basename(stem):32}'
    if a.phone:  # do the times we print lead to the right pictures?
        spec = importlib.util.spec_from_file_location('v', f'{BASE}/tools/video_to_pgn.py')
        v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
        frames = list(v.read(stem + '.mp4', 40, 44))[::8]
        off = max(cv2.absdiff(f, v.frame_at(stem + '.mp4', t)).mean() for t, f in frames)
        name += 'times ok, ' if off < 1 and abs(frames[0][0] - 40) < .3 else f'TIMES WRONG ({off:.1f}), '
    if run.returncode: return name + 'FAILED ' + run.stderr[-300:]
    nodes = list(chess.pgn.read_game(open(stem + '.pgn')).mainline())
    got = [x.move for x in nodes]
    same = next((i for i, (x, y) in enumerate(zip(got, moves)) if x != y), min(len(got), len(moves)))
    wrong = [i for i, (x, y) in enumerate(zip(got, moves)) if x != y]
    warned = same == len(moves) == len(got) or 'WARNING' in run.stdout or any(x.comments for x in nodes[max(same - 4, 0):same + 1])
    return (f"{name}{len(moves)} real moves, {len(got)} found, first {same} right, {len(wrong)} wrong, "
            f"{sum(bool(x.comments) for x in nodes)} marked doubtful{'' if warned else ', FIRST MISTAKE NOT MARKED'}"
            f"  [{time.time() - began:.0f} s]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder'); ap.add_argument('angles', nargs='*', type=int)
    ap.add_argument('--pgn', required=True)
    ap.add_argument('--games', type=int, default=2); ap.add_argument('--plies', type=int, default=60)
    ap.add_argument('--fast', action='store_true'); ap.add_argument('--dull', action='store_true')
    ap.add_argument('--reset', action='store_true', help='afterwards the pieces are put back, one by one')
    ap.add_argument('--phone', action='store_true', help='frame rate drops halfway, as phones do')
    ap.add_argument('--noise', type=float, default=2.5, help='how badly the corners are clicked, in pixels')
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.folder, exist_ok=True)
    games, f = [], open(a.pgn)
    while len(games) < 60:
        g = chess.pgn.read_game(f)
        if g is None: sys.exit(f'{a.pgn} has only {len(games)} games of more than 50 half-moves: I need 60')
        g = list(g.mainline_moves())
        if len(g) > 50 and not any(m.promotion not in (None, chess.QUEEN) for m in g): games.append(g)
    jobs = [(a, angle, g, random.Random(a.seed * 77 + angle * 10 + g).choice(games)[:a.plies])
            for angle in a.angles or [60, 45, 35] for g in range(a.games)]
    with multiprocessing.Pool(min(a.jobs, len(jobs))) as pool:
        for result in pool.imap_unordered(one, jobs): print(result, flush=True)


if __name__ == '__main__':
    main()
