"""Turn a video of a real chess game into a PGN. Runs offline, on this machine only.

Usage: .venv/bin/python -I tools/video_to_pgn.py game.mp4 [options]
  The first time, click the four corners of the playing area (not the wooden rim) in the
  order a1, h1, h8, a8. They are saved in game.corners.json (delete it to click again).
Options: --start 12.5     second where the starting position is ready (default 0)
         --end 600        second to stop at
         --corners "x,y x,y x,y x,y"   a1 h1 h8 a8 in pixels, instead of clicking
         --fen "<FEN>"    if the game doesn't begin from the normal position
         --doubt 0.9      moves below this confidence are marked and get a picture
         --cores 4        use more of the processor (default 1); the result is the same
Writes game.pgn (or game-2.pgn... it never overwrites one), plus game_check/ with:
  setup.jpg   the outlines should sit on the pieces; if not, click the corners again
  end.jpg     the final position drawn over the last picture. Always look at it: if every letter
              is on the right piece, the game was almost certainly followed correctly
  a before/after picture of every doubtful move

Needs: a camera that doesn't move or zoom between --start and --end, the whole board visible, and
the start position on the board at --start.
How it works: the corners tell where the camera is, so for any position we can predict which
pixels show a white piece, a black piece or a bare square, including pieces hiding others. Three
times a second we compare the legal moves with the parts of the picture that hold still (so hands
don't matter much), keep the best versions of the game, and let later pictures decide between
them. Promotions are assumed to be queens.
"""
import argparse, collections, json, math, multiprocessing, os, re, signal, sys
import chess, chess.pgn, cv2
import numpy as np

SAMPLE_FPS = 10      # frames looked at per second
WIDTH = 260          # working width in pixels of the board area
STILL = 0.004        # the board is still if less than this part of it changed
GLIMPSE = 3          # samples in a row where a pixel must not change to be trusted
FILL = 27            # gaps in a moving area up to this many pixels wide belong to it: a plain sleeve
                     # looks still in the middle
BEAM = 60            # versions of the game kept alive
PATIENT = 4          # ...plus this many for each recent moment of last moving
SHUFFLE = 8          # moves that only undo each other within this many glimpses didn't happen
MAX_PLIES = 4        # most moves that can happen between two glimpses
STAYS = -15.0        # removing a piece costs more than this: we can see it's still there
WEIGHT = 0.02        # neighbouring pixels repeat each other, so each counts for less
PLY_COST = 8.0       # an extra move must explain at least this much. At 5, invented moves crowded out the
                     # true one when a capture took two steps (piece off first, then the capturer lands)
LOST, FOR = 6.0, 8   # contradiction() above 6 for 8 glimpses in a row: the game is over, or we got lost
# height and (height fraction, radius) outline of each piece, in squares
SHAPES = {chess.PAWN: (.85, [(0, .27), (.2, .22), (.5, .12), (.8, .16), (1, .08)]),
          chess.ROOK: (.95, [(0, .31), (.2, .25), (.6, .19), (1, .21)]),
          chess.KNIGHT: (1.05, [(0, .31), (.2, .25), (.6, .24), (.9, .2), (1, .1)]),
          chess.BISHOP: (1.2, [(0, .31), (.2, .24), (.5, .13), (.8, .17), (1, .05)]),
          chess.QUEEN: (1.45, [(0, .34), (.2, .26), (.5, .15), (.9, .21), (1, .1)]),
          chess.KING: (1.65, [(0, .34), (.2, .27), (.5, .17), (.85, .21), (1, .06)])}
OUT, LIGHT, DARK, WHITE, BLACK = range(5)


# ---------- 1. Where is the camera? ----------
class View:
    """Camera position from the four corners, and which pixels each piece would cover."""

    def __init__(self, corners, size):
        w, h = size
        world = np.float32([[0, 0, 0], [8, 0, 0], [8, 8, 0], [0, 8, 0]])
        corners = np.float32(corners)
        best = None
        for f in np.geomspace(.5, 4, 60) * max(w, h):  # the zoom is unknown: try them all
            K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
            _, rs, ts, errs = cv2.solvePnPGeneric(world, corners, K, None, flags=cv2.SOLVEPNP_IPPE)
            for r, t, e in zip(rs, ts, errs):
                eye = -cv2.Rodrigues(r)[0].T @ t
                cost = float(e[0]) + .3 * abs(math.log(f / max(w, h)))  # when unsure, a normal zoom
                if eye[2] > 0 and (best is None or cost < best[0]):
                    best = (cost, K, r, t, eye.ravel())
        if best is None:
            sys.exit('These corners make no sense. Click a1, h1, h8, a8, in that order.')
        _, self.K, self.r, self.t, self.eye = best
        self.angle = math.degrees(math.atan2(self.eye[2], np.hypot(*(self.eye[:2] - 4))))
        box = np.array([[x, y, z] for x in (0, 8) for y in (0, 8) for z in (0, 1.7)], float)
        p = self.project(box)
        x0, y0 = np.maximum(p.min(0) - 4, 0); x1, y1 = np.minimum(p.max(0) + 4, (w, h))
        self.roi = [int(v) for v in (x0, y0, x1, y1)]
        self.scale = WIDTH / (self.roi[2] - self.roi[0])
        self.shape = (int((self.roi[3] - self.roi[1]) * self.scale), WIDTH)
        # nearest squares are painted last, so they hide the ones behind
        near = [np.hypot(chess.square_file(s) + .5 - self.eye[0], chess.square_rank(s) + .5 - self.eye[1])
                for s in chess.SQUARES]
        self.order = sorted(chess.SQUARES, key=lambda s: -near[s])
        self.floor = np.zeros(self.shape, np.int16)
        self.kind = np.zeros(65 + 64 * 16, np.int8)  # what each id looks like
        for s in chess.SQUARES:
            f, r = chess.square_file(s), chess.square_rank(s)
            quad = self.small([[f, r, 0], [f + 1, r, 0], [f + 1, r + 1, 0], [f, r + 1, 0]])
            cv2.fillConvexPoly(self.floor, quad, s + 1)
            self.kind[s + 1] = LIGHT if (f + r) % 2 else DARK
            for c in (0, 1):
                self.kind[65 + s * 16 + c * 8:65 + s * 16 + c * 8 + 8] = WHITE if c else BLACK
        self.board = self.floor.ravel() > 0
        self.set_height(1)

    def project(self, pts):
        return cv2.projectPoints(np.float64(pts), self.r, self.t, self.K, None)[0].reshape(-1, 2)

    def small(self, pts):
        return np.int32(np.round((self.project(pts) - self.roi[:2]) * self.scale))

    def set_height(self, k):
        """Piece sets differ in height: k scales them all."""
        turn = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        self.height, self.masks, self.cache = k, {}, {}
        for s in chess.SQUARES:
            x, y = chess.square_file(s) + .5, chess.square_rank(s) + .5
            for piece, (height, outline) in SHAPES.items():
                mask = np.zeros(self.shape, np.uint8)
                rings = [self.small(np.c_[x + rad * np.cos(turn), y + rad * np.sin(turn),
                                          np.full(14, z * height * k)]) for z, rad in outline]
                for a, b in zip(rings, rings[1:]):
                    cv2.fillConvexPoly(mask, cv2.convexHull(np.r_[a, b]), 1)
                self.masks[s, piece] = np.flatnonzero(mask)
        self.reach = [(min(self.masks[s, p][0] for p in SHAPES if len(self.masks[s, p])),
                       max(self.masks[s, p][-1] for p in SHAPES if len(self.masks[s, p])) + 1) for s in chess.SQUARES]

    def ids(self, board):
        """For every pixel, which piece or square we should see there."""
        key = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
               board.occupied_co[True])  # much faster than board_fen()
        if key not in self.cache:
            if len(self.cache) > 4000: self.cache.clear()
            out = self.floor.ravel().copy()
            pieces = board.piece_map()
            for s in self.order:
                if s in pieces:
                    p = pieces[s]
                    out[self.masks[s, p.piece_type]] = 65 + s * 16 + p.color * 8 + p.piece_type
            self.cache[key] = out
        return self.cache[key]

    def crop(self, frame):
        x0, y0, x1, y1 = self.roi
        im = cv2.resize(frame[y0:y1, x0:x1], self.shape[::-1], interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(im, cv2.COLOR_BGR2LAB)


# ---------- 2. What can we see? ----------
def read(path, start, end):
    """(second, frame) about SAMPLE_FPS times per second"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): sys.exit(f"Can't open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n, due = 0, start
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000  # phones don't film at a steady rate: use the real time
        if t <= 0: t = n / fps
        n += 1
        if end and t > end: break
        if t + 1e-6 < due: continue
        due = max(due + 1 / SAMPLE_FPS, t - 1 / SAMPLE_FPS)
        ok, frame = cap.retrieve()
        if ok: yield t, frame


def glimpses(frames, view, early=()):
    """(first second, last second, picture without noise, which pixels to trust). In blitz a hand is
    nearly always over the board, so don't wait for it to leave: use the parts that hold still.
    early: also report a pause that is still going on, after this many samples (for live games)."""
    def finish():
        soft = np.array([cv2.GaussianBlur(im, (3, 3), 0) for im in run[-15:]]).astype(np.int16)
        moving = ((soft.max(0) - soft.min(0)).max(2) > 18).astype(np.uint8)
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        moving = cv2.morphologyEx(moving, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (FILL, FILL)))
        moving = cv2.dilate(moving, np.ones((7, 7), np.uint8))
        return began, ended, np.median(run, 0).astype(np.float32), moving.ravel() == 0
    run, last, began, ended, calm, n = [], None, 0, 0, True, 0
    for t, frame in frames:
        im = view.crop(frame)
        soft = cv2.GaussianBlur(im, (3, 3), 0).reshape(-1, 3)[view.board].astype(np.int16)
        still = last is None or (np.abs(soft - last).max(1) > 14).mean() <= STILL
        last = soft
        if run and len(run) >= GLIMPSE and not (still and calm):
            yield finish()
            run, calm = [], True
        if not run: began, calm, n = t, True, 0
        elif not still: calm = False
        run.append(im); ended = t; n += 1
        if n in early and calm: yield finish()
        if len(run) > 15: run = run[::2]  # long thinks: thin out, keep it cheap
    if len(run) >= GLIMPSE: yield finish()


# ---------- 3. How well does a position explain a picture? ----------
class Colours:
    """What light squares, dark squares, white and black pieces look like in this video. Learned once,
    from the start position: updating it during the game would also learn from our mistakes."""

    def __init__(self, picture, kinds):
        self.hist = self.count(picture, kinds)  # chance of each colour, per kind

    @staticmethod
    def bins(picture):
        b = np.clip(picture.reshape(-1, 3), 0, 255).astype(int) // [12, 8, 8]
        return b[:, 0] * 1024 + b[:, 1] * 32 + b[:, 2]

    def count(self, picture, kinds):
        out = []
        for k in range(5):
            h = np.bincount(self.bins(picture)[kinds == k], minlength=22 * 1024).astype(np.float32)
            h = h.reshape(22, 32, 32)
            for axis in range(3):  # blur, so similar colours count too
                h = (np.roll(h, 1, axis) + 2 * h + np.roll(h, -1, axis)) / 4
            out.append(h.ravel() / max(h.sum(), 1))
        return np.array(out)

    def tables(self, picture, before, sure):
        """log chance of each pixel, per kind: (if it changed, if it's the same thing as before)"""
        p, old = self.hist[:, self.bins(picture)], self.hist[:, self.bins(before)]
        d = ((picture - before).reshape(-1, 3) ** 2).sum(1)
        same = np.minimum(1, 3 * np.exp(-d / (2 * 5 ** 2)))
        # "Nothing changed here" only counts for what the earlier picture already looked like.
        # Otherwise a move missed once (a hand was in the way) could never be noticed later.
        trust = .6 * old / (old.sum(0) + 1e-4)
        floor = 5e-5  # colours never seen before, such as hands, say nothing for or against
        changed, unchanged = np.log(.95 * p + floor), np.log(.95 * (trust * same + (1 - trust) * p) + floor)
        changed[:, ~sure] = unchanged[:, ~sure] = 0  # something moves there: no opinion
        return changed, unchanged


def fit_height(view, picture, board):
    """The piece height that best separates the colours in the starting position."""
    def quality(k):
        view.set_height(k)
        kinds = view.kind[view.ids(board)]
        p = Colours(picture, kinds).hist[kinds, Colours.bins(picture)]
        return np.log(p + 1e-5).mean()
    view.set_height(max(np.arange(.7, 1.36, .05), key=quality))


# ---------- 4. Follow the game ----------
Line = collections.namedtuple('Line', 'score moves board when')  # when: the glimpse of each move


def begin(view, picture, board):
    """learn the colours from the start position, or stop if this isn't one"""
    fit_height(view, picture, board)
    kinds = view.kind[view.ids(board)]
    white, black = (np.median(picture.reshape(-1, 3)[kinds == k, 0]) for k in (WHITE, BLACK))
    if white <= black:
        sys.exit('White pieces look darker than black ones. Were the corners a1, h1, h8, a8, in that '
                 'order? Is the start position ready at --start?')
    colours = Colours(picture, kinds)
    fit = float((colours.hist[1:, colours.bins(picture)].argmax(0) + 1 == kinds)[view.board].mean())
    return colours, fit


def contradiction(view, say, board):
    """How much better the picture fits after adding or removing just one piece. Small while we have
    the right position; large, and staying large, once we are lost or the game is over."""
    ids, worst = view.ids(board), (0., None)
    for s in chess.SQUARES:
        options = [None] if board.piece_at(s) else [chess.Piece(chess.PAWN, c) for c in (True, False)]
        for piece in options:
            b = board.copy(stack=False); b.set_piece_at(s, piece)
            new = view.ids(b); at = np.flatnonzero(ids != new)
            gain = WEIGHT * float((say[view.kind[new[at]], at] - say[view.kind[ids[at]], at]).sum())
            if gain > worst[0]: worst = gain, s
    return worst


def replies(view, changed, same, board, base, stay, touched):
    """[(score, move, squares changed since base)] for the moves that can follow board. base: the position
    at the last glimpse, before any of the moves we are trying now."""
    ids, out, gone = view.ids(base), [], {}

    def explain(new, squares):  # score of a new position, compared with nothing having moved
        # only the part of the picture that these squares can change: they must include those of every
        # move since base, not just the last one
        lo, hi = min(view.reach[s][0] for s in squares), max(view.reach[s][1] for s in squares)
        at = np.flatnonzero(ids[lo:hi] != new[lo:hi]) + lo
        return WEIGHT * float((changed[view.kind[new[at]], at] - same[view.kind[ids[at]], at]).sum())

    for move in board.legal_moves:
        if move.promotion not in (None, chess.QUEEN): continue
        if move.from_square not in gone:  # only pieces that may have left their square can have moved
            b = board.copy(stack=False); b.remove_piece_at(move.from_square)
            gone[move.from_square] = explain(view.ids(b), (*touched, move.from_square)) > STAYS
        if not gone[move.from_square]: continue
        b = board.copy(stack=False); b.push(move)
        squares = [*touched, move.from_square, move.to_square]
        if board.is_castling(move):  # the rook moves too: any square of that rank
            squares += [s for s in chess.SQUARES if chess.square_rank(s) == chess.square_rank(move.to_square)]
        elif board.is_en_passant(move):
            squares.append(chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square)))
        out.append((stay + explain(view.ids(b), squares) - PLY_COST, move, squares))
    return out


class Workers:
    """Runs replies() on several processor cores, with exactly the same results. Create it before
    starting any thread (it forks)."""

    def __init__(self, n):
        fork = multiprocessing.get_context('fork')
        self.pipes = []
        for _ in range(n):
            ours, theirs = fork.Pipe()
            fork.Process(target=self.work, args=(theirs, [*self.pipes, ours]), daemon=True).start()
            theirs.close(); self.pipes.append(ours)

    @staticmethod
    def work(pipe, others):
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the main program
        for p in others: p.close()  # so that we notice when the main program is gone
        view = changed = same = None
        try:
            while True:
                kind, *data = pipe.recv()
                if kind == 'view': view = View.__new__(View); view.__dict__.update(data[0], cache={})
                elif kind == 'look': changed, same = data
                else: pipe.send([replies(view, changed, same, *x) for x in data[0]])
        except EOFError: pass

    def everyone(self, *message):
        for p in self.pipes: p.send(message)

    def use(self, view):
        self.everyone('view', {k: x for k, x in vars(view).items() if k != 'cache'})

    def look(self, changed, same): self.everyone('look', changed, same)

    def replies(self, level):
        n = len(self.pipes)
        for i, p in enumerate(self.pipes): p.send(('try', level[i::n]))
        out = [None] * len(level)
        for i, p in enumerate(self.pipes): out[i::n] = p.recv()
        return out


def follow(first, moments, view, colours, start_board, tell=None, workers=None):
    """tell: called with the history after every glimpse (for live games)"""
    if workers: workers.use(view)
    began, ended, before, _ = first
    beam = [Line(0., (), start_board, ())]
    history = [dict(t=(began, ended), lines=beam, twins=[], wrong=(0., None))]
    for began, ended, picture, sure in moments:
        if sure.mean() < .3: continue
        picture = picture - np.median((picture - before).reshape(-1, 3)[sure], 0)  # clouds, auto-exposure
        changed, same = colours.tables(picture, before, sure)
        pixels = np.arange(changed.shape[1])
        if workers: workers.look(changed, same)

        level, seen = [], []
        for line in beam:
            ids = view.ids(line.board)
            stay = line.score + WEIGHT * float(same[view.kind[ids], pixels].sum())
            level.append((line._replace(score=stay), line.board, stay, ()))
        seen += [x[0] for x in level]
        for _ in range(MAX_PLIES):
            ask = [(line.board, *rest) for line, *rest in level]
            found = (workers.replies(ask) if workers and len(ask) > 3 else
                     [replies(view, changed, same, *x) for x in ask])
            scored = [(score, move, squares, x) for x, some in zip(level, found) for score, move, squares in some]
            if not scored: break
            scored.sort(key=lambda x: -x[0])
            level = []
            for score, move, squares, (line, base, stay, _) in scored[:200]:
                b = line.board.copy(stack=False); b.push(move)
                level.append((Line(score, line.moves + (move,), b, line.when + (len(history),)), base, stay - PLY_COST, squares))
            seen += [x[0] for x in level]
            best = max(l.score for l in seen)
            if level[0][0].score < best - 25: break
            level = level[:20]
        seen.sort(key=lambda l: -l.score)
        # the same position reached by another move order looks identical: keep one, remember both
        beam, positions, twins, patient = [], {}, [], collections.Counter()
        for l in seen:
            b = l.board
            key = (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings, b.occupied_co[True], b.turn,
                   b.clean_castling_rights(), b.ep_square if b.has_legal_en_passant() else None)
            if key in positions:
                k = positions[key]
                i = next((i for i, (x, y) in enumerate(zip(k.moves, l.moves)) if x != y), len(l.moves))
                if len(l.moves) < len(k.moves) and k.when[i] > len(history) - SHUFFLE:
                    # moved there and back while a hand was in the way: more likely, nothing happened
                    seen[seen.index(k)] = beam[beam.index(k)] = positions[key] = l._replace(score=k.score)
                else: twins.append((k, l))
                continue
            if l.score < seen[0].score - 60: break
            # A hand can look like pieces for a moment, and then hundreds of invented games beat the
            # true one. So always keep the best few that didn't believe the last glimpses.
            moved = l.when[-1] if l.when else 0
            if len(beam) < BEAM or (patient[moved] < PATIENT and moved > len(history) - 40):
                positions[key] = l; beam.append(l); patient[moved] += 1
        history.append(dict(t=(began, ended), lines=seen[:400], twins=twins,
                            wrong=contradiction(view, changed, beam[0].board)))
        if tell: tell(history)
        # After the game people shake hands and reset the pieces: legal moves can't explain that for
        # long. Forget it all, because it must not change the game itself either.
        if len(history) > FOR and all(h['wrong'][0] >= LOST for h in history[-FOR:]): return history[:-FOR]
        before = np.where(sure.reshape(view.shape)[..., None], picture, before)  # what we last saw, everywhere
    while len(history) > 1 and history[-1]['wrong'][0] >= LOST and len(history[-1]['lines'][0].moves) \
            > len(history[-2]['lines'][0].moves): history.pop()  # the video ends in the middle of something
    return history


def confidence(line, history):
    """Per move: how sure, the best alternative, and the pause where it was seen."""
    moves, out = line.moves, [dict(alts={}, seen=None) for _ in line.moves]
    for h in history:
        # score of the winning game at this moment
        ours = [l for l in h['lines'] if l.moves == moves[:len(l.moves)]]
        if not ours: continue
        best = max(ours, key=lambda l: l.score)
        for i in range(len(best.moves)):
            if out[i]['seen'] is None: out[i]['seen'] = h
        for l in h['lines']:
            i = next((i for i, (a, b) in enumerate(zip(l.moves, moves)) if a != b), None)
            if i is None or i >= len(best.moves): continue
            gap = best.score - l.score
            old = out[i]['alts'].get(l.moves[i])
            if old is None or old[0] is not h or gap < old[1]: out[i]['alts'][l.moves[i]] = (h, gap)
        for o in out[:len(best.moves)]:  # rivals dropped by now are at least this far behind
            for m, (when, gap) in o['alts'].items():
                if when is not h: o['alts'][m] = (when, max(gap, best.score - h['lines'][-1].score))
    for o in out: o['gaps'] = {m: g for m, (_, g) in o['alts'].items()}
    # at the last moment there is no later picture to confirm a move: maybe it wasn't played at all
    now = history[-1]['lines']
    for l in now:
        if len(l.moves) < len(moves) and l.moves == moves[:len(l.moves)]:
            gaps = out[len(l.moves)]['gaps']
            gaps[None] = min(gaps.get(None, 99), line.score - l.score)
    # another order of the same moves: the pictures after it can't tell them apart any more
    for h in history:
        for kept, other in h['twins']:
            if kept.moves != moves[:len(kept.moves)]: continue
            i = next((i for i, (a, b) in enumerate(zip(other.moves, moves)) if a != b), None)
            if i is not None and i < len(kept.moves):
                m = other.moves[i]
                out[i]['gaps'][m] = min(out[i]['gaps'].get(m, 99), kept.score - other.score)
    for o in out:
        gaps = o['gaps']
        o['sure'] = 1 / (1 + sum(math.exp(-max(g, -5)) for g in gaps.values()))
        o['alt'] = min(gaps, key=gaps.get) if gaps else None
    return out


# ---------- 5. Corners, pictures, PGN ----------
def open_window(title, im):
    """a window in the middle of the screen. Some window managers (i3) centre it while it is still
    empty and small, and then it grows off the screen: so put it back once it has its real size."""
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.waitKey(150)
    x, y, w, h = cv2.getWindowImageRect(title)
    cv2.imshow(title, im); cv2.waitKey(150)
    cv2.moveWindow(title, max(0, x + (w - im.shape[1]) // 2), max(0, y + (h - im.shape[0]) // 2))


def with_buttons(im, buttons):
    """the picture with a strip of buttons (name, usable) under it, and where each usable one is"""
    out = cv2.copyMakeBorder(im, 0, 56, 0, 0, cv2.BORDER_CONSTANT, value=(51, 45, 40))
    places, x, y = {}, im.shape[1], im.shape[0]
    for name, usable in buttons:  # from right to left
        x -= 140
        cv2.rectangle(out, (x, y + 8), (x + 128, y + 48), (232, 178, 108) if usable else (90, 84, 78), -1)
        w = cv2.getTextSize(name, 0, .75, 2)[0][0]
        cv2.putText(out, name, (x + 64 - w // 2, y + 36), 0, .75, (44, 32, 16) if usable else (140, 134, 128), 2, cv2.LINE_AA)
        if usable: places[name] = (x, y + 8, x + 128, y + 48)
    return out, places


def pressed(places, x, y):
    return next((n for n, (a, b, c, d) in places.items() if a <= x <= c and b <= y <= d), None)


def click_corners(frame):
    k = min(1, 1500 / frame.shape[1], 790 / frame.shape[0])
    low, places, button = int(frame.shape[0] * k), {}, []
    names, pts, title = ['a1', 'h1', 'h8', 'a8'], [], 'Click a1, h1, h8, a8. Then Done (or Enter)'
    open_window(title, with_buttons(cv2.resize(frame, None, fx=k, fy=k), [])[0])

    def mouse(event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN: return
        if y >= low: button.append(pressed(places, x, y))
        elif len(pts) < 4: pts.append((x / k, y / k))
    cv2.setMouseCallback(title, mouse)
    while True:
        im = cv2.resize(frame, None, fx=k, fy=k)
        for (x, y), name in zip(pts, names):
            p = int(x * k), int(y * k)
            cv2.circle(im, p, 5, (0, 0, 255), 2); cv2.putText(im, name, (p[0] + 8, p[1]), 0, .7, (0, 0, 255), 2)
        if len(pts) == 4:
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]), np.float32(pts) * k)
            for i in range(9):
                for a, b in (((i, 0), (i, 8)), ((0, i), (8, i))):
                    q = cv2.perspectiveTransform(np.float32([[a, b]]), H)[0].astype(int)
                    cv2.line(im, q[0].tolist(), q[1].tolist(), (0, 255, 0), 1)
        im, places = with_buttons(im, [('Done', len(pts) == 4), ('Undo', bool(pts))])
        cv2.imshow(title, im)
        key = cv2.waitKey(30) & 255
        do = button.pop(0) if button else None
        if (key in (8, 127) or do == 'Undo') and pts: pts.pop()
        elif (key in (13, 10) or do == 'Done') and len(pts) == 4: break
        if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1: sys.exit('Cancelled')
    cv2.destroyAllWindows()
    return pts


def frame_at(path, t):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_MSEC, max(t - 1.5, 0) * 1000)  # seeking is rough
    frame = None
    while cap.grab():
        if cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 >= t - 1e-3 or frame is None: ok, frame = cap.retrieve()
        if cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 >= t - 1e-3: break
    return frame


def outline(view, frame, board, path):
    """the frame with the position we believe in drawn over it"""
    im, (x0, y0, x1, y1) = frame.copy(), view.roi
    ids = cv2.resize(view.ids(board).reshape(view.shape), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    im[y0:y1, x0:x1][(ids != np.roll(ids, 1, 0)) | (ids != np.roll(ids, 1, 1))] = (0, 0, 255)
    for s, piece in board.piece_map().items():
        x, y = view.project([[chess.square_file(s) + .5, chess.square_rank(s) + .5, 0]])[0].astype(int).tolist()
        for colour, width in (((0, 0, 0), 5), ((0, 255, 255) if piece.color else (255, 160, 60), 2)):
            cv2.putText(im, piece.symbol().upper(), (x - 9, y + 8), 0, .8, colour, width, cv2.LINE_AA)
    cv2.imwrite(path, im)


def clock(t): return f'{int(t) // 60}:{int(t) % 60:02d}'


def main():
    cv2.setNumThreads(2)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('--start', type=float, default=0)
    ap.add_argument('--end', type=float); ap.add_argument('--corners'); ap.add_argument('--fen')
    ap.add_argument('--doubt', type=float, default=.9); ap.add_argument('--cores', type=int, default=1)
    a = ap.parse_args()
    workers = Workers(a.cores) if a.cores > 1 else None  # before anything starts a thread
    stem, saved = os.path.splitext(a.video)[0], os.path.splitext(a.video)[0] + '.corners.json'
    first = next(read(a.video, a.start, None), None)
    if first is None: sys.exit('The video ends before --start')
    first = first[1]
    again = ''
    if a.corners:
        corners = [tuple(map(float, c.split(','))) for c in a.corners.split()]
    elif os.path.exists(saved):
        corners = json.load(open(saved))
        again = f'\n(Using the corners saved in {saved}. Delete it to click them again.)'
    else:
        corners = click_corners(first)
    if len(corners) != 4: sys.exit('I need four corners: a1 h1 h8 a8')
    start = chess.Board(a.fen) if a.fen else chess.Board()
    try:
        view = View(corners, first.shape[1::-1])
        moments = glimpses(read(a.video, a.start, a.end), view)
        opening = next(moments, None)
        if opening is None: sys.exit('No still moment found: is the camera moving?')
        colours, fit = begin(view, opening[2], start)
    except SystemExit as e:
        sys.exit(f'{e}{again}')
    check = stem + '_check'
    os.makedirs(check, exist_ok=True)
    for name in os.listdir(check):  # pictures from an earlier run would be misleading
        if re.fullmatch(r'setup\.jpg|end\.jpg|\d{3}_.*\.jpg', name): os.remove(f'{check}/{name}')
    outline(view, frame_at(a.video, opening[1]), start, f'{check}/setup.jpg')
    if fit < .67:
        print(f"WARNING: the first picture doesn't look like the start position. Check {check}/setup.jpg: are "
              f'the corners right, and are the pieces ready at --start?{again}\n')
    elif not a.corners:
        json.dump(corners, open(saved, 'w'))
    history = follow(opening, moments, view, colours, start, workers=workers)

    line = history[-1]['lines'][0]  # what the last good glimpse says
    n, info = len(line.moves), confidence(line, history)
    x0, y0, x1, y1 = view.roi
    last, final = frame_at(a.video, history[-1]['t'][1]), line.board
    if last is not None: outline(view, last, final, f'{check}/end.jpg')

    game = chess.pgn.Game()
    if a.fen: game.setup(start)
    game.headers['Event'] = os.path.basename(a.video)
    node, doubtful = game, []
    for i, (move, o) in enumerate(zip(line.moves, info)):
        b = node.board(); san = b.san(move); node = node.add_variation(move)
        if o['sure'] >= a.doubt: continue
        t = o['seen']['t'][0]
        alt = b.san(o['alt']) if o['alt'] in b.legal_moves else 'no move'
        name = f"{b.fullmove_number}{'.' if b.turn else '...'}{san}"
        node.comments = [f"check {clock(t)}: {o['sure']:.0%} sure, or {alt}"]
        doubtful.append(f'  {name:12} {clock(t):>6}  {o["sure"]:4.0%} sure, otherwise {alt}')
        at = history.index(o['seen'])
        pair = [frame_at(a.video, history[max(at - 1, 0)]['t'][1]), frame_at(a.video, o['seen']['t'][1])]
        if all(f is not None for f in pair):
            cv2.imwrite(f'{check}/{i + 1:03d}_{san}.jpg', np.hstack([f[y0:y1, x0:x1] for f in pair]))
    if node.board().is_checkmate(): game.headers['Result'] = node.board().result()
    out, k = stem + '.pgn', 2
    while os.path.exists(out): out, k = f'{stem}-{k}.pgn', k + 1  # never touch a PGN you may have corrected
    print(game, file=open(out, 'w'))
    print(game.mainline_moves() if n else 'No moves found')
    print(f'\n{(n + 1) // 2} moves ({n} half-moves), camera about {view.angle:.0f} degrees above the board. Saved {out}')
    print(f'Compare the final position with the picture: {check}/end.jpg' if last is not None else
          "WARNING: couldn't read the last frame, so there is no end.jpg to compare with")
    if doubtful: print(f'{len(doubtful)} to check (pictures in {check}/):', *doubtful, sep='\n')
    ended = history[-1]['t'][1]
    if next(moments, None) is not None:
        print(f'Stopped at {clock(ended)}: after that the board fits no legal game. Either the game ended there, '
              'the camera or board moved, or I lost the thread: end.jpg shows which.')


if __name__ == '__main__':
    main()
