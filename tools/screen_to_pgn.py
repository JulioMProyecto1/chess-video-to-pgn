"""Turn a chess board shown on a screen into a PGN: live from this screen, or from a video. Offline.

Usage: .venv/bin/python -I tools/screen_to_pgn.py                 follow a board on this screen
       .venv/bin/python -I tools/screen_to_pgn.py video.mp4       convert a screen recording or a video
  The first time, drag a box around the board (only the 64 squares; it doesn't have to be exact).
  It starts by itself when it sees the start position. Live: stop with Ctrl+C.
Options: --box "x,y,size"      left, top and size of the board in pixels, instead of dragging
         --start 12.5 --end 600   only for a video: seconds to begin and stop at
         --fen "<FEN>"         if the game doesn't begin from the normal position
         --name my-game        live only: name of the files in live/ (default: date and time)
         --no-video            live only: don't record
         --no-board            live only: no board page at http://127.0.0.1:8771
         --record-screen       live only: also record the whole screen with its sound, in live/<name>_screen.mkv
Writes <video>.pgn (or -2.pgn... it never overwrites one), or live/<name>.pgn and .mkv
       <same name>_check/end.jpg   the final position written over the last picture: look at it
       <same name>_check/lost_*.jpg   moments that couldn't be followed

Needs: the board stays at the same place and size, nothing covers it, and it is a normal flat board.
For a real board filmed with a camera use video_to_pgn.py or live_to_pgn.py.
How it works: the start position shows what every piece looks like on this site, so any later picture
can be read square by square. The PGN gets the legal moves that explain each change. When the board
goes back to an earlier position, the new moves become a variation; the longest line is the main one.
A new start position after a game begins a new game in the same PGN. After a cut of more than 8
half-moves the rest is saved as a separate game that begins from the position on the board.
"""
import argparse, collections, importlib.util, json, os, queue, re, signal, subprocess, sys, threading, time
import chess, chess.pgn, cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 10            # pictures looked at per second
C = 32              # working size of a square in pixels
FULL = 25.0         # a pixel this far off in colour is completely wrong (more on a board with a wood grain)
MARGIN = .035       # a piece may fit this much worse than the best one and still be believed
COVERED = .10       # if even the best piece fits this much worse than any did at the start, and no better than the
                    # next one by this much, something covers the square
MAX_COVERED = 14    # more covered squares than this: don't read the picture at all
TINTED, MAX_TINTED = 12, 8  # a square whose colour changed this much is highlighted. More than 8 of them: it's
                    # a message or a menu over the board
MAX_PLIES = 8       # most moves to look for when the picture jumps
BUDGET = 6000       # positions to try for one jump
BRIEF = 1.2         # a move shown shorter than this, before another one with the same piece, was a piece being dragged past
CLEAR = .25         # an order of moves must fit this much better than another one to be certain
LOST = 2.0          # seconds an unexplained position must last to be reported
CLASSES = [None] + [chess.Piece(t, c) for c in (True, False) for t in range(1, 7)]
NUMBER = {p: i for i, p in enumerate(CLASSES)}


def clock(t): return f'{int(t) // 60}:{int(t) % 60:02d}'


# ---------- 1. Pictures ----------
class Source:
    """Pictures of one part of the screen or of a video, FPS a second, read through ffmpeg."""

    def __init__(self, area, video=None, start=0, end=None, record=None):
        x, y, w, h = area
        self.size, self.start, self.live = (w, h), start, video is None
        cmd = ['ffmpeg', '-v', 'error', '-nostdin']
        if video:
            cmd += ['-ss', str(start)] + (['-to', str(end)] if end else []) + ['-i', video, '-map', '0:v:0',
                    '-vf', f'fps={FPS},format=bgr24,crop={w}:{h}:{x}:{y}']
        else:
            cmd += ['-f', 'x11grab', '-draw_mouse', '0', '-framerate', str(FPS), '-video_size', f'{w}x{h}',
                    '-i', f"{os.environ.get('DISPLAY', ':0')}+{x},{y}"]
            if record: cmd += ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv444p', record]
        cmd += ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
        # its own session: Ctrl+C must reach us, not ffmpeg, which has to finish the recording
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, start_new_session=True, bufsize=0)

    def read(self):
        """(second, picture). From the screen in a thread, so that no picture is lost while we are thinking"""
        if not self.live: yield from self.pictures(); return
        waiting = queue.Queue(200)

        def fill():
            for item in self.pictures(): waiting.put(item)
            waiting.put(None)
        threading.Thread(target=fill, daemon=True).start()
        while (item := waiting.get()) is not None: yield item

    def pictures(self):
        w, h = self.size
        i, out, began = 0, self.process.stdout, None
        while True:
            data = bytearray(w * h * 3); view, got = memoryview(data), 0
            while got < len(data):
                n = out.readinto(view[got:])
                if not n: return
                got += n
            if self.live:  # by the clock: if we are slow, pictures are skipped
                began = began or time.monotonic(); t = time.monotonic() - began
            else: t = self.start + i / FPS
            yield t, np.frombuffer(data, np.uint8).reshape(h, w, 3)
            i += 1

    def stop(self):
        if self.process.poll() is None: self.process.send_signal(signal.SIGINT)

    def close(self):
        self.stop()
        try:
            if not self.live:
                while self.process.stdout.read(1 << 20): pass
            self.process.wait(5)  # let it write the end of the recording
        except (subprocess.TimeoutExpired, OSError): self.process.kill()


def screenshot():
    size = subprocess.run(['xdpyinfo'], capture_output=True, text=True).stdout
    size = re.search(r'dimensions:\s+(\d+)x(\d+)', size)
    if not size: sys.exit("Can't see the screen (this needs X11)")
    source = Source((0, 0, int(size[1]), int(size[2])))
    frame = next(source.pictures(), (0, None))[1]
    source.process.kill(); source.process.wait()
    if frame is None: sys.exit("Can't take a picture of the screen")
    return frame


def frame_of(video, t):
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    return frame if ok else None


# ---------- 2. Where is the board? ----------
def ask_video(video, t, v):
    """drag a box over a picture of the video. Returns the box and the second it was drawn at"""
    title = 'Drag a box around the 64 squares. Then Done (or Enter)'
    frame = frame_of(video, t)
    if frame is None: sys.exit('The video ends before --start')
    drag, button, places = [], [], {}
    k = min(1, 1500 / frame.shape[1], 790 / frame.shape[0])
    low = int(frame.shape[0] * k)
    v.open_window(title, v.with_buttons(cv2.resize(frame, None, fx=k, fy=k), [])[0])

    def mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            if y >= low: button.append(v.pressed(places, x, y))
            else: drag[:] = [(x, y), (x, y)]
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON and drag: drag[1] = (x, min(y, low))
    cv2.setMouseCallback(title, mouse)
    while True:
        im = cv2.resize(frame, None, fx=k, fy=k)
        ready = len(drag) == 2 and min(abs(drag[0][0] - drag[1][0]), abs(drag[0][1] - drag[1][1])) > 80
        if len(drag) == 2: cv2.rectangle(im, drag[0], drag[1], (0, 0, 255), 2)
        im, places = v.with_buttons(im, [('Done', ready), ('+10 s', True)])
        cv2.imshow(title, im)
        key = cv2.waitKey(30) & 255
        do = button.pop(0) if button else None
        if do == '+10 s':
            later = frame_of(video, t + 10)
            if later is not None: frame, t = later, t + 10
        if ready and (do == 'Done' or key in (10, 13)): break
        if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1: sys.exit('Cancelled')
    cv2.destroyAllWindows()
    (a, b), (c, d) = drag
    return square_box(min(a, c) / k, min(b, d) / k, abs(a - c) / k, abs(b - d) / k), t


def ask_screen():
    print('Drag a box around the 64 squares of the board (right click cancels)...', flush=True)
    try: out = subprocess.run(['slop', '-f', '%x %y %w %h'], capture_output=True, text=True)
    except FileNotFoundError: sys.exit('Install slop (sudo apt install slop), or use --box "x,y,size"')
    if out.returncode: sys.exit('Cancelled')
    x, y, w, h = map(int, out.stdout.split())
    if min(w, h) < 80: sys.exit('That box is too small: hold the button and drag from one corner to the other')
    return square_box(x, y, w, h)


def square_box(x, y, w, h):
    if not .85 < w / h < 1.18: sys.exit(f'The board must be square, but that box is {w:.0f} by {h:.0f}')
    s = (w + h) / 2
    return x + w / 2 - s / 2, y + h / 2 - s / 2, s


def area_for(box, frame_size):
    """whole pixels around the box, with some room to find its exact place"""
    x, y, s = box
    room = s * .06
    x0, y0 = max(0, int(x - room)), max(0, int(y - room))
    x1, y1 = min(frame_size[0], int(x + s + room) + 1), min(frame_size[1], int(y + s + room) + 1)
    return x0, y0, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2


def snap(picture, box, empty):
    """the exact place of the board near the box: where the empty squares are most clearly light and dark"""
    h, w = picture.shape[:2]
    total = cv2.integral(picture, sdepth=cv2.CV_64F)
    rows, cols = np.array(empty).T
    sign = np.where((rows + cols) % 2 == 0, 1., -1.)
    sign[sign > 0] /= (sign > 0).sum(); sign[sign < 0] /= (sign < 0).sum()

    def at(xs, ys):
        return cv2.remap(total.astype(np.float32), xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    best, step = tuple(box), box[2] * .0125
    total -= np.arange(h + 1)[:, None, None] * np.arange(w + 1)[None, :, None] * picture.mean((0, 1))  # keeps it accurate
    around = np.arange(-4, 5)
    while step > .06:
        dx, dy, ds = (g.ravel() * step for g in np.meshgrid(around, around, around, indexing='ij'))
        x, y, s = best[0] + dx, best[1] + dy, best[2] + ds
        inside = (x >= -.5) & (y >= -.5) & (x + s <= w + .5) & (y + s <= h + .5)
        q = (s / 8)[:, None]
        # stay away from the outside of the board: a dark page around it would make it look smaller
        x0, y0 = x[:, None] + (cols + .3 * (cols == 0)) * q, y[:, None] + (rows + .3 * (rows == 0)) * q
        x1, y1 = x[:, None] + (cols + 1 - .3 * (cols == 7)) * q, y[:, None] + (rows + 1 - .3 * (rows == 7)) * q
        mean = (at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0)) / ((x1 - x0) * (y1 - y0))[..., None]
        contrast = np.abs((mean * sign[None, :, None]).sum(1)).sum(1)
        contrast[~inside] = -1
        i = int(contrast.argmax())
        best, step = (x[i], y[i], s[i]), step / 2.5
    return best


def flatten(picture, box):
    """the board as 64 squares of C x C pixels, from the top left"""
    x, y, s = box
    k = s / (8 * C)
    if k > 1.5: picture = cv2.blur(picture, (int(round(k)),) * 2)
    M = np.float32([[k, 0, x + k / 2 - .5], [0, k, y + k / 2 - .5]])
    im = cv2.warpAffine(picture, M, (8 * C, 8 * C), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return im.reshape(8, C, 8, C, 3).swapaxes(1, 2).reshape(64, C, C, 3).astype(np.float32)


# ---------- 3. What do the pieces look like? ----------
def cell_of(square, flip):
    f, r = chess.square_file(square), chess.square_rank(square)
    return r * 8 + 7 - f if flip else (7 - r) * 8 + f


def cells(board, flip):
    """class number of every cell of the picture"""
    out = np.zeros(64, int)
    for s, p in board.piece_map().items(): out[cell_of(s, flip)] = NUMBER[p]
    return out


SHADE = np.add.outer(np.arange(8), np.arange(8)).ravel() % 2


class Reader:
    """Learns the squares and pieces from a picture of a known position; then reads other pictures.

    A picture of a piece is look + (1 - solid) * square: `solid` is how opaque each pixel is, so the
    same piece can be expected on a light, a dark or a highlighted square."""

    def __init__(self, squares, labels, quick=False):
        empty = [np.flatnonzero((labels == 0) & (SHADE == s)) for s in (0, 1)]
        self.bare = np.stack([np.median(squares[e], 0) for e in empty])
        self.full = max(FULL, 4 * np.median(np.abs(squares[np.concatenate(empty)] - self.bare[np.repeat((0, 1), [len(e) for e in empty])])))
        self.solid = np.zeros((13, C, C), np.float32); self.look = np.zeros((13, C, C, 3), np.float32)
        self.edge = np.zeros((13, C, C), bool); self.known = np.zeros(13, bool); self.known[0] = True
        apart = self.bare[0] - self.bare[1]
        for c in range(1, 13):
            mine = [np.flatnonzero((labels == c) & (SHADE == s)) for s in (0, 1)]
            if not len(mine[0]) + len(mine[1]): continue
            if len(mine[0]) and len(mine[1]):  # seen on both: what differs between them shines through
                on = np.stack([np.median(squares[m], 0) for m in mine])
                solid = np.clip(1 - ((on[0] - on[1]) * apart).sum(-1) / np.maximum((apart ** 2).sum(-1), 1), 0, 1)
                solid[solid < .08] = 0
                look = (on - (1 - solid[..., None]) * self.bare).mean(0)
            else:
                s = 0 if len(mine[0]) else 1
                on = np.median(squares[mine[s]], 0)
                mask, differs = np.zeros((C, C), np.uint8), np.abs(on - self.bare[s]).max(-1) > max(16, self.full * .6)
                for o in cv2.findContours(differs.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                    x, y, w, h = cv2.boundingRect(o)  # fill the inside; leave out coordinates printed in a corner
                    if w * h > .06 * C * C: cv2.drawContours(mask, [o], -1, 1, -1)
                around = np.ones((3, 3), np.uint8)
                self.edge[c] = cv2.dilate(mask, around) != cv2.erode(mask, around)
                solid = mask.astype(np.float32); look = on * solid[..., None]
            self.known[c] = solid.mean() > .05
            self.solid[c], self.look[c] = solid, look
        taken = self.solid.max(0) + np.random.default_rng(0).random((C, C)) * .01
        taken[:2] = taken[-2:] = taken[:, :2] = taken[:, -2:] = 2  # the neighbours may shine in there
        self.free = taken <= max(.1, np.quantile(taken, .06))  # big pieces: what the fewest of them cover
        self.start = np.stack([np.median(b[self.free], 0) for b in self.bare])
        self.covered, self.tinted = 1., TINTED
        if quick: return
        first = self.costs(squares).min(1)
        self.covered = float(first.max()) + COVERED
        self.tinted = max(TINTED, 2 * np.sort(self.tint(squares))[-5])  # a few may be highlighted already

    def hidden(self, cost):
        two = np.partition(cost, 1, axis=1)
        return (two[:, 0] > self.covered) & (two[:, 1] - two[:, 0] < COVERED) | (two[:, 0] > .7)

    def tint(self, squares):
        """how much the colour of each square changed"""
        return np.abs(np.median(squares[:, self.free], 1) - self.start[SHADE]).mean(-1)

    def far(self, a, b): return np.minimum(np.abs(a - b).mean(-1) / self.full, 1)

    def costs(self, squares, which=None, only=None):
        """how badly each class (or only the given one) fits each cell: 0 = perfect, 1 = not at all"""
        which = np.arange(64) if which is None else which
        im, shade = squares[which], SHADE[which]
        # a highlighted square has another colour: take it from the part that no piece covers
        under = self.bare[shade] + (np.median(im[:, self.free], 1) - self.start[shade])[:, None, None]
        out = np.ones((len(which), 13), np.float32)
        bare = self.far(im, under)
        out[:, 0] = bare.mean((1, 2))
        for c in np.flatnonzero(self.known[1:]) + 1:
            m = slice(None) if only is None else np.flatnonzero(only == c)
            cost = self.far(im[m], self.look[c] + (1 - self.solid[c][..., None]) * under[m])
            if self.edge[c].any():  # seen on one kind of square only: its edge may look like either
                cost = np.where(self.edge[c], np.minimum(np.minimum(cost, bare[m]), self.far(im[m], self.look[c])), cost)
            out[m, c] = cost.mean((1, 2))
        return out

    def brightness(self, c): return float((self.look[c].mean(-1)).sum() / max(self.solid[c].sum(), 1))


def learn(squares, board):
    """(reader, flipped) if the picture shows this position, otherwise (None, why not)"""
    best, why = None, ''
    for flip in (False, True):
        labels = cells(board, flip)
        r = Reader(squares, labels)
        need = set(labels)
        if any(not r.known[c] for c in need): why = why or 'some pieces are missing'; continue
        bright = [np.mean([r.brightness(c) for c in need if c in side]) for side in (range(1, 7), range(7, 13))]
        if bright[0] < bright[1] + 10: continue  # white must be the lighter side
        cost = r.costs(squares)
        off = cost[np.arange(64), labels] - cost.min(1)
        wrong = off > MARGIN
        if wrong.any(): why = f'{wrong.sum()} squares look different'; continue
        if r.covered > .6: why = "the pieces don't look alike"; continue
        fit = cost[np.arange(64), labels].sum()
        if best is None or fit < best[0]: best = fit, r, flip
    return best[1:] if best else (None, why or 'the colours of the pieces are not clear')


def sharpen(picture, box, board, flip):
    """the box to a fraction of a pixel: where equal pieces look most alike. One pixel too small already
    makes a piece in the middle look different from the same one at the edge"""
    labels = cells(board, flip)

    def misfit(b):
        squares = flatten(picture, b)
        return float(Reader(squares, labels, quick=True).costs(squares, only=labels)[np.arange(64), labels].sum())
    best, step = (misfit(box), tuple(box)), .8
    while step > .1:
        # move it, or make it bigger or smaller around the middle or around a corner
        tries = [(best[1][0] + a * step, best[1][1] + b * step, best[1][2] + c * step) for a, b, c in
                 ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (-.5, -.5, 1), (.5, .5, -1), (0, 0, 1), (0, 0, -1), (-1, -1, 1), (1, 1, -1))]
        new = min((misfit(b), b) for b in tries)
        if new[0] < best[0]: best = new
        else: step /= 2
    return best[1]


# ---------- 4. Following the game ----------
class Node:
    def __init__(self, board, parent=None, move=None, t=0):
        self.board, self.parent, self.move, self.children = board, parent, move, []
        self.depth, self.t, self.seen, self.doubt = parent.depth + 1 if parent else 0, t, 0, None

    def path(self):
        out, n = [], self
        while n: out.append(n); n = n.parent
        return out[::-1]

    def name(self):
        if not self.parent: return 'the start position'
        b = self.parent.board
        return f"{b.fullmove_number}{'.' if b.turn else '...'}{b.san(self.move)}"

    def all(self):
        out, todo = [], [self]
        while todo: n = todo.pop(); out.append(n); todo += n.children
        return out


class Fit:
    """One reading of the board: which pieces each square may hold."""

    def __init__(self, cost, flip, reader):
        cost = cost[[cell_of(s, flip) for s in chess.SQUARES]]
        self.excess = cost - cost.min(1, keepdims=True)
        self.covered = reader.hidden(cost)
        self.allowed = (self.excess <= MARGIN) | self.covered[:, None]
        self.excess[self.covered] = 0
        self.best = cost.argmin(1)

    def wrong(self, board):
        return {s for s in chess.SQUARES if not self.allowed[s, NUMBER[board.piece_at(s)]]}

    def cost(self, board):
        return sum(float(self.excess[s, NUMBER[board.piece_at(s)]]) for s in chess.SQUARES)


def changes(board, move):
    """what a move puts on which squares"""
    p = board.piece_at(move.from_square)
    out = {move.from_square: 0, move.to_square: NUMBER[chess.Piece(move.promotion, p.color) if move.promotion else p]}
    if board.is_en_passant(move): out[chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))] = 0
    if board.is_castling(move):
        r, k = chess.square_rank(move.from_square), move.to_square > move.from_square
        out[chess.square(7 if k else 0, r)] = 0; out[chess.square(5 if k else 3, r)] = NUMBER[chess.Piece(chess.ROOK, p.color)]
    return out


def search(board, fit, plies, budget=BUDGET):
    """the shortest sequences of legal moves, exactly `plies` long, that give what the picture shows"""
    found, left = [], [budget]

    def go(b, wrong, n, moves):
        if left[0] <= 0 or len(found) > 20: return
        for m in b.legal_moves:
            # a piece that is still where it was didn't move
            if m.from_square not in wrong and not (fit.covered[m.from_square] and plies == 1): continue
            left[0] -= 1
            now = set(wrong)
            for s, c in changes(b, m).items(): (now.discard if fit.allowed[s, c] else now.add)(s)
            if n == 1:
                if not now: found.append(moves + [m])
            elif len(now) <= 2 * (n - 1) + 3:
                b.push(m); go(b, now, n - 1, moves + [m]); b.pop()
    go(board.copy(stack=False), fit.wrong(board), plies, [])
    if len(found) > 1:
        def cost(moves):
            b = board.copy(stack=False)
            for m in moves: b.push(m)
            return fit.cost(b)
        costs = sorted((cost(m), i) for i, m in enumerate(found))
        # a promotion or a covered square can leave several: keep those that fit about as well as the best
        found = [found[i] for c, i in costs if c < costs[0][0] + .02]
    return found


class Follower:
    """Turns readings into a tree of moves."""

    def __init__(self, start, reader, flip, say=lambda *_: None):
        self.start, self.reader, self.flip, self.say = start, reader, flip, say
        self.games, self.at = [Node(start)], None
        self.at = self.games[0]
        self.old = self.cost = self.last = self.done = None
        self.lost, self.reported, self.problems, self.islands = None, False, [], []
        self.recent = collections.deque(maxlen=40)  # what the last changing pictures looked like

    def see(self, t, squares):
        """True if something changed"""
        if self.old is None: moved = np.ones(64, bool)
        else: moved = np.abs(squares - self.old).mean((1, 2, 3)) > 1.0
        if moved.any():
            new = self.reader.costs(squares, np.flatnonzero(moved))
            if self.cost is None: self.cost = np.zeros((64, 13), np.float32)
            self.cost = self.cost.copy(); self.cost[moved] = new
            self.recent.append(self.cost)
            self.old = squares if self.old is None else np.where(moved[:, None, None, None], squares, self.old)
        self.at.seen += 1 / FPS
        reading = np.where(self.reader.hidden(self.cost), -1, self.cost.argmin(1))
        still, self.last = self.last is not None and (reading == self.last).all(), reading
        if not still: return False
        fit = Fit(self.cost, self.flip, self.reader)
        # squares that show a move must have stopped moving; elsewhere (clocks, arrows) it doesn't matter
        wrong = fit.wrong(self.at.board)
        if not wrong: self.lost = None; return False
        if any(moved[cell_of(s, self.flip)] for s in wrong): return False
        key = reading.tobytes(), self.at
        if key == self.done: return self.waiting(t)
        self.done = key
        if fit.covered.sum() > MAX_COVERED or (self.reader.tint(self.old) > self.reader.tinted).sum() > MAX_TINTED: return False
        if self.explain(t, fit): return True
        self.unexplained = fit
        return self.waiting(t)

    def waiting(self, t):
        if self.lost is None: self.lost, self.reported = t, False
        if t - self.lost >= LOST and not self.reported:
            self.reported = True
            self.problems.append((self.lost, self.at.name()))
            self.say(f"{clock(self.lost):>6}  can't explain this position (last move followed: {self.at.name()})")
            self.islands = islands(self.unexplained)
        return False

    def known(self, fit):
        """the nearest position of this game that the picture shows"""
        root, best = self.games[-1], None
        up = {n: self.at.depth - n.depth for n in self.at.path()}
        for n in root.all():
            if n is self.at or fit.wrong(n.board): continue
            m, steps = n, 0
            while m not in up: m, steps = m.parent, steps + 1
            steps += up[m]
            if best is None or steps < best[0]: best = steps, n
        return best[1] if best else None

    def explain(self, t, fit):
        root = self.games[-1]
        if root.board != self.start:  # in a part after a gap: has a new game begun?
            for ways in ([[]] if not fit.wrong(self.start) else [], search(self.start, fit, 1)):
                if len(ways) == 1: return self.begin(t, self.start, ways, 'back at the start position')

        def forward(base, plies):
            ways = search(base.board, fit, plies)
            if len(ways) > 1 and plies == 1: return False  # half covered: wait for a better picture
            return bool(ways) and self.go(t, base, self.in_order(base, ways))
        if forward(self.at, 1): return True
        n = self.known(fit)
        if n: return self.go(t, n, [[]])
        turned = Fit(self.cost, not self.flip, self.reader)
        near = self.at.path()[::-1]
        for f in (fit, turned):  # the board may have been turned around
            if f is turned:
                n = self.at if not f.wrong(self.at.board) else self.known(f)
                if n:
                    self.flip = not self.flip
                    return self.go(t, n, [[]]) if n is not self.at else False
                ways = search(root.board, f, 1)
                if len(ways) == 1: self.flip = not self.flip; return self.go(t, root, ways)
        if forward(self.at, 2): return True
        for n in near[1:]:
            if forward(n, 1): return True
        for n in root.all():
            if n not in near and forward(n, 1): return True
        for plies in range(3, MAX_PLIES + 1):
            if forward(self.at, plies): return True
            if plies < 5 and any(forward(n, plies - 1) for n in near[1:9]): return True
        for b in self.islands:  # moves from the position that couldn't be explained: go on from there
            ways = search(b, fit, 1)
            if len(ways) == 1: return self.begin(t, b, ways, 'going on from the position after the gap')
        return False

    def in_order(self, base, ways):
        """several moves at once: which way agrees best with what was seen in between, also during the slides?"""
        if len(ways) < 2 or not self.recent: return ways
        fits, memory = [Fit(c, self.flip, self.reader) for c in self.recent], {}

        def misfit(board):
            k = board.board_fen()
            if k not in memory: memory[k] = min(f.cost(board) for f in fits)
            return memory[k]
        scores = []
        for i, w in enumerate(ways):
            b, total = base.board.copy(stack=False), 0
            for m in w[:-1]: b.push(m); total += misfit(b)
            scores.append((total, i))
        scores.sort()
        # clearly better than the next one: no doubt left
        return [ways[i] for x, i in scores if x < scores[0][0] + CLEAR]

    def begin(self, t, board, ways, why):
        self.at = Node(board, t=t); self.games.append(self.at); self.islands = []
        self.say(f'{clock(t):>6}  {why}')
        return self.go(t, self.at, ways)

    def go(self, t, base, ways):
        """from a known position, along the first of these ways"""
        was, moves = self.at, ways[0]
        jump = was.depth - base.depth
        if base.depth + len(moves) <= 2 and jump >= 6 and self.games[-1].board == self.start:  # back at the beginning in one step: a new game?
            replay = [n.move for n in base.path()[1:]]
            base = Node(self.start, t=t); self.games.append(base); self.at = base
            self.say(f'{clock(t):>6}  back at the start position')
            moves, ways = replay + moves, [replay + w for w in ways]
        elif base is not was and not (moves and base is was.parent):
            self.say(f'{clock(t):>6}  back to {base.name()}' if jump > 0 else f'{clock(t):>6}  forward to {base.name()}')
        self.at = base
        for i, m in enumerate(moves):
            child = next((n for n in self.at.children if n.move == m), None)
            if child is None:
                # a piece on its way to another square, seen above this one for a moment
                self.at.children = [n for n in self.at.children
                                    if n.children or n.seen >= BRIEF or n.move.from_square != m.from_square]
                b = self.at.board.copy(stack=False); b.push(m)
                child = Node(b, self.at, m, t); self.at.children.append(child)
                others = {w[i] for w in ways if w[:i] == moves[:i]} - {m}
                if others: child.doubt = 'or ' + ', '.join(sorted(self.at.board.san(o) for o in others))
                elif len(ways) > 1: child.doubt = 'the order of the moves is a guess'
                elif len(moves) > 3: child.doubt = f'found after a jump of {len(moves)} half-moves'
            self.at = child
            self.say(f'{clock(t):>6}  {child.name()}' + (f'   (check: {child.doubt})' if child.doubt else ''))
        self.lost = None; self.recent.clear()
        return True

    def finish(self):
        """one tree per game, with the main line first"""
        games = [self.games[0]]
        for g in self.games[1:]:
            line = main_line(g)
            if not line: continue
            for old in games:
                if old.board != g.board: continue
                n, same = old, 0
                for m in line:
                    n = next((c for c in n.children if c.move == m.move), None)
                    if n is None: break
                    same += 1
                # someone showing the same game again, not a new one that began the same way
                if same >= .6 * min(len(line), len(main_line(old)) or 99): graft(old, g); break
            else: games.append(g)
        return [g for g in games if g.children]


def islands(fit):
    """the position that the picture shows, with White and with Black to move"""
    if fit.covered.any(): return []
    b = chess.Board(None)
    for s in chess.SQUARES:
        if fit.best[s]: b.set_piece_at(s, CLASSES[fit.best[s]])
    out = []
    for turn in (chess.WHITE, chess.BLACK):
        c = b.copy(stack=False); c.turn = turn
        c.castling_rights = chess.BB_CORNERS; c.castling_rights = c.clean_castling_rights()  # nobody can tell: allow it
        if c.is_valid(): out.append(c)
    return out


def graft(into, tree):
    for c in tree.children:
        same = next((n for n in into.children if n.move == c.move), None)
        if same: same.t = max(same.t, c.t); graft(same, c)
        else:
            into.children.append(c); c.parent = into
            for n in c.all()[0:1]: n.depth = into.depth + 1
            for n in sorted(c.all(), key=lambda n: len(n.path())): n.depth = n.parent.depth + 1


def main_line(root):
    """the longest line; of two equally long ones, the later"""
    leaves = [n for n in root.all() if n.depth]
    return max(leaves, key=lambda n: (n.depth, n.t)).path()[1:] if leaves else []


# ---------- 5. PGN ----------
def to_pgn(root, name, number=None):
    game = chess.pgn.Game()
    if root.board != chess.Board(): game.setup(root.board)
    game.headers['Event'] = name
    if number: game.headers['Round'] = str(number)
    main = set(main_line(root))
    todo = [(root, game)]
    while todo:
        n, g = todo.pop()
        for c in sorted(n.children, key=lambda c: (c not in main, c.t)):
            v = g.add_variation(c.move)
            if c.doubt: v.comment = f'check {clock(c.t)}: {c.doubt}'
            todo.append((c, v))
    end = game.end().board()
    if end.is_checkmate() or end.is_stalemate(): game.headers['Result'] = end.result()
    return game


def write(path, games, name):
    with open(path + '.new', 'w') as f:
        for i, g in enumerate(games): print(to_pgn(g, name, i + 1 if len(games) > 1 else None), file=f, end='\n\n')
    os.replace(path + '.new', path)  # a program reading the PGN never sees half a file


def label(picture, box, board, flip, path):
    """the picture with the position we believe in written over it"""
    im, (x, y, s) = picture.copy(), box
    for sq, p in board.piece_map().items():
        cell = cell_of(sq, flip)
        at = int(x + (cell % 8 + .06) * s / 8), int(y + (cell // 8 + .36) * s / 8)
        for colour, width in (((0, 0, 0), 5), ((0, 255, 255) if p.color else (255, 160, 60), 2)):
            cv2.putText(im, p.symbol().upper(), at, 0, s / 900, colour, width, cv2.LINE_AA)
    cv2.imwrite(path, im)


# ---------- 6. Main ----------
def wait_for_start(pictures, box, board, say):
    """(second, picture, exact box, reader, flipped) of the first picture that shows the position"""
    empties = [[divmod(int(c), 8) for c in np.flatnonzero(cells(board, flip) == 0)] for flip in (False, True)]
    if empties[0] == empties[1]: empties.pop()
    old = tried = None
    told = -99
    for t, im in pictures:
        small = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        still, old = old is not None and np.abs(small - old).max() < 6, small
        if not still or (tried is not None and np.abs(small - tried).max() < 6): continue
        tried = small
        for empty in empties:
            exact = snap(im, box, empty)
            reader, flip = learn(flatten(im, exact), board)
            if reader:
                exact = sharpen(im, exact, board, flip)
                again, turned = learn(flatten(im, exact), board)
                return (t, im, exact, again, turned) if again else (t, im, exact, reader, flip)
        if t - told > 5: told = t; say(f'{clock(t):>6}  not the start position yet: {flip}')
    return None


def load(name):
    spec = importlib.util.spec_from_file_location(name, f'{BASE}/tools/{name}.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def main():
    cv2.setNumThreads(2)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video', nargs='?'); ap.add_argument('--box'); ap.add_argument('--fen')
    ap.add_argument('--start', type=float, default=0); ap.add_argument('--end', type=float)
    ap.add_argument('--name', default=time.strftime('%Y-%m-%d_%H%M%S'))
    ap.add_argument('--no-video', action='store_true'); ap.add_argument('--no-board', action='store_true')
    ap.add_argument('--record-screen', action='store_true')
    a = ap.parse_args()
    live = a.video is None
    board = chess.Board(a.fen) if a.fen else chess.Board()
    say = lambda s: print(s, flush=True)
    if live:
        if os.path.basename(a.name) != a.name: sys.exit('--name is only a name, without folders')
        os.makedirs(f'{BASE}/live', exist_ok=True)
        stem = f'{BASE}/live/{a.name}'
        if any(os.path.exists(stem + e) for e in ('.pgn', '.mkv', '_screen.mkv')): sys.exit(f'{stem} already exists: choose another --name')
        out, whole = stem + '.pgn', screenshot().shape[1::-1]
    else:
        stem, k = os.path.splitext(a.video)[0], 2
        out = stem + '.pgn'
        while os.path.exists(out): out, k = f'{stem}-{k}.pgn', k + 1  # never touch a PGN you may have corrected
        first = frame_of(a.video, 0)
        if first is None: sys.exit(f"Can't read {a.video}")
        whole = first.shape[1::-1]
    saved = stem + '.box.json'
    if a.box: box = tuple(map(float, a.box.split(',')))
    elif not live and os.path.exists(saved):
        box = tuple(json.load(open(saved))); say(f'(Using the box saved in {saved}. Delete it to draw it again.)')
    elif live: box = ask_screen()
    else: box, a.start = ask_video(a.video, a.start, load('video_to_pgn'))
    if len(box) != 3: sys.exit('--box needs "x,y,size"')

    if min(box[:2]) < -9 or box[0] + box[2] > whole[0] + 9 or box[1] + box[2] > whole[1] + 9:
        sys.exit(f'The box goes outside the picture, which is {whole[0]} by {whole[1]} pixels')
    area = area_for(box, whole)
    inside = box[0] - area[0], box[1] - area[1], box[2]
    page = None
    if live and not a.no_board:
        l = load('live_to_pgn')
        try: page = l.BoardPage(a.name, board); say(f'Board: http://127.0.0.1:{l.PORT}')
        except OSError: say(f'WARNING: no board page, because port {l.PORT} is in use (another game?)')
    recorder = load('live_to_pgn').ScreenRecorder(stem + '_screen.mkv') if live and a.record_screen else None
    source = Source(area, a.video, a.start, a.end, stem + '.mkv' if live and not a.no_video else None)
    stopped = []
    for s in (signal.SIGINT, signal.SIGTERM): signal.signal(s, lambda *_: (stopped.append(1), source.stop()))
    try:
        pictures = source.read()
        say('Waiting for the start position...')
        if page: page.tell(status='waiting')
        ready = wait_for_start(pictures, inside, board, say)
        if ready is None: sys.exit('I never saw the start position. Is the box right? (--fen if the game begins from another one)')
        t, picture, exact, reader, flip = ready
        place = [exact[0] + (0 if live else area[0]), exact[1] + (0 if live else area[1]), exact[2]]
        json.dump([round(float(p), 2) for p in place], open(saved, 'w'))  # live: the place in the recording
        say(f"{clock(t):>6}  start position found, {'Black' if flip else 'White'} at the bottom" + (' (Ctrl+C to stop)' if live else ''))
        if page: page.tell(status='playing', note='')
        check = stem + '_check'
        os.makedirs(check, exist_ok=True)
        for f in os.listdir(check):  # pictures from an earlier run would be misleading
            if re.fullmatch(r'end\.jpg|lost_[\d.]+\.jpg', f): os.remove(f'{check}/{f}')
        game = Follower(board, reader, flip, say)
        good, problems = picture, 0
        for t, im in pictures:
            changed = game.see(t, flatten(im, exact))
            if len(game.problems) > problems:
                problems = len(game.problems); label(im, exact, game.at.board, game.flip, f'{check}/lost_{t:.1f}.jpg')
            if game.lost is None and game.done is not None: good = im
            if changed and live:
                write(out, [g for g in game.games if g.children], a.name)
                if page:
                    root = game.games[-1].board
                    if page.start != root: page.start, page.moves = root, []; page.tell(start=root.board_fen(), moves=[])
                    page.game([n.move for n in game.at.path()[1:]], game.at.depth)
        end, shown = game.at.board, game.flip
        games = game.finish()
        label(good, exact, end, shown, f'{check}/end.jpg')
        if not games: sys.exit('No moves found')
        write(out, games, a.name if live else os.path.basename(a.video))
        if page: page.tell(status='finished'); time.sleep(1)
    finally:
        source.close()
        if recorder: recorder.close()

    print()
    for g in games:
        line, every = main_line(g), len(g.all()) - 1
        b = g.board
        print(b.variation_san([n.move for n in line]))
        print(f'  {(len(line) + 1) // 2} moves ({len(line)} half-moves)' + (f', and {every - len(line)} half-moves in variations' if every > len(line) else ''))
        doubts = [f'  {n.name():12} {clock(n.t):>6}  {n.doubt}' for n in line if n.doubt]
        if doubts: print('  To check:', *doubts, sep='\n')
    print(f'\nSaved {out}\nCompare the final position with the picture: {check}/end.jpg')
    if game.problems:
        print(f"{len(game.problems)} moments I couldn't follow (pictures in {check}/):", *(f'  {clock(t):>6}  after {n}' for t, n in game.problems), sep='\n')
    if live and not a.no_video: print(f'To convert the recording again:\n  .venv/bin/python -I tools/screen_to_pgn.py {stem}.mkv')


if __name__ == '__main__':
    main()
