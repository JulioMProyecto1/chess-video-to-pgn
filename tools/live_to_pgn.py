"""Follow a real chess game live, from a camera, and write the PGN while it is played. Offline.

Usage: .venv/bin/python -I tools/live_to_pgn.py [source] [options]
  source: camera number (default 0), the address of a phone or network camera (http://... or
          rtsp://...), or a video file, which is played at normal speed as if it were a camera.
          Or the word screen: a real board in a video playing on this screen. Pause the video at the start
          position, drag a box around it, click the corners, and play it. Nothing may cover it (X11 only).
  Aim the camera and click Done, click the corners a1, h1, h8, a8 and Done, then set up the pieces. It starts by
  itself when it sees the start position. Stop with Ctrl+C.
Options: --corners "x,y x,y x,y x,y"  or the .corners.json of an earlier game, if nothing moved
         --name club            first part of the folder's name (default: game). Date and time are always added
         --start 16.8           only for a video file: second to begin at
         --area "x,y,w,h"       only for screen: the part to look at, instead of dragging a box
         --fen "<FEN>"          if the game doesn't begin from the normal position
         --no-video             don't record
         --no-board             no board page
         --record-screen        also record the whole screen with its sound, in game_screen.mkv (X11 only)
         --cores 4              processor cores for comparing positions (default 4, more hardly helps; 1 saves battery)
While it runs, http://127.0.0.1:8771 shows the game on a board (this computer only).
Every run gets its own folder, live/<name>_<date>_<time>/, with:
  game.pgn             the settled moves, updated during the game; the whole game at the end
  game.mkv             the recording. To convert it again in the normal way, more carefully:
                       tools/video_to_pgn.py <folder>/game.mkv (the exact command is printed)
  game.corners.json    the corners you clicked
  game_check/setup.jpg the outlines should sit on the pieces

A move is shown first as provisional ("?"). It is settled once every version of the game that is
still believable agrees on it, for SETTLE seconds. A settled move can still be corrected later: that
is printed, and the PGN is fixed. Same limits as video_to_pgn.py: the camera must not move, and
promotions are taken to be queens. The game itself is followed by the code in video_to_pgn.py.
"""
import argparse, atexit, collections, http.server, importlib.util, json, os, queue, re, shlex, signal, subprocess, sys, threading, time
import chess, chess.pgn, chess.svg, cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location('video_to_pgn', f'{BASE}/tools/video_to_pgn.py')
v = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(v)

EARLY = (3, 10, 30)  # look at a still board after this many samples (10 a second), not only when it ends
SETTLE = 0.8         # seconds a move must have been there
MARGIN = 12          # versions of the game within this many points of the best are still believable
PORT = 8771          # of the board page
CUT = .6             # source screen: if more of the picture than this changes within a second, it is another view.
                     # Measured: hands and arms up to .43, real cuts from .73
FIT = .67            # how much of the picture must agree with the start position


class Screen:
    """A part of this screen, used like a cv2.VideoCapture."""

    def __init__(self, area):
        x, y, w, h = area
        self.w, self.h = w // 2 * 2, h // 2 * 2
        # its own session: Ctrl+C must reach us and not ffmpeg
        self.ffmpeg = subprocess.Popen(
            ['ffmpeg', '-v', 'error', '-nostdin', '-f', 'x11grab', '-draw_mouse', '0', '-framerate', str(v.SAMPLE_FPS),
             '-video_size', f'{self.w}x{self.h}', '-i', f"{os.environ.get('DISPLAY', ':0')}+{x},{y}",
             '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE, start_new_session=True)

    def isOpened(self): return True

    def grab(self):
        self.data = self.ffmpeg.stdout.read(self.w * self.h * 3)
        return len(self.data) == self.w * self.h * 3

    def retrieve(self): return True, np.frombuffer(self.data, np.uint8).reshape(self.h, self.w, 3).copy()

    def release(self): self.ffmpeg.kill(); self.ffmpeg.wait()


class ScreenRecorder:
    """Records the whole screen, and what the computer plays, until close()."""

    def __init__(self, path):
        def ask(*command):
            try: return subprocess.run(command, capture_output=True, text=True).stdout
            except FileNotFoundError: return ''
        size, sink = re.search(r'dimensions:\s+(\d+x\d+)', ask('xdpyinfo')), ask('pactl', 'get-default-sink').strip()
        self.path, self.ffmpeg = path, None
        if not size: print("WARNING: can't record the screen (this needs X11 and xdpyinfo)", flush=True); return
        for sound in ([True, False] if sink else [False]):
            self.ffmpeg = subprocess.Popen(
                ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-thread_queue_size', '256', '-f', 'x11grab', '-framerate', '30',
                 '-video_size', size[1], '-i', os.environ.get('DISPLAY', ':0')]
                + (['-thread_queue_size', '1024', '-f', 'pulse', '-i', sink + '.monitor', '-c:a', 'aac', '-b:a', '160k'] if sound else [])
                + ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                   '-vf', 'crop=trunc(iw/2)*2:trunc(ih/2)*2', path],
                stderr=subprocess.DEVNULL, start_new_session=True)  # Ctrl+C must not reach it: close() ends it properly
            try: self.ffmpeg.wait(1)
            except subprocess.TimeoutExpired:  # still running: it works
                print('Recording the whole screen' + ('' if sound else ', without sound'), flush=True); return
        self.ffmpeg = None
        print("WARNING: can't record the screen", flush=True)

    def close(self):
        if not self.ffmpeg: return
        self.ffmpeg.send_signal(signal.SIGINT)
        try: self.ffmpeg.wait(15)
        except subprocess.TimeoutExpired: self.ffmpeg.kill()
        self.ffmpeg = None
        print(f'Recording of the screen: {self.path}', flush=True)


class Steady:
    """Is this still the same view? A broadcast cuts to the players, or something covers the video."""

    def __init__(self): self.seen, self.away = collections.deque(maxlen=v.SAMPLE_FPS), False

    def same(self, frame):
        small = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(int)
        # also against a second ago, because a view can fade slowly into another one
        if any((np.abs(small - old) > 20).mean() > CUT for old in list(self.seen)[:1] + list(self.seen)[-1:]):
            if not self.away: self.seen = collections.deque([self.seen[0]], v.SAMPLE_FPS)
            self.away = True
            return False
        self.seen.append(small); self.away = False
        return True


def ask_area():
    print('Drag a box around the video, with the whole board in it (right click cancels)...', flush=True)
    try: out = subprocess.run(['slop', '-f', '%x,%y,%w,%h'], capture_output=True, text=True)
    except FileNotFoundError: sys.exit('Install slop (sudo apt install slop), or use --area "x,y,w,h"')
    if out.returncode: sys.exit('Cancelled')
    time.sleep(.3)  # until the box is gone from the screen
    return out.stdout


class Source:
    """Reads the camera in its own thread, so that slow thinking never makes us miss pictures."""

    def __init__(self, name, start=0, record=None, area=None):
        self.file = not area and os.path.exists(name) and not name.startswith('/dev/')
        self.cap = Screen(area) if area else cv2.VideoCapture(int(name) if name.isdigit() else name)
        if name.isdigit():  # without MJPG many webcams only give 640x480
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        if not self.cap.isOpened(): sys.exit(f"Can't open {name}")
        self.start, self.record, self.writer = start, record, None
        self.frames, self.latest, self.dropped = queue.Queue(150), None, 0
        self.stop, self.done, self.wanted = threading.Event(), threading.Event(), False
        self.steady, self.tell = None, lambda away, t: None  # set when the game begins, only for a screen
        self.thread = threading.Thread(target=self.run, daemon=True); self.thread.start()

    def run(self):
        due, written, zero = 0, 0, None
        try:
            while not self.stop.is_set() and self.cap.grab():
                if self.file:
                    t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - self.start
                    if t < 0: continue
                    if zero is None: zero = time.monotonic() - t
                    time.sleep(max(0, zero + t - time.monotonic()))
                else:
                    if zero is None: zero = time.monotonic()
                    t = time.monotonic() - zero
                if t + 1e-6 < due: continue
                due = max(due + 1 / v.SAMPLE_FPS, t - 1 / v.SAMPLE_FPS)
                ok, frame = self.cap.retrieve()
                if not ok: continue
                if self.steady:
                    was, same = self.steady.away, self.steady.same(frame)
                    if self.steady.away != was: self.tell(self.steady.away, t)
                    if not same: continue
                self.latest = t, frame
                if self.wanted:
                    try: self.frames.put_nowait((t, frame))
                    except queue.Full: self.dropped += 1
                if self.record:
                    if self.writer is None:
                        self.writer = cv2.VideoWriter(self.record, cv2.VideoWriter_fourcc(*'mp4v'), v.SAMPLE_FPS,
                                                      frame.shape[1::-1])
                        if not self.writer.isOpened(): print("WARNING: can't record the video"); self.record = None
                    while self.record and written / v.SAMPLE_FPS <= t:  # repeat pictures if the camera was slow
                        self.writer.write(frame); written += 1
        finally:
            if self.writer: self.writer.release()
            if isinstance(self.cap, Screen): self.cap.release()
            self.done.set()

    def first(self):
        while self.latest is None:
            if self.done.is_set(): sys.exit('The camera gives no picture')
            time.sleep(.02)
        return self.latest[1]

    def read(self):
        """(second, frame), waiting for new ones, until the camera ends or stop is set"""
        self.wanted = True
        while True:
            try: yield self.frames.get(timeout=.2)
            except queue.Empty:
                if self.done.is_set(): return


def aim(source):
    """live picture, to place the camera before the corners are clicked"""
    title = 'Aim: the whole board visible, seen from the side. Then Done (or Enter)'
    places, button = {}, []
    frame = source.first()
    k = min(1, 1500 / frame.shape[1], 790 / frame.shape[0])
    v.open_window(title, v.with_buttons(cv2.resize(frame, None, fx=k, fy=k), [])[0])
    cv2.setMouseCallback(title, lambda e, x, y, *_: e == cv2.EVENT_LBUTTONDOWN and button.append(v.pressed(places, x, y)))
    while not source.stop.is_set():
        frame = source.first()
        k = min(1, 1500 / frame.shape[1], 790 / frame.shape[0])
        im, places = v.with_buttons(cv2.resize(frame, None, fx=k, fy=k), [('Done', True)])
        cv2.imshow(title, im)
        key = cv2.waitKey(30) & 255
        if key in (13, 10) or 'Done' in button: break
        if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1: sys.exit('Cancelled')
    cv2.destroyAllWindows()


class Scoresheet:
    """Turns the changing best guess into moves that are provisional, settled or corrected."""

    def __init__(self, start_board, say=print):
        self.start, self.say = start_board, say
        self.settled, self.guess, self.corrections, self.seconds = [], [], 0, []

    def names(self, moves):
        b, out = self.start.copy(), []
        for m in moves:
            out.append(f"{b.fullmove_number}{'.' if b.turn else '...'}{b.san(m)}"); b.push(m)
        return out

    def update(self, history):
        """True if the settled moves changed"""
        now, lines = history[-1]['t'][1], history[-1]['lines']
        best = lines[0]
        n = 0
        while n < len(best.moves) and now - history[best.when[n]]['t'][1] >= SETTLE: n += 1
        for l in lines:
            if l.score < best.score - MARGIN: break
            same = next((i for i, (a, b) in enumerate(zip(l.moves, best.moves)) if a != b), min(len(l.moves), len(best.moves)))
            n = min(n, same)
        self.guess = list(best.moves)
        return self.settle(self.guess[:n], now)

    def settle(self, new, now):
        old = self.settled
        same = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
        if same == len(new) and self.guess[:len(old)] == old: return False  # nothing new, nothing against
        names = self.names(new)
        if same < len(old):
            self.corrections += 1
            self.say(f'{v.clock(now):>6}  CORRECTION from {self.names(old)[same]}:')
        for name in names[same:]: self.say(f'{v.clock(now):>6}  {name}')
        self.seconds = self.seconds[:same] + [now] * (len(new) - same)
        self.settled = list(new)
        return True

    def provisional(self):
        return self.names(self.guess)[len(self.settled):] if self.guess[:len(self.settled)] == self.settled else self.names(self.guess)[-3:]


class BoardPage:
    """Shows the game at http://127.0.0.1:8771. The page asks for news three times a second."""

    def __init__(self, name, start, port=PORT):
        self.start, self.lock, self.moves = start, threading.Lock(), []
        self.state = dict(game=str(time.time_ns()), version=0, name=name, status='setup', note='', bad=False,
                          start=start.board_fen(), settled=0, moves=[])
        html = open(f'{BASE}/tools/live_board.html', encoding='utf-8').read()
        html = html.replace('/*PIECES*/{}', json.dumps(chess.svg.PIECES)).encode()
        page = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                # only this computer: other web pages must not read the game through a trick with names
                if self.headers.get('Host') not in (f'127.0.0.1:{port}', f'localhost:{port}'): return self.send(403)
                path, _, query = self.path.partition('?')
                if path == '/': return self.send(200, html, 'text/html; charset=utf-8')
                if path != '/state': return self.send(404)
                with page.lock: state = page.state
                if query == f"v={state['game']}.{state['version']}": return self.send(204)
                self.send(200, json.dumps(state).encode(), 'application/json')

            def send(self, code, body=b'', kind='text/plain'):
                self.send_response(code); self.send_header('Cache-Control', 'no-store')
                if code != 204: self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(body)))
                self.end_headers(); self.wfile.write(body)

            def log_message(self, *_): pass

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True
            def handle_error(self, *_): pass  # a closed browser tab is not worth a message in the terminal

        self.server = Server(('127.0.0.1', port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tell(self, **news):
        with self.lock:
            if any(self.state[k] != x for k, x in news.items()):
                self.state = {**self.state, **news, 'version': self.state['version'] + 1}

    def game(self, moves, settled, **news):
        same = next((i for i, (a, b) in enumerate(zip(self.moves, moves)) if a != b), min(len(self.moves), len(moves)))
        out, b = self.state['moves'][:same], self.start.copy()
        for m in moves[:same]: b.push(m)
        for m in moves[same:]:
            san = b.san(m); b.push(m); out.append(dict(san=san, uci=m.uci(), fen=b.board_fen()))
        self.moves = list(moves)
        self.tell(moves=out, settled=settled, **news)


def new_folder(name):
    """live/<name>_<date>_<time>/ for this run. It goes away again if nothing was written in it."""
    if os.path.basename(name) != name or name in ('', '.', '..'): sys.exit('--name is only a name, without folders')
    path = f"{BASE}/live/{name}_{time.strftime('%Y-%m-%d_%H%M%S')}"
    os.makedirs(path)

    def tidy():
        try: os.rmdir(path)  # only works on an empty folder
        except OSError: pass
    atexit.register(tidy)
    return path


def save(path, name, start, moves, info=None, doubt=.9):
    game = chess.pgn.Game()
    if start.board_fen() != chess.STARTING_BOARD_FEN: game.setup(start)
    game.headers['Event'] = name; game.headers['Date'] = time.strftime('%Y.%m.%d')
    node = game
    for i, m in enumerate(moves):
        b = node.board(); node = node.add_variation(m)
        if info and info[i]['sure'] < doubt:
            alt = b.san(info[i]['alt']) if info[i]['alt'] in b.legal_moves else 'no move'
            node.comments = [f"check {v.clock(info[i]['seen']['t'][0])}: {info[i]['sure']:.0%} sure, or {alt}"]
    if node.board().is_checkmate(): game.headers['Result'] = node.board().result()
    with open(path + '.new', 'w') as f: print(game, file=f)
    os.replace(path + '.new', path)  # a program reading the PGN never sees half a file


def wait_for_start(moments, view, board, say=lambda fit, square: None):
    """the first glimpse that shows the start position, and what the colours look like"""
    for m in moments:
        if m[3][view.board].mean() < .75: continue  # someone is still setting up the pieces
        try: colours, fit = v.begin(view, m[2], board)
        except SystemExit: continue    # white looks darker than black: not set up yet
        # A board after 1.e4 also fits well. Following it from there would lose the whole game, so ask
        # whether one piece more or less explains the picture better: 0 at the start, above 1 after a move.
        chance = np.log(.95 * colours.hist[:, colours.bins(m[2])] + 5e-5); chance[:, ~m[3]] = 0
        off, square = v.contradiction(view, chance, board)
        if fit >= FIT and off < 1: return m, colours
        say(fit, chess.square_name(square) if fit >= FIT else None)
    return None, None


def main():
    cv2.setNumThreads(2)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', nargs='?', default='0'); ap.add_argument('--corners')
    ap.add_argument('--name', default='game'); ap.add_argument('--start', type=float, default=0)
    ap.add_argument('--area'); ap.add_argument('--fen'); ap.add_argument('--record-screen', action='store_true')
    ap.add_argument('--no-video', action='store_true'); ap.add_argument('--no-board', action='store_true')
    ap.add_argument('--cores', type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    corners = None
    if a.corners:
        corners = json.load(open(a.corners)) if os.path.exists(a.corners) else [tuple(map(float, c.split(','))) for c in a.corners.split()]
        if len(corners) != 4: sys.exit('I need four corners: a1 h1 h8 a8')
    area = None
    if a.source == 'screen':
        area = [int(float(n)) for n in (a.area or ask_area()).split(',')]
        if len(area) != 4 or min(area[2:]) < 150: sys.exit('That box is too small: drag from one corner of the video to the other')
    folder = new_folder(a.name)
    a.name, stem = os.path.basename(folder), folder + '/game'
    workers = v.Workers(a.cores) if a.cores > 1 else None  # before anything starts a thread
    board, page = chess.Board(a.fen) if a.fen else chess.Board(), None
    if not a.no_board:
        try: page = BoardPage(a.name, board); print(f'Board: http://127.0.0.1:{PORT}', flush=True)
        except OSError: print(f'WARNING: no board page, because port {PORT} is in use (another game?)', flush=True)
    news = page.tell if page else lambda **_: None
    recorder = ScreenRecorder(stem + '_screen.mkv') if a.record_screen else None
    source = Source(a.source, a.start, None if a.no_video else stem + '.mkv', area)
    signal.signal(signal.SIGINT, lambda *_: source.stop.set())
    signal.signal(signal.SIGTERM, lambda *_: source.stop.set())
    try:
        if corners is None and not source.file and not area: aim(source)
        size = source.first().shape[1::-1]
        if corners is None: corners = v.click_corners(source.first())
        json.dump(corners, open(stem + '.corners.json', 'w'))
        view = v.View(corners, size)
        moments = v.glimpses(source.read(), view, EARLY)
        print('Waiting for the start position...', flush=True); news(status='waiting')

        def not_yet(fit, square):
            why = (f'something is different around {square}. Has the game already begun?' if square else
                   f'{fit:.0%} of the board looks right (it needs {FIT:.0%}). If the pieces are ready, '
                   'the corners are probably wrong.')
            print('  not yet: ' + why, flush=True); news(note='Not yet: ' + why)
        first, colours = wait_for_start(moments, view, board, not_yet)
        if first is None: sys.exit('Stopped before the start position was seen.')
        os.makedirs(stem + '_check', exist_ok=True)
        v.outline(view, source.latest[1], board, stem + '_check/setup.jpg')
        print(f'Ready: play! (Ctrl+C to stop. Moves go to {stem}.pgn)', flush=True)
        news(status='playing', note='')
        if area:
            def view_changed(away, t):
                text = 'the view changed: waiting for the board to come back' if away else 'the board is back'
                print(f"{chr(13) + chr(27) + '[K' if sys.stdout.isatty() else ''}{v.clock(t):>6}  ({text})", flush=True)
                news(note=text.capitalize() if away else '')
            source.tell, source.steady = view_changed, Steady()
        tty, sheet = sys.stdout.isatty(), Scoresheet(board, lambda s: print('\r\033[K' * sys.stdout.isatty() + s, flush=True))
        kept, warned = [None], [0]

        def tell(history):
            kept[0] = history
            before = sheet.corrections
            if sheet.update(history): save(stem + '.pgn', a.name, board, sheet.settled)
            if page:
                sure = next((i for i, (x, y) in enumerate(zip(sheet.settled, sheet.guess)) if x != y), min(len(sheet.settled), len(sheet.guess)))
                extra = dict(note=f'Corrected at {v.clock(history[-1]["t"][1])}: an earlier move was wrong') if sheet.corrections > before else {}
                page.game(sheet.guess, sure, **extra)
            if tty: print('\r\033[K        ' + ' '.join(m + '?' for m in sheet.provisional()), end='', flush=True)
            if source.dropped > warned[0]:
                warned[0] = source.dropped
                print(f'\nWARNING: this computer is too slow: {source.dropped} pictures skipped', flush=True)

        history = v.follow(first, moments, view, colours, board, tell, workers)
        if not source.stop.is_set() and not source.done.is_set():
            print('\nThe board fits no legal game any more: the game ended, or the camera or board moved.')
        line = history[-1]['lines'][0]
        info = v.confidence(line, history)
        save(stem + '.pgn', a.name, board, line.moves, info)
        doubtful = [n for n, o in zip(sheet.names(line.moves), info) if o['sure'] < .9]
        print(f'\n{len(line.moves)} half-moves, {sheet.corrections} corrections. Saved {stem}.pgn')
        if doubtful: print('To check:', ', '.join(doubtful))
        if page:
            page.game(line.moves, len(line.moves), status='finished', bad=bool(doubtful),
                      note='To check: ' + ', '.join(doubtful) if doubtful else '')
            time.sleep(1)  # so that an open page gets the end; it keeps working after we stop
    finally:
        source.stop.set(); source.thread.join(5)
        if recorder: recorder.close()
    if not a.no_video:
        print(f'To convert the recording again:\n  .venv/bin/python -I tools/video_to_pgn.py {shlex.quote(stem)}.mkv --start {first[0]:.1f}' + (f' --fen "{a.fen}"' if a.fen else ''))


if __name__ == '__main__':
    main()
