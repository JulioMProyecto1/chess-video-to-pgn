"""Let someone else try the live tool from the browser of their phone, with this computer doing the work.

Usage: .venv/bin/python -I tools/share_live.py [options]
  It prints an address. The visitor opens it on a phone and types a name, and their phone shows a code of four digits.
  They tell you the code (by chat, or in person), and you type it here. Nobody gets in without that.
  While it runs you can type:  a code   let that visitor in
                               n        refuse everybody who is waiting
                               stop ana   end the visit of Ana (or stop 2: of the visitor in place 2; stop all: of everybody)
                               q        stop everything (or Ctrl+C); the address stops working
Options: (none)         the address only works on your own Tailscale devices
         --public       the address works for anyone on the internet who has it (Tailscale Funnel)
         --local        only this computer, without Tailscale (for tests)
         --record       keep the pictures too, as a video. The page tells the visitor
         --visitors 3   how many people can be in at the same time
         --minutes 90   longest visit
         --cores 4      processor cores for each visitor, for comparing positions
Watch the games at http://127.0.0.1:8771.
Writes live/visitor-<name>_<date>_<time>/game.pgn for every game with moves in it (with --record also game.mkv,
game.corners.json and game_check/setup.jpg).

What a visitor can do: send small pictures of the board, and see and save their own game. Nothing they send is run,
or used as a file name, beyond a cleaned-up version of their name. The phone keeps the pictures until they have
arrived, so a short loss of connection doesn't lose moves. The game itself is followed by the code in video_to_pgn.py.
"""
import argparse, collections, hmac, http.server, importlib.util, json, math, os, re, secrets, signal, struct, subprocess, sys
import threading, time, unicodedata, urllib.parse
import chess, chess.svg, cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location('live_to_pgn', f'{BASE}/tools/live_to_pgn.py')
live = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(live)
v = live.v

PORT, OUTSIDE = 8772, 8443   # here, and at the Tailscale address (not 443: other things often use it)
PICTURE = 400                # width in pixels of the board area the phone sends (the tool works with 260)
MAX_WAITING = 5              # people waiting for permission at the same time
GONE = 30                    # seconds without a sign of life: no longer waiting
SILENCE = 90                 # seconds without a picture: the game is over
BACKLOG = 600                # pictures waiting to be looked at; more than this and the phone has to keep them
MAX_BODY = 3_000_000         # bytes in one message
MAX_PICTURE = 400_000        # bytes in one picture
MAX_CONNECTIONS = 60


class Refused(Exception):
    """what the visitor gets to read, with the HTTP status"""
    def __init__(self, status, text): super().__init__(text); self.status = status


def jpeg_size(data):
    """(width, height) from the header, so that a small file can't unpack into a gigantic picture"""
    i = 2
    if data[:2] != b'\xff\xd8': return None
    while i + 9 < len(data) and data[i] == 0xff:
        kind, length = data[i + 1], int.from_bytes(data[i + 2:i + 4], 'big')
        if 0xc0 <= kind <= 0xcf and kind not in (0xc4, 0xc8, 0xcc):
            return int.from_bytes(data[i + 7:i + 9], 'big'), int.from_bytes(data[i + 5:i + 7], 'big')
        i += 2 + length
    return None


class Guest:
    def __init__(self, name, code):
        self.name, self.code, self.token = name, code, secrets.token_urlsafe(24)
        self.phase, self.note, self.seen, self.since = 'waiting', '', time.monotonic(), None
        self.place = self.game = None


class Sheet(live.BoardPage):
    """what the board page shows of one game, without a web server of its own"""
    def __init__(self):
        self.start, self.lock, self.moves = chess.Board(), threading.Lock(), []
        self.state = dict(game='0', version=0, name='Nobody yet', status='setup', note='', bad=False,
                          start=self.start.board_fen(), settled=0, moves=[])


class Place:
    """Room for one visitor. The last game stays until the next one begins, because it may still be thinking."""
    def __init__(self, number, workers): self.number, self.workers, self.page, self.guest, self.game = number, workers, Sheet(), None, None


class Game(threading.Thread):
    """One game: takes the pictures of the phone and follows them, like main() of live_to_pgn.py."""

    def __init__(self, app, guest, corners, size):
        super().__init__(daemon=True)
        self.app, self.guest, self.place, self.page = app, guest, guest.place, guest.place.page
        self.pgn = self.folder = None
        self.waiting, self.more = collections.deque(), threading.Condition()
        self.next, self.time, self.ended, self.why = 0, -1., False, ''
        # the corners are in pixels of the phone's camera; we only ask for the part with the board, made smaller
        x0, y0, x1, y1 = v.View(corners, size).roi
        if x1 - x0 < 60 or y1 - y0 < 30: raise Refused(400, 'The board is too small in the picture. Move the phone closer.')
        k = min(1, PICTURE / (x1 - x0))
        self.size = round(size[0] * k), round(size[1] * k)
        kx, ky = self.size[0] / size[0], self.size[1] / size[1]
        self.corners = [(x * kx, y * ky) for x, y in corners]
        self.view = v.View(self.corners, self.size)
        x0, y0, x1, y1 = self.view.roi
        self.crop = dict(x=x0 / kx, y=y0 / ky, w=(x1 - x0) / kx, h=(y1 - y0) / ky, width=x1 - x0, height=y1 - y0)

    # ---- called by the web server
    def add(self, first, pictures):
        """Pictures are numbered, so one that is sent again after a lost answer is not counted twice."""
        with self.more:
            for n, (t, jpeg) in enumerate(pictures, first):
                if n < self.next: continue
                if n > self.next: raise Refused(409, 'Pictures are missing')
                if len(self.waiting) >= BACKLOG: break  # the phone will send the rest again
                if not (math.isfinite(t) and t > self.time): raise Refused(400, 'Bad time')
                if len(jpeg) > MAX_PICTURE or jpeg_size(jpeg) != (self.crop['width'], self.crop['height']): raise Refused(400, 'Bad picture')
                self.waiting.append((t, jpeg)); self.time = t; self.next += 1
            self.more.notify()

    def end(self, why=''):
        with self.more: self.ended, self.why = True, self.why or why; self.more.notify()

    def open(self):
        page, board = self.page, chess.Board()
        page.start, page.moves = board, []
        page.tell(game=str(time.time_ns()), name=self.guest.name, status='waiting', note='', bad=False,
                  start=board.board_fen(), settled=0, moves=[])
        self.start()

    # ---- the thread
    def frames(self):
        x0, y0, x1, y1 = self.view.roi
        writer = None
        try:
            zero, written = None, 0
            while True:
                with self.more:
                    if not self.waiting and not self.ended and not self.more.wait_for(lambda: self.waiting or self.ended, SILENCE):
                        self.ended, self.why = True, 'No pictures arrived any more, so the game was closed.'
                    if not self.waiting: return
                    t, jpeg = self.waiting.popleft()
                part = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if part is None or part.shape != (y1 - y0, x1 - x0, 3): continue
                if zero is None: zero = t
                t -= zero
                frame = np.zeros((self.size[1], self.size[0], 3), np.uint8); frame[y0:y1, x0:x1] = part
                self.latest = frame
                if self.app.a.record:
                    if writer is None: writer = cv2.VideoWriter(self.path('.mkv'), cv2.VideoWriter_fourcc(*'mp4v'), v.SAMPLE_FPS, self.size)
                    # as in live_to_pgn.py: repeat pictures if they were slow, but don't fill hours of silence
                    for _ in range(min(300, int(t * v.SAMPLE_FPS) + 1 - written)): writer.write(frame)
                    written = max(written, int(t * v.SAMPLE_FPS) + 1)
                yield t, frame
        finally:
            if writer: writer.release()

    def path(self, end):
        if not self.folder:
            plain = unicodedata.normalize('NFKD', self.guest.name).encode('ascii', 'ignore').decode()
            while not self.folder:
                try: self.folder = live.new_folder('visitor-' + (re.sub(r'[^A-Za-z0-9]+', '-', plain).strip('-').lower() or 'x'))
                except FileExistsError: time.sleep(.3)  # two visitors with the same name in the same second
        return self.folder + '/game' + end

    def run(self):
        page, broken = self.page, True
        try:
            self.follow(); broken = False
        except SystemExit as e: self.app.say(f'The game of {self.guest.name} stopped: {e}'); page.tell(status='finished', note=str(e), bad=True)
        except Exception as e:
            self.app.say(f'The game of {self.guest.name} stopped because of a mistake in the program: {e!r}')
            page.tell(status='finished', note='Something went wrong on the computer. Please start again.', bad=True)
        if broken: self.place.workers = None  # they may be in the middle of something: go on without them
        self.end()

    def follow(self):
        page, board, app = self.page, chess.Board(), self.app
        if app.a.record: json.dump(self.corners, open(self.path('.corners.json'), 'w'))

        def not_yet(fit, square):
            page.tell(note=f'Not yet: something is different around {square}. Has the game already begun?' if square else
                      f'Not yet: only {fit:.0%} of the board looks right. If all the pieces are ready, check the corners '
                      'and the side of White.')
        moments = v.glimpses(self.frames(), self.view, live.EARLY)
        first, colours = live.wait_for_start(moments, self.view, board, not_yet)
        if first is None: page.tell(status='finished', note=self.why or 'Stopped before the start position was seen.'); return
        if app.a.record:
            os.makedirs(self.path('_check'), exist_ok=True)
            v.outline(self.view, self.latest, board, self.path('_check/setup.jpg'))
        app.say(f'{self.guest.name} is playing. Watch at http://127.0.0.1:{live.PORT}/{self.place.number}/')
        page.tell(status='playing', note='')
        sheet = live.Scoresheet(board, lambda s: None)

        def write(moves, info=None):
            path = self.path('.pgn')
            live.save(path, os.path.basename(self.folder), board, moves, info)

        def tell(history):
            before = sheet.corrections
            if sheet.update(history): write(sheet.settled)
            sure = next((i for i, (x, y) in enumerate(zip(sheet.settled, sheet.guess)) if x != y), min(len(sheet.settled), len(sheet.guess)))
            extra = dict(note=f'Corrected at {v.clock(history[-1]["t"][1])}: an earlier move was wrong') if sheet.corrections > before else {}
            page.game(sheet.guess, sure, **extra)

        history = v.follow(first, moments, self.view, colours, board, tell, self.place.workers)
        line = history[-1]['lines'][0]; info = v.confidence(line, history)
        names = sheet.names(line.moves); doubtful = [n for n, o in zip(names, info) if o['sure'] < .9]
        note = self.why or ('' if self.ended else 'The board fits no legal game any more: the game ended, or the phone or the board moved.')
        if line.moves:
            write(line.moves, info)
            with open(self.path('.pgn')) as f: self.pgn = f.read()
            app.say(f'{self.guest.name}: {len(line.moves)} half-moves, saved in {self.folder}/' + (f' (to check: {", ".join(doubtful)})' if doubtful else ''))
        else: app.say(f'{self.guest.name}: no moves')
        if doubtful: note = (note + ' Not sure about: ' + ', '.join(doubtful)).strip()
        page.game(line.moves, len(line.moves), status='finished', note=note, bad=bool(doubtful))


class App:
    def __init__(self, a, workers, hosts):
        self.a, self.hosts, self.lock, self.guests = a, hosts, threading.RLock(), {}
        self.places = [Place(i, w) for i, w in enumerate(workers, 1)]
        html = open(f'{BASE}/tools/share_live.html', encoding='utf-8').read()
        self.html = html.replace('/*PIECES*/{}', json.dumps(chess.svg.PIECES)).replace('/*RECORD*/false', json.dumps(a.record)).encode()

    def say(self, text): print(text, flush=True)

    def inside_now(self): return [p.guest for p in self.places if p.guest]

    def overview(self):
        """for the list of games on this computer"""
        out = []
        with self.lock:
            for p in self.places:
                game, news = p.guest and p.guest.game, p.page.state
                out.append(dict(place=p.number, name=p.guest.name if p.guest else '', status=news['status'] if game else 'setup' if p.guest else 'free',
                                moves=[m['san'] for m in news['moves']] if game else [], board=p.game is not None))
        return out

    # ---- what visitors ask for
    def join(self, data):
        name = data.get('name')
        if not isinstance(name, str): raise Refused(400, 'Type your name')
        name = re.sub(r'[^\w .-]|_', '', name[:200])[:24].strip()  # also keeps control characters out of the terminal
        if not name: raise Refused(400, 'Type your name')
        with self.lock:
            self.tidy()
            waiting = [g for g in self.guests.values() if g.phase == 'waiting']
            if len(waiting) >= MAX_WAITING: raise Refused(429, 'Too many people are waiting. Try again in a few minutes.')
            taken = {g.code for g in waiting}
            while (code := f'{secrets.randbelow(10000):04d}') in taken: pass
            g = Guest(name, code); self.guests[g.token] = g
        self.say(f'\a\n{name} wants to connect. Ask them for the code on their phone and type it here (n = refuse):')
        return dict(token=g.token, code=code)

    def guest(self, token):
        with self.lock:
            self.tidy()
            g = next((g for t, g in self.guests.items() if hmac.compare_digest(t.encode(), token.encode('utf-8', 'replace'))), None)
            if not g: raise Refused(403, 'Your visit is over. Load the page again to ask for a new one.')
            g.seen = time.monotonic()
            return g

    def inside(self, token):
        g = self.guest(token)
        if g.phase != 'in': raise Refused(403, 'You need permission first')
        return g

    def tidy(self):
        now = time.monotonic()
        for t, g in list(self.guests.items()):
            if g.phase == 'in':
                if now - g.since > self.a.minutes * 60: self.leave(g, 'The time of this visit is over.')
                elif now - g.seen > SILENCE + 60: self.leave(g, 'Connection lost.')
            elif now - g.seen > GONE:
                del self.guests[t]
                if g.phase == 'waiting': self.say(f'{g.name} stopped waiting.')

    def state(self, g, version=''):
        out = dict(phase=g.phase, note=g.note)
        if g.phase == 'waiting': out.update(code=g.code, busy=all(p.guest for p in self.places))
        if g.phase == 'in':
            game, news = g.game, g.place.page.state
            out['playing'] = game is not None
            if game:
                out['next'] = game.next
                mark = f"{news['game']}.{news['version']}.{int(bool(game.pgn))}"
                if mark != version: out.update(news=news, version=mark, pgn=game.pgn if news['status'] == 'finished' else None)
        return out

    def corners(self, g, data):
        try:
            size = int(data['width']), int(data['height'])
            corners = [(float(x), float(y)) for x, y in data['corners']]
        except (KeyError, TypeError, ValueError, OverflowError): raise Refused(400, 'Bad corners')
        if len(corners) != 4 or not all(160 <= s <= 5000 for s in size): raise Refused(400, 'Bad corners')
        if not all(math.isfinite(c) and -.2 * s <= c <= 1.2 * s for p in corners for c, s in zip(p, size)): raise Refused(400, 'Bad corners')
        turns = [(bx - ax) * (cy - by) - (by - ay) * (cx - bx) for (ax, ay), (bx, by), (cx, cy) in
                 zip(corners, corners[1:] + corners[:1], corners[2:] + corners[:2])]
        if max(turns) >= 0 or -sum(turns) / 4 < .01 * size[0] * size[1]: raise Refused(400, 'These corners make no sense. Drag each one to a corner of the board.')
        with self.lock:
            place = g.place
            old = place and place.game  # perhaps of the visitor before
            if old: old.end('Started again.')
        if old: old.join(20)
        if old and old.is_alive(): raise Refused(503, 'The computer is still busy with the last game. Try again.')
        if g.phase != 'in': raise Refused(403, 'You need permission first')
        try: game = Game(self, g, corners, size)
        except (SystemExit, cv2.error, ValueError, FloatingPointError, ZeroDivisionError):
            raise Refused(400, 'These corners make no sense. Drag each one to a corner of the board.')
        with self.lock:
            if g.phase != 'in' or place.game is not old: raise Refused(409, 'Try again')
            place.game = g.game = game; game.open()
        return dict(crop=game.crop)

    def pictures(self, g, first, body):
        game, out, i = g.game, [], 0
        if not game: raise Refused(409, 'No game')
        while i < len(body):
            if i + 12 > len(body): raise Refused(400, 'Bad message')
            t, n = struct.unpack_from('<dI', body, i); i += 12
            if n > len(body) - i: raise Refused(400, 'Bad message')
            out.append((t, body[i:i + n])); i += n
        if not game.ended: game.add(first, out)

    # ---- what you type
    def leave(self, g, why):
        with self.lock:
            if g.phase != 'in': return
            g.phase, g.note, g.place.guest = 'out', why, None
            if g.game: g.game.end(why)
            self.say(f'{g.name} is out. {why}')

    def stop(self, who):
        inside = self.inside_now()
        if who == 'all' or (not who and len(inside) == 1): chosen = inside
        elif who.isdecimal(): chosen = [g for g in inside if str(g.place.number) == who]
        else: chosen = [g for g in inside if g.name.lower() == who] or [g for g in inside if who and g.name.lower().startswith(who)]
        if len(chosen) > 1 and who != 'all' or inside and not chosen:
            self.say('Which one? ' + ', '.join(f'stop {g.place.number} ({g.name})' for g in inside) + ', or stop all')
        elif not inside: self.say('Nobody is connected.')
        else:
            for g in chosen: self.leave(g, 'The visit was ended.')

    def command(self, text):
        with self.lock:
            self.tidy()
            waiting = [g for g in self.guests.values() if g.phase == 'waiting']
            if text.split()[:1] == ['stop']: self.stop(' '.join(text.split()[1:]))
            elif text == 'n':
                for g in waiting: g.phase, g.note = 'out', 'Not this time, sorry.'
                self.say(f'Refused: {", ".join(g.name for g in waiting)}' if waiting else 'Nobody is waiting.')
            elif re.fullmatch(r'\d{4}', text):
                g = next((g for g in waiting if g.code == text), None)
                place = next((p for p in self.places if not p.guest), None)
                if not g: self.say('Nobody who is waiting has that code.')
                elif not place: self.say('All places are taken. First end a visit: ' + ', '.join(f'stop {x.place.number} ({x.name})' for x in self.inside_now()))
                else:
                    g.phase, g.since, g.place, place.guest = 'in', time.monotonic(), place, g
                    self.say(f'{g.name} is in, in place {place.number} of {len(self.places)}. "stop {place.number}" ends the visit.')
            elif text: self.say('Type a code of four digits, n (refuse), stop and a name, or q.')


LIST = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,">
<title>Games now</title><style>body{margin:0 auto;max-width:760px;padding:20px;background:#1d2125;color:#e6e8ea;font:17px/1.45 system-ui,sans-serif}h1{font-size:22px}
a,div.p{display:block;background:#282d33;border:1px solid #3a4149;border-radius:8px;padding:12px 16px;margin:10px 0;color:inherit;text-decoration:none}a:hover{border-color:#6cb2e8}
a:focus-visible{outline:2px solid #6cb2e8}b{margin-right:10px}span{color:#a3abb3}.playing span{color:#7cc47f}p{margin:4px 0 0;color:#a3abb3;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}</style></head>
<body><h1>Games now</h1><div id="l"></div><script>
const W={free:'Free',setup:'Setting up',waiting:'Looking for the start position',playing:'\u25cf Playing',finished:'Finished'};let was='';
async function go(){let d;try{d=await(await fetch('list')).text()}catch{d='[]'}if(d!=was){was=d;const l=document.getElementById('l'),x=JSON.parse(d);l.replaceChildren(...x.map(g=>{
const e=document.createElement(g.board?'a':'div'),b=document.createElement('b'),s=document.createElement('span'),p=document.createElement('p');e.className='p '+g.status;if(g.board)e.href=g.place+'/';
b.textContent=g.place+'. '+(g.name||'\u2013');s.textContent=W[g.status];p.textContent=g.moves.map((m,i)=>(i%2?'':i/2+1+'. ')+m).slice(-10).join(' ');e.append(b,s,p);return e}));if(!x.length)l.textContent='share_live.py is not running.'}
setTimeout(go,1000)}go()</script></body></html>""".encode()


def board_server(app):
    """http://127.0.0.1:8771, only for this computer: the list of games, and every game on the board page of the live tool"""
    html = open(f'{BASE}/tools/live_board.html', encoding='utf-8').read()
    assert "fetch('/state" in html
    html = html.replace("fetch('/state", "fetch('state").replace('/*PIECES*/{}', json.dumps(chess.svg.PIECES)).encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get('Host') not in (f'127.0.0.1:{live.PORT}', f'localhost:{live.PORT}'): return self.send(403)
            path, _, query = self.path.partition('?')
            if path == '/': return self.send(200, LIST, 'text/html; charset=utf-8')
            if path == '/list': return self.send(200, json.dumps(app.overview()).encode(), 'application/json')
            m = re.fullmatch(r'/(\d{1,3})/(state)?', path)
            if not m or not 1 <= int(m[1]) <= len(app.places): return self.send(404)
            if not m[2]: return self.send(200, html, 'text/html; charset=utf-8')
            state = app.places[int(m[1]) - 1].page.state
            if query == f"v={state['game']}.{state['version']}": return self.send(204)
            self.send(200, json.dumps(state).encode(), 'application/json')

        def send(self, code, body=b'', kind='text/plain'):
            self.send_response(code); self.send_header('Cache-Control', 'no-store')
            if code != 204: self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def log_message(self, *_): pass

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        def handle_error(self, *_): pass
    return Server(('127.0.0.1', live.PORT), Handler)


def web_server(app):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version, timeout = 'HTTP/1.1', 40

        def do_GET(self): self.answer(self.get)
        def do_POST(self): self.answer(self.post)

        def answer(self, what):
            try:
                if self.headers.get('Host', '').lower() not in app.hosts: raise Refused(403, 'Wrong address')
                self.path, _, query = self.path.partition('?')
                what({k: x[0] for k, x in urllib.parse.parse_qs(query[:300]).items()})
            except Refused as e:
                self.close_connection = True  # part of the message may not have been read
                self.send(e.status, json.dumps(dict(error=str(e))).encode())
            except (ConnectionError, TimeoutError): self.close_connection = True

        def get(self, query):
            if self.path == '/': return self.send(200, app.html, 'text/html; charset=utf-8')
            if self.path == '/state': return self.reply(app.state(app.guest(self.key()), query.get('v', '')))
            raise Refused(404, 'Not found')

        def post(self, query):
            limit = MAX_BODY if self.path == '/pictures' else 4000
            size = self.headers.get('Content-Length', '')
            if not re.fullmatch(r'\d{1,9}', size) or int(size) > limit: raise Refused(413, 'Too big')
            if self.path == '/join': return self.reply(app.join(self.data(int(size))))
            g = app.inside(self.key())  # before reading anything big
            if self.path == '/pictures':
                first = query.get('first', '')
                if not re.fullmatch(r'\d{1,9}', first): raise Refused(400, 'Bad message')
                app.pictures(g, int(first), self.rfile.read(int(size)))
            elif self.path == '/corners': return self.reply(app.corners(g, self.data(int(size))))
            elif self.path == '/finish':
                self.data(int(size))
                if g.game: g.game.end()
            else: raise Refused(404, 'Not found')
            self.reply(app.state(g, query.get('v', '')))

        def key(self): return self.headers.get('X-Key', '')  # a header of our own: other web sites can't send it

        def data(self, size):
            try: data = json.loads(self.rfile.read(size))
            except (ValueError, RecursionError): data = None
            if not isinstance(data, dict): raise Refused(400, 'Bad message')
            return data

        def reply(self, data): self.send(200, json.dumps(data).encode())

        def send(self, code, body, kind='application/json'):
            self.send_response(code)
            for k, x in {'Content-Type': kind, 'Content-Length': str(len(body)), 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
                         'Referrer-Policy': 'no-referrer', 'Permissions-Policy': 'camera=(self), microphone=()',
                         'Content-Security-Policy': "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
                                                    "img-src data: blob:; media-src blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"}.items():
                self.send_header(k, x)
            if self.close_connection: self.send_header('Connection', 'close')
            self.end_headers(); self.wfile.write(body)

        def version_string(self): return 'chess'
        def log_message(self, *_): pass

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads, room = True, threading.BoundedSemaphore(MAX_CONNECTIONS)
        def handle_error(self, *_): pass
        def process_request(self, request, address):
            if not self.room.acquire(blocking=False): return self.shutdown_request(request)
            super().process_request(request, address)
        def process_request_thread(self, request, address):
            try: super().process_request_thread(request, address)
            finally: self.room.release()

    return Server(('127.0.0.1', PORT), Handler)


def tailscale(*args):
    try: return json.loads(subprocess.run(['tailscale', *args, '--json'], capture_output=True, text=True, timeout=10).stdout or '{}')
    except (OSError, ValueError, subprocess.TimeoutExpired): sys.exit("Tailscale doesn't answer. Is it running? (--local works without it)")


def main():
    cv2.setNumThreads(2)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--public', action='store_true'); ap.add_argument('--local', action='store_true')
    ap.add_argument('--record', action='store_true'); ap.add_argument('--minutes', type=float, default=90)
    ap.add_argument('--visitors', type=int, default=3); ap.add_argument('--cores', type=int)
    a = ap.parse_args()
    if not 1 <= a.visitors <= 20: sys.exit('--visitors must be 1 to 20')
    if a.cores is None: a.cores = max(1, min(4, (os.cpu_count() or 1) // a.visitors))
    if a.public and a.local: sys.exit('--public or --local, not both')
    hosts, url, tunnel = {f'127.0.0.1:{PORT}', f'localhost:{PORT}'}, f'http://127.0.0.1:{PORT}', None
    if not a.local:
        host = ((tailscale('status').get('Self') or {}).get('DNSName') or '').rstrip('.').lower()
        if not host: sys.exit('Tailscale has no name for this computer. Are you logged in?')
        if f':{OUTSIDE}"' in json.dumps(tailscale('serve', 'status')): sys.exit(f'Tailscale already uses port {OUTSIDE} for something else')
        hosts.add(f'{host}:{OUTSIDE}'); url = f'https://{host}:{OUTSIDE}'
    workers = [v.Workers(a.cores) if a.cores > 1 else None for _ in range(a.visitors)]  # before anything starts a thread
    try: app = App(a, workers, hosts); server, boards = web_server(app), board_server(app)
    except OSError: sys.exit(f'Port {live.PORT} or {PORT} is in use. Is this or the live tool already running?')
    for s in (server, boards): threading.Thread(target=s.serve_forever, daemon=True).start()

    def stop(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGHUP, stop)
    try:
        if not a.local:
            # not --bg: this way Tailscale forgets the address when this program ends
            tunnel = subprocess.Popen(['tailscale', 'funnel' if a.public else 'serve', f'--https={OUTSIDE}', f'http://127.0.0.1:{PORT}'],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            for _ in range(40):
                if tunnel.poll() is not None: sys.exit('Tailscale refused:\n' + tunnel.stdout.read())
                if f':{OUTSIDE}"' in json.dumps(tailscale('serve', 'status')): break
                time.sleep(.25)
            else: print('WARNING: Tailscale is slow, or it waits for something:', flush=True); os.set_blocking(tunnel.stdout.fileno(), False); print(tunnel.stdout.read() or '')
        print(f'Address for the phone: {url}\n' + ('ANYONE on the internet with this address can ask to connect.' if a.public else
              'Only this computer.' if a.local else 'Only for your own Tailscale devices.') +
              (' The pictures are RECORDED.' if a.record else '') + f'\nRoom for {a.visitors}. Watch at http://127.0.0.1:{live.PORT}\nWaiting for visitors. q stops everything.', flush=True)
        while (text := sys.stdin.readline()):
            if text.strip().lower() == 'q': break
            app.command(text.strip().lower())
        else:
            while True:  # no keyboard: until it is stopped
                time.sleep(1)
                with app.lock: app.tidy()
    except KeyboardInterrupt: pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        with app.lock:
            for g in app.inside_now(): app.leave(g, 'The computer stopped.')
        until = time.monotonic() + 20
        for p in app.places:
            if p.game: p.game.join(max(0, until - time.monotonic()))
        time.sleep(1)  # the phone gets to hear it
        if tunnel and tunnel.poll() is None:
            tunnel.send_signal(signal.SIGINT)
            try: tunnel.wait(5)
            except subprocess.TimeoutExpired: tunnel.kill()
        print('Stopped.' + ('' if a.local else ' The address no longer works.'), flush=True)


if __name__ == '__main__':
    main()
