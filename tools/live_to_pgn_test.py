"""How well does live_to_pgn.py keep up? Replays a video whose moves are known.

Usage: .venv/bin/python -I tools/live_to_pgn_test.py video.mp4 truth "x,y x,y x,y x,y" [--start S] [--end S]
  truth: a PGN, or the .truth.json of a fake game (then the corners can be "-").
It doesn't wait for real time to pass: it adds up when each picture would have arrived and how long
the thinking really took, so 10 minutes take about 2. Delays count from the first moment at which
the finished game shows the move, as in video_to_pgn.py.
"""
import argparse, importlib.util, json, os, statistics, sys, time
import chess, chess.pgn, cv2
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('live', f'{here}/live_to_pgn.py')
live = importlib.util.module_from_spec(spec); spec.loader.exec_module(live)
v = live.v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('truth'); ap.add_argument('corners')
    ap.add_argument('--start', type=float, default=0); ap.add_argument('--end', type=float); ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--cores', type=int, default=1)
    ap.add_argument('--settle', type=float, default=live.SETTLE, help='seconds before a move is settled')
    a = ap.parse_args(); live.SETTLE = a.settle
    workers = v.Workers(a.cores) if a.cores > 1 else None; cv2.setNumThreads(1)
    if a.truth.endswith('.json'):
        d = json.load(open(a.truth)); truth = [chess.Move.from_uci(m) for m in d['moves']]; a.corners = d['corners']
    else: truth = list(chess.pgn.read_game(open(a.truth)).mainline_moves())
    corners = [tuple(map(float, c.split(','))) for c in a.corners.split()]
    clock = dict(now=0., mark=0., t=0., lag=0.)

    def now(): return max(clock['now'], clock['t']) + time.perf_counter() - clock['mark']

    def frames():
        for t, f in v.read(a.video, a.start, a.end):
            if clock['mark']: clock['now'] = clock['stopped']
            clock['t'] = t; clock['lag'] = max(clock['lag'], clock['now'] - t); clock['mark'] = time.perf_counter()
            yield t, f
            clock['stopped'] = now()

    first_frame = next(v.read(a.video, a.start, None))[1]
    view, board = v.View(corners, first_frame.shape[1::-1]), chess.Board()
    moments = v.glimpses(frames(), view, live.EARLY)
    first, colours = live.wait_for_start(moments, view, board)
    if first is None: sys.exit(f'{os.path.basename(a.video)}: start position not found')
    sheet = live.Scoresheet(board, print if a.verbose else lambda s: None)
    shown, settled = [], []  # per half-move: (move, moment) since when it has been there without a break

    def track(log, moves):
        same = next((i for i, (x, y) in enumerate(zip(log, moves)) if x[0] != y), min(len(log), len(moves)))
        log[same:] = [(m, now()) for m in moves[same:]]

    def tell(history):
        sheet.update(history); track(shown, sheet.guess); track(settled, sheet.settled)

    history = v.follow(first, moments, view, colours, board, tell, workers)
    line = history[-1]['lines'][0]; info = v.confidence(line, history)
    same = next((i for i, (x, y) in enumerate(zip(line.moves, truth)) if x != y), min(len(line.moves), len(truth)))
    wrong = [sheet.names(line.moves)[i] for i, (x, y) in enumerate(zip(line.moves, truth)) if x != y]

    def delays(log):
        d = sorted(when - info[i]['seen']['t'][0] for i, (m, when) in enumerate(log) if i < len(line.moves) and m == line.moves[i])
        return f'{statistics.median(d):.1f} s typical, {d[int(.9 * (len(d) - 1))]:.1f} s for 9 in 10, {d[-1]:.1f} s worst' if d else 'none'
    print(f'{os.path.basename(a.video)}: {len(truth)} real moves, {len(line.moves)} found, first {same} right, wrong: {wrong or "none"}, '
          f'{sheet.corrections} corrections after settling\n   shown:   {delays(shown)}\n   settled: {delays(settled)}\n'
          f'   furthest behind the camera: {clock["lag"]:.1f} s')


if __name__ == '__main__':
    main()
