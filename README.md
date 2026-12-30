# chess-video-to-pgn

Film a chess game on a normal board and get the PGN, live or from a video. No electronic board, no internet
connection, and no AI model that recognises the pieces.

![The real board above, the game as the program follows it below](docs/demo.gif)

## How it works

1. You click the four corners of the board once. From them, the program works out where the camera is.
2. So for any position it can predict which pixels should show a white piece, a black piece or an empty square,
   including pieces that hide others.
3. It compares the legal moves with the parts of the picture that hold still, so hands don't matter much.
4. It keeps the most believable versions of the game, and later pictures decide between them.

## Install

Needs Python 3.11 or newer. Made and tested on Linux.

```sh
git clone https://github.com/JulioMProyecto1/chess-video-to-pgn.git
cd chess-video-to-pgn
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## A game being played

```sh
.venv/bin/python -I tools/live_to_pgn.py --name my-game
```

1. Aim the camera so that the whole board is visible, and click Done.
2. Click the corners **a1, h1, h8, a8**, in that order, then Done. Click the corners of the 64 squares, not of the
   wooden rim.
3. Set up the pieces. It starts by itself when it sees the start position.
4. Open http://127.0.0.1:8771 to see the game on a board. A dashed outline means the move isn't settled yet.
5. Stop with Ctrl+C.

The moves are in `live/my-game.pgn`, updated during the game. The game is also recorded in `live/my-game.mkv`
(`--no-video` turns that off). Instead of the default camera you can give another camera number, or the `http://` or
`rtsp://` address of a stream.

## A video

```sh
.venv/bin/python -I tools/video_to_pgn.py game.mp4 --start 12.5
```

`--start` is a second at which the start position is on the board. This writes `game.pgn`, and `game_check/` with
pictures. Always look at `end.jpg`: if every letter is on the right piece, the game was almost certainly followed
correctly. Moves it isn't sure about are marked in the PGN.

All the options are at the top of each file, or use `--help`.

## Results so far

Tested on videos of two real tournament games, filmed from the side: 1 wrong move in about 200 half-moves, and it was
marked as doubtful. Replayed as if live, moves appeared after about 0.4 s and were settled after about 0.9 s
(typical times). Two games is a small test, so expect other boards and cameras to do better or worse.

## Limits

- The camera must not move or zoom, and the whole board must be visible.
- The game must be followed from its start position. For a video, `--fen` can give another one.
- Promotions are assumed to be queens.
- Film from the side or from high up. A low camera behind a player (about 35 degrees or less) gives mistakes, often
  without marking them, because pieces hide the squares behind them.
- White pieces with nearly the same colour as the light squares make it slower and less sure.

## Tests

```sh
# draws videos of games from a PGN file, converts them and compares (the file needs 60 games of more than 50 half-moves)
.venv/bin/python -I tools/video_to_pgn_test.py /tmp/fake-games 60 45 --pgn games.pgn

# replays a video as if it were live, and measures the delays
.venv/bin/python -I tools/live_to_pgn_test.py game.mp4 truth.pgn "x,y x,y x,y x,y"
```

The `--phone` test also needs `ffmpeg`.

## Credits and license

By Julio Mendez, written with the help of [Claude Code](https://claude.com/claude-code). Uses
[python-chess](https://github.com/niklasf/python-chess), [OpenCV](https://opencv.org) and [NumPy](https://numpy.org).

Licensed under the GNU GPL, version 3 or later: see [LICENSE](LICENSE).
