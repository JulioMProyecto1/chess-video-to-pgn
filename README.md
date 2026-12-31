# chess-video-to-pgn

Film a chess game on a normal board and get the PGN, live or from a video. No electronic board, no internet
connection, and no AI model that recognises the pieces.

![The real board above, the game as the program follows it below](docs/demo.gif)

It also works on your screen: a real board in a video or broadcast that is playing, or a normal flat board such as
Lichess or chess.com.

| What you have | Use |
| --- | --- |
| A camera pointed at a real board | `tools/live_to_pgn.py` |
| A video file of a real board | `tools/video_to_pgn.py` |
| A video or broadcast of a real board, playing on your screen | `tools/live_to_pgn.py screen` |
| A flat board on your screen, or a recording of one | `tools/screen_to_pgn.py` |
| Somebody else with a phone and a real board | `tools/share_live.py` |

## How it works

For a real board:

1. You click the four corners of the board once. From them, the program works out where the camera is.
2. So for any position it can predict which pixels should show a white piece, a black piece or an empty square,
   including pieces that hide others.
3. It compares the legal moves with the parts of the picture that hold still, so hands don't matter much.
4. It keeps the most believable versions of the game, and later pictures decide between them.

## Install

Needs Python 3.11 or newer. Made and tested on Linux. The tools that look at the screen need X11 (not Wayland) and
`ffmpeg`, `slop` and `xdpyinfo` (on Debian and Ubuntu: `sudo apt install ffmpeg slop x11-utils`).

```sh
git clone https://github.com/JulioMProyecto1/chess-video-to-pgn.git
cd chess-video-to-pgn
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## A game being played

```sh
.venv/bin/python -I tools/live_to_pgn.py
```

1. Aim the camera so that the whole board is visible, and click Done.
2. Click the corners **a1, h1, h8, a8**, in that order, then Done. Click the corners of the 64 squares, not of the
   wooden rim.
3. Set up the pieces. It starts by itself when it sees the start position.
4. Open http://127.0.0.1:8771 to see the game on a board. A dashed outline means the move isn't settled yet.
5. Stop with Ctrl+C.

Every run gets its own folder, such as `live/game_2026-12-30_213015/`. The moves are in `game.pgn`, updated during the
game, and the recording is in `game.mkv` (`--no-video` turns that off). With `--name club` the folder's name begins with
`club` instead of `game`. If neither the camera nor the board has moved since an earlier game, `--corners` with the
`game.corners.json` of that game saves you the clicking.

Instead of the default camera you can give another camera number, or the `http://` or `rtsp://` address of a stream.

## A video

```sh
.venv/bin/python -I tools/video_to_pgn.py game.mp4 --start 12.5
```

`--start` is a second at which the start position is on the board. This writes `game.pgn`, and `game_check/` with
pictures. Always look at `end.jpg`: if every letter is on the right piece, the game was almost certainly followed
correctly. Moves it isn't sure about are marked in the PGN.

## A real board in a video on your screen

```sh
.venv/bin/python -I tools/live_to_pgn.py screen
```

1. Pause the video at the start position, with the camera steady.
2. Drag a box around the video, then click the corners a1, h1, h8, a8, and Done.
3. When it says "Ready: play!", play the video. Stop with Ctrl+C.

To begin in the middle of a game, pause there and add `--fen "<FEN>"` with that position. If the broadcast cuts to
the players, it waits until the same view of the board is back. Keep the video visible, with nothing over it.

## A flat board on your screen

```sh
.venv/bin/python -I tools/screen_to_pgn.py              # follow it live
.venv/bin/python -I tools/screen_to_pgn.py video.mp4    # or convert a recording
```

Drag a box around the 64 squares. It learns what the pieces look like from the start position, so it doesn't depend on
one site or piece style, and it knows underpromotions. When somebody goes back and tries other moves, they become
variations. A new start position begins a new game in the same PGN. The board must not move, change size or be covered.
Following it live also makes a new folder in `live/` for every run.

Please follow the fair play rules of the site you play on.

With both tools, `--record-screen` also records the whole screen, with the sound of the computer, in
`game_screen.mkv` in the folder of that run. Other windows and notifications are recorded too.

## Letting other people use it from their phone

```sh
.venv/bin/python -I tools/share_live.py             # only your own devices, through Tailscale
.venv/bin/python -I tools/share_live.py --public    # anyone on the internet who has the link
```

Your visitors open a link in the browser of their phone, point it at a real board and see the moves while they play. They
install nothing: your computer does the work. The page is in English and Spanish.

This needs [Tailscale](https://tailscale.com) on your computer, with HTTPS certificates turned on, and
[Funnel](https://tailscale.com/kb/1223/funnel) for `--public`. Use `--local` to try it without Tailscale, on the same
computer.

1. Start it and send the address it prints.
2. The visitor types a name, and their phone shows a code of four digits. They tell you the code, and you type it in the
   terminal. Nobody gets in without that.
3. They fix the phone, drag four circles to the corners of the board, show where White sits, and play.
4. At the end they can save or share the PGN. You have it too, in `live/visitor-<name>_<date>_<time>/`.

Up to 3 visitors can play at the same time (`--visitors 5` for more). See their games at http://127.0.0.1:8771. In the
terminal, `stop ana` ends the visit of Ana, `n` refuses everybody who is waiting, and `q` stops everything, including the
address.

The phone sends small pictures of the board, about 250 KB per second, and keeps them while there is no connection. Your
computer doesn't keep them, unless you start it with `--record`; the page tells the visitor which of the two it is. With
`--public`, strangers can find the address and ask to connect, so stop the tool when you don't need it.

All the options are at the top of each file, or use `--help`.

## Results so far

Tested on videos of two real tournament games, filmed from the side: 1 wrong move in about 200 half-moves, and it was
marked as doubtful. Replayed as if live, moves appeared after about 0.4 s and were settled after about 0.9 s
(typical times). Two games is a small test, so expect other boards and cameras to do better or worse.

Parts of the same two videos, playing on a screen and followed live: every move was right, except a last one that was
cut off halfway and was marked as doubtful.

Visitors: tried with one real Android phone, and with up to 6 simulated phones sending recorded games at the same time. On a
laptop with an Intel Core Ultra 7 155H every move was right, and with 6 games the moves appeared at most 0.9 s later than
with one. iPhones haven't been tried.

Flat boards: one game of 51 half-moves played through on Lichess and on chess.com was right on both, and so were all
the made-up recordings of the test below.

## Limits

For a real board:

- The camera must not move or zoom, and the whole board must be visible.
- The game must be followed from its start position, or from another one that you give with `--fen`.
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

# draws screen recordings of games, converts them and compares. The drawings of the pieces come from Scid
.venv/bin/python -I tools/screen_to_pgn_test.py /tmp/fake-screens --pgn games.pgn --pieces scid/img/pieces
```

The `--phone` test and the screen test also need `ffmpeg`.

## Credits and license

By Julio Mendez, written with the help of [Claude Code](https://claude.com/claude-code). Uses
[python-chess](https://github.com/niklasf/python-chess), [OpenCV](https://opencv.org) and [NumPy](https://numpy.org).

Licensed under the GNU GPL, version 3 or later: see [LICENSE](LICENSE).
