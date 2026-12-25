# crossplay-solver

Move finder for NYT Crossplay.

```
curl -sSLO https://raw.githubusercontent.com/mookiemc/crossplay-solver/main/crossplay_solver.py
python3 crossplay_solver.py board.txt RACK --top 10 [--defend 8] [--final 80] [--last-move]
                                   [--lookahead 100] [--playout 300 --margin 30]
```

`board.txt` is 15 lines of 15 characters: `.` empty, CAPITAL tile, lowercase blank.
See `example_board.txt`. The NWL2023 word list downloads on first run.

`--final N`: with `--defend`, a move that empties the bag is ranked with your own final play
counted. The unseen tiles are split into the opponent's rack and your draw, they make their
top-scoring reply, and you make your top-scoring play. Every split is tried when there are N or
fewer (default 80), otherwise a fixed sample of N. `--final 0` prices the leave instead.

`--last-move`: the bag is empty and your play ends the game (you emptied the bag and the
opponent has had their final turn), so moves rank by score alone.

`--lookahead N` (bag of 8 or more): after the defense check, each checked move is played three
turns deep over N deals. The opponent gets 7 unseen tiles and makes their top-scoring reply, you
draw your replacement tiles and make your top-scoring next play. Moves are listed by
net = score - their reply + your next play - turn cost. Every move meets the same deals, and each
line shows how far it is behind the top move with the standard error of that gap. It sets
`--defend 4` when `--defend` is not given.

`--screen N`, `--keep N`, `--slack X`: with more than `--keep` moves (default 6), the lookahead
plays every move for the first `--screen` deals (default 30), then finishes the deals for the best
`--keep`, the top move by value, every 7-tile play, and any move behind the leader by no more than
`--slack` (default 2) times the error of that gap. The rest are listed on one line. `--slack 0`
turns off the error rule. `--screen 0` plays all the deals for every move.

`--jobs N`: processes to use (default: one per processor core). Results are the same either way.

`--playout N` (bag of 1 to 20): after the defense check, each checked move is played out to the end
of the game over N deals. Both sides take their top-scoring play, except that a player empties the
bag when that costs at most `--empty-margin` points against their top play (default 15; -1 means
always take the top score). The end-of-game rule is played out: once the bag is empty, each player
gets one final turn, so the player who empties it gets the last turn. Moves are listed by
gain = your points from here on - theirs, or, with `--margin` (your score minus theirs now), by
chance to win. Each line also shows how often you get the last turn. It sets `--defend 8` when
`--defend` is not given. With the bag at 7, 300 deals on 9 moves take about 90 seconds on one core.
