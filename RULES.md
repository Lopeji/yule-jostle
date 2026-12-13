# Yule Jostle: Rules

Two players, **Frost** and **Holly**, crowd snowballs onto a snowy tree. Every
piece you put down shoves its neighbours aside. Line up three snowballs to turn
them into snowmen, then win with snowmen, or by stealing your opponent's bells.

## The tree

The tree stands on a 7×7 grid with its corners cut away in steps, leaving 37
squares. It rises in levels towards the middle:

```
   a b c d e f g
7      4 4 4      7
6    3 3 3 3 3    6
5  4 3 2 2 2 3 4  5
4  4 3 2 1 2 3 4  4
3  4 3 2 2 2 3 4  3
2    3 3 3 3 3    2
1      4 4 4      1
   a b c d e f g
```

Level 1 is the single top square, level 2 the eight squares around it, then
level 3, then level 4 at the foot. Levels only matter to bells. Snowballs and
snowmen treat the tree as one flat grid: they can be placed on any level and
pushed up or down freely. Anything pushed off the grid, or onto a cut-away
corner, falls off the tree.

## Pieces

Each player has:

- **8 snowballs.** They start in your supply.
- **8 snowmen.** They start out of play, and you earn them one at a time.
- **3 bells.** They start in your hand.

You always have exactly 8 pieces in play (snowballs and snowmen, on the tree
or in your supply). Bells are counted separately.

## A turn

1. **Hang a bell, if needed.** If none of your bells is on the tree, hang one
   from your hand on any empty level-2 square. If level 2 is full, use the next
   level down that has room. Hanging a bell moves nothing. Then carry on.
2. **Place** a snowball or a snowman from your supply on any empty square.
3. **Jostle.** The piece you placed pushes every piece next to it,
   orthogonally or diagonally, yours or your opponent's, one square directly
   away:
   - If that square is empty, the piece moves there.
   - If it is occupied, the piece stays put. Pushed pieces never push anything
     else.
   - If the piece would leave the tree, it is knocked off. A snowball or snowman
     goes back to its owner's supply. A bell goes back to its owner's hand if it
     is yours, and if it is your opponent's you capture it and keep it.
   - A **snowball cannot move a snowman.** A snowman moves anything.
   - A **bell can never be pushed up a level.** It can slide along its level,
     drop a level or fall off the tree, but a push that would lift it does
     nothing. So no bell ever reaches the top square.
   - A snowball pushed towards a bell is blocked. A **snowman pushed onto a
     bell scoops it up**: both leave the tree, the snowman goes back to its
     owner's supply, and the bell goes to the snowman's owner. That owner
     captures it if it was the opponent's bell, or simply takes it back if it
     was their own.
4. **Check for a win** (see below), now that every push is finished.
5. **Build or gather.** If three of your pieces (snowballs or snowmen, mixed
   or not) stand in a row horizontally, vertically or diagonally, you must
   take them off the tree. Every one of them goes back to your supply as a
   snowman: each snowball is retired from the game and swapped for a snowman
   from out of play, and each snowman simply returns.
   - With several rows, or four or more in a line, you choose one row of
     three. The rest stay.
   - If all 8 of your pieces are on the tree, you must also take one back.
     A snowball is swapped for a snowman; a snowman just returns. If you also
     have a row, you choose either the row or a single piece.

Then it is your opponent's turn.

## Winning

You win at once if, after your pushes:

- **three of your snowmen stand in a row** (pieces further along the line
  don't matter),
- **all 8 of your snowmen are on the tree**, or
- **you have captured all 3 of your opponent's bells.**

Your own rows are only checked at the end of your own turn. A row you push
your opponent into stays where it is. It only counts if it is still there at
the end of their next turn. So if one push gives both players three snowmen
in a row, the player who moved wins.

## Rulings

The rules above follow the published rules. The points below are where those
rules left something open, and this is how the engine settles it:

1. **The grid and its levels** were taken from the rulebook's pictures of the
   board.
2. **Levels are numbered from the top,** so bells hang on the ring of eight
   around the top square. If levels 2 and 3 are both full, the bell goes on
   the next level down that has room.
3. **Scoops are scored for the snowman's owner,** whoever made the push. So
   your move can hand your opponent a bell if you knock their snowman onto
   your bell.
4. **Win order.** The mover's wins are checked first: bells, then a row of
   snowmen, then all 8 snowmen. After those, the opponent's bell count is
   checked, since a scoop can complete their three captures during your turn.
   The all-8-snowmen win comes before the take-one-back step; otherwise it
   could never happen.
5. **Only one option?** If the end of your turn offers exactly one row and
   no single-piece choice, it is built automatically.
6. **A bell is never pushed onto another piece,** and only snowmen scoop.

## Engine-only settings

The published game has no draws. The engine has two safeguards, mainly for
computer-vs-computer play:

- **Turn limit.** An optional limit draws the game after a set number of
  turns. It is off by default.
- **Snowed in.** A player with nowhere to place draws the game. This can't
  happen on the standard tree.

## Notation

Files run a–g from left to right, ranks 1–7 from bottom to top.

| Move | Meaning |
| --- | --- |
| `bell c4` | hang your bell on c4 |
| `c3` | place a snowball on c3 |
| `c3+` | place a snowman on c3 |
| `build a3-c3` | take that row off the tree |
| `gather c3` | take the piece on c3 back |

In diagrams, Frost's pieces are `o` (snowball), `O` (snowman) and `f` (bell).
Holly's are `x`, `X` and `h`. `.` is an empty square and `-` is off the tree.
