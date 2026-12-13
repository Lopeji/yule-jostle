# Yule Jostle — Rules

Two players, **Frost** and **Holly**, jostle snowballs around a snowy yard.
Line up three snowballs and they roll together into a snowman. Line up three
snowmen and you win.

## Setup (default settings)

- The yard is a **7×7** board. The centre square, **d4**, holds the **Tree**.
  Nothing can be placed on the Tree or pushed onto it, and it breaks any row
  that runs through it.
- Each player starts with **12 snowballs** in their supply. There are no
  snowmen at the start: you build them.
- Frost moves first.

## A turn

1. **Place** one piece from your supply, a snowball or a snowman, on any
   empty square.
2. **Jostle.** The piece you placed pushes every piece next to it
   (orthogonally or diagonally, yours or your opponent's) one square directly
   away from it:
   - If the square behind it is empty, the piece moves there.
   - If that square holds a piece or the Tree, the piece stays put. Pushes
     never chain.
   - If the piece would leave the board, it goes back to its owner's supply.
   - A snowball cannot push a snowman. A snowman pushes everything.
3. **Parade.** If you now have three of your snowmen in a row (horizontally,
   vertically or diagonally), you win.
4. **Build.** If you now have three of your snowballs in a row, they roll up
   into one snowman: the three snowballs leave the game and one snowman goes
   into your supply. If there are several such rows (including overlapping
   ones, such as four in a row), you choose one. The others stay on the
   board. A row with a snowman in it builds nothing.
   - If that was your **4th** snowman, you win with a **snowman family**.
5. **Gather.** If your supply is empty, take one of your pieces from the board
   back into your supply.

Then it is your opponent's turn.

## Fine print

- **Only the mover's rows count.** Rows are checked at the end of each turn,
  and only for the player who just moved. A row you push your opponent into
  stays on the board. It builds (or wins) at the end of their next turn if it
  is still there. So if one placement completes a parade for both players,
  the mover wins.
- **Snowballs get used up.** Each snowman costs three snowballs, so you can
  build at most four snowmen (12 ÷ 3). Building the 4th is the family win.
- **You always have a piece to place.** Your supply is never empty at the end
  of your turn (that is what Gather is for), and your opponent's moves can
  only add to it.
- **Snowed in.** If the player to move has no empty square, the game is a
  draw. This can't happen with the default settings, but it can on small
  custom boards.
- **Snowmelt.** If 200 turns pass without a winner, the game is a draw.

## Notation

Files run a–g from left to right, ranks 1–7 from bottom to top.

| Move | Meaning |
| --- | --- |
| `c3` | place a snowball on c3 |
| `c3+` | place a snowman on c3 |
| `build a1-c1` | choose which row of snowballs to roll up |
| `gather c3` | take your piece on c3 back into your supply |

In board diagrams, Frost's pieces are `o` (snowball) and `O` (snowman),
Holly's are `x` and `X`, the Tree is `^` and an empty square is `.`.

## Variants

Every number above is a setting in `Config`: board size, tree squares,
snowballs per player, row length (which is also the number of snowballs a
snowman costs), snowmen needed for a family, and the turn limit.
