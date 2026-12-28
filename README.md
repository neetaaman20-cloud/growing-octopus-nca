# Growing a Pixel Octopus from One Pixel 🐙

One purple pixel. No drawing code, no coordinates, no central controller.
After 48 steps it has grown into an octopus — and if you cut the bottom
half off, it grows its tentacles back.

![Seed cell growing into an octopus, being cut in half, and regrowing](assets/output.svg)

This is a **neural cellular automaton (NCA)**: a grid of cells where every
cell runs the *same* tiny neural network (only 2,364 parameters total) and
can only see itself and its immediate neighbours. The network is trained,
in plain NumPy with hand-written backpropagation — no PyTorch.

## How it works, simply

Each cell in the 16×16 grid stores 12 numbers: red, green, blue, alpha
(how "alive" it is), and 8 hidden numbers that act as the cell's private
notebook. Every step, each cell:

1. **Senses its neighbourhood** — its own 12 numbers plus Sobel X and
   Sobel Y edge-detector values for each channel (36 numbers total).
   Sobel filters let a cell feel "I am on the left edge of the body"
   without ever being told its coordinates.
2. **Runs the shared network** — 36 → 48 hidden units (ReLU) → a *change*
   to its 12 numbers.
3. **Updates randomly** — each cell applies its change with probability
   ½, like real cells not dividing in lockstep. This makes growth robust
   instead of depending on exact timing.
4. **Stays alive only near life** — a cell survives only if it or a
   neighbour has alpha > 0.1, so growth spreads one cell at a time from
   living tissue and nothing teleports into empty space.

Nobody tells a cell "you are a tentacle cell." The tentacles, eyes and
regrowth all emerge because the shared rule was trained to make the whole
grid match the target picture.

## How it was trained (the honest version)

- The target octopus is drawn by hand as ASCII art in the code
  (`TARGET_ROWS`). The model never sees the drawing — only a loss score
  for how far its current picture is from the target.
- Training backpropagates through 20–36 growth steps at a time
  (backpropagation through time), with gradients derived and written by
  hand in NumPy. The script even includes a 5-line mathematical check
  that the trickiest gradient (the Sobel "perception" reverse) is exact.
- A **pool** of 128 half-grown grids is reused across training rounds, so
  the model practises finishing and *maintaining* an octopus, not just
  starting one. The worst grid in each batch is replaced with a fresh
  single seed cell.
- **Regrowth is trained, not magic:** after the first quarter of training,
  the best grid in each batch gets damaged — either the bottom half is
  cut off (the same cut shown in the figure) or a circular hole is
  punched in it — and the loss asks for a whole octopus again.
- Small details need help: mistakes on the tentacles and eyes count
  4–6× more in the loss. Without that, the model grows a purple blob
  with no legs (ask me how I know).

This follows the approach of Mordvintsev et al.,
["Growing Neural Cellular Automata"](https://distill.pub/2020/growing-ca/)
(Distill, 2020), scaled down to a 16×16 grid so it trains on a laptop CPU.

## Run it

```bash
pip install numpy matplotlib
python3 growing_octopus.py
```

It trains from scratch every run (fixed random seed, so you get the same
octopus), prints progress every 100 iterations, and saves the figure to
`assets/output.png` and `assets/output.svg`.

## Real result

From an actual run of this exact script:

- **Runtime:** 98 seconds on CPU (800 training iterations)
- **Grown shape match:** IoU **0.960** averaged over 10 random runs
  (IoU = overlap between the grown shape and the target; 1.0 is perfect)
- **Regrown after being cut in half:** IoU **0.965** averaged over the
  same 10 runs
- The octopus in the figure above scored 0.950 grown and 0.957 regrown

It is not pixel-perfect — the head is a little wider than the target and
the eyes are softer than drawn — but the four tentacles, the gaps between
them, and the regrowth after amputation are all really there, grown from
one cell by one shared rule.

## Try it yourself

Edit `TARGET_ROWS` in `growing_octopus.py` to draw something else
(a simple blobby shape works best), or change `SEED` and watch a
slightly different octopus grow. Increasing `HIDDEN` or `TRAIN_ITERS`
usually sharpens the result, at the cost of training time.
