"""
Growing a pixel octopus from ONE pixel seed
============================================

A tiny neural cellular automaton (NCA), trained with plain NumPy.

The idea (from Mordvintsev et al., "Growing Neural Cellular Automata",
2020): every cell in a grid runs the *same* small neural network. A cell
only sees itself and its immediate neighbours. There is no central
controller and no cell knows where it is in the picture -- yet, after
training, the whole grid grows an octopus from a single seed cell, and
regrows its tentacles after we cut the bottom half away.

What is honest about this implementation:
  * The update rule really is learned. We train it by backpropagating
    through 20-36 steps of growth, with gradients written by hand in
    NumPy (no PyTorch, no autograd).
  * The target octopus below is drawn by hand as ASCII art. The model
    never sees the drawing directly -- it only gets a loss score saying
    how far its current picture is from the target.
  * Regeneration is trained, not magic: during training we sometimes
    damage a grown octopus (cut off the bottom half, or punch a circular
    hole) and the loss asks it to become a whole octopus again.

Run it with:  python3 growing_octopus.py
It trains for about 1-2 minutes on a normal CPU, prints its progress,
and saves a 6-panel figure to assets/output.png and assets/output.svg.
"""

import os
import time
from pathlib import Path

# Our matrices are tiny, so one BLAS thread is faster than many threads
# fighting over small jobs. This must be set before NumPy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Settings. Everything important is in one place so it is easy to experiment.
# ---------------------------------------------------------------------------
GRID = 16          # the world is a 16 x 16 grid of cells
CHANNELS = 12      # numbers stored per cell: R, G, B, alpha + 8 hidden
HIDDEN = 48        # hidden units in each cell's little neural network
TRAIN_ITERS = 800  # training rounds (each round grows a batch of 4 grids)
BATCH = 4          # grids grown side by side in each round
POOL_SIZE = 128    # saved grids we keep reusing (explained in train())
GROW_STEPS = 48    # steps used when we show off the finished model
SEED = 7           # fixed random seed, so every run gives the same result

# The target octopus, drawn as text. '#' = purple body, 'W' = white of the
# eye, 'B' = black pupil, '.' = empty. Edit this and the model will learn
# to grow your drawing instead (a simple, blobby shape works best).
TARGET_ROWS = [
    "................",
    ".....######.....",
    "...##########...",
    "..############..",
    "..##WW####WW##..",
    "..##WB####BW##..",
    "..############..",
    "...##########...",
    "..############..",
    ".##############.",
    ".##..##..##..##.",
    ".##..##..##..##.",
    ".##..##..##..##.",
    ".##..##..##..##.",
    "..#...#..#...#..",
    "................",
]
COLOURS = {
    "#": (0.38, 0.22, 0.78),  # purple body
    "W": (1.0, 1.0, 1.0),     # white eye
    "B": (0.05, 0.05, 0.10),  # black pupil
}
BODY_RGB = COLOURS["#"]


def make_target():
    """Turn the ASCII art into numbers the loss can compare against.

    Returns:
      target: (16, 16, 4) array of RGBA values. Alpha is 1 inside the
              octopus and 0 outside, so alpha is what defines the shape.
      pixel_weights: (16, 16, 1) array saying how much a mistake at each
              pixel counts. Tentacles and eyes are small, so without
              extra weight the model happily ignores them and grows a
              purple blob (we tried!). Mistakes there count 4-6x more.
    """
    target = np.zeros((GRID, GRID, 4), dtype=np.float32)
    pixel_weights = np.ones((GRID, GRID, 1), dtype=np.float32)
    for y, row in enumerate(TARGET_ROWS):
        for x, ch in enumerate(row):
            if ch in COLOURS:
                target[y, x, :3] = COLOURS[ch]
                target[y, x, 3] = 1.0  # alpha: this cell is "alive"
            if y >= 10:
                # Tentacle rows: filled pixels AND the gaps between the
                # tentacles both matter, otherwise the legs merge into
                # one solid block.
                pixel_weights[y, x, 0] = 4.0
            if ch in ("W", "B"):
                pixel_weights[y, x, 0] = 6.0  # eyes are tiny; weight them
    return target, pixel_weights


TARGET, PIXEL_WEIGHTS = make_target()
# How much each of the 4 visible channels counts in the loss. Alpha gets
# triple weight because getting the *shape* right matters most.
CHANNEL_WEIGHTS = np.array([1.0, 1.0, 1.0, 3.0], dtype=np.float32)


class CellNetwork:
    """The one small neural network that every cell shares.

    A cell first builds a "perception" vector (see perception() below):
    3 numbers per channel, so 3 * 12 = 36 numbers. This network turns
    those 36 numbers into a *change* to the cell's 12 numbers:

        perception (36) -> hidden layer (48, ReLU) -> change (12)

    That is only 36*48 + 48 + 48*12 + 12 = 2,364 parameters in total,
    and the same 2,364 numbers control every cell in the grid.
    """

    def __init__(self, rng):
        # W1 starts random (scaled so signals neither explode nor vanish).
        self.W1 = (rng.standard_normal((3 * CHANNELS, HIDDEN))
                   * np.sqrt(2.0 / (3 * CHANNELS + HIDDEN))).astype(np.float32)
        self.b1 = np.zeros(HIDDEN, dtype=np.float32)
        # W2 starts at exactly zero, so at the beginning every cell's
        # change is zero and nothing moves. Training then slowly teaches
        # the cells to move in useful directions instead of exploding
        # into noise on step one. (This trick is from the original paper.)
        self.W2 = np.zeros((HIDDEN, CHANNELS), dtype=np.float32)
        self.b2 = np.zeros(CHANNELS, dtype=np.float32)

    def parameters(self):
        return [self.W1, self.b1, self.W2, self.b2]


def seed_state(batch=1):
    """A fresh grid containing exactly ONE living cell, in the centre.

    The seed cell is purple, its alpha is 1, and its 8 hidden channels
    are all 1. Every other cell is completely zero (dead). Everything
    the octopus becomes has to grow out of this single cell.
    """
    state = np.zeros((batch, GRID, GRID, CHANNELS), dtype=np.float32)
    centre = GRID // 2
    state[:, centre, centre, :3] = BODY_RGB
    state[:, centre, centre, 3:] = 1.0  # alpha + hidden channels
    return state


def alive_mask(state):
    """Which cells are allowed to exist?

    A cell counts as alive if it OR any of its 8 neighbours has
    alpha > 0.1. Dead cells far from the body are forced back to zero,
    so growth can only spread one cell at a time from living tissue --
    like real growth, nothing can teleport into empty space.
    """
    batch = state.shape[0]
    # Pad alpha with a border of zeros so edge cells also have neighbours.
    alpha = np.zeros((batch, GRID + 2, GRID + 2, 1), dtype=np.float32)
    alpha[:, 1:-1, 1:-1] = state[:, :, :, 3:4]
    strongest = np.zeros((batch, GRID, GRID, 1), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            neighbour = alpha[:, dy:dy + GRID, dx:dx + GRID]
            strongest = np.maximum(strongest, neighbour)
    return strongest > 0.1


def perception(state):
    """What one cell can sense: itself, and how things change around it.

    For each of the 12 channels we give the network 3 numbers:
      1. the cell's own value (identity),
      2. Sobel X: (weighted right column) - (weighted left column),
         which is large where the picture changes left-to-right,
      3. Sobel Y: (weighted bottom row) - (weighted top row),
         which is large where the picture changes top-to-bottom.
    Sobel filters are the classic edge detectors from image processing.
    They let a cell sense "I am on the left edge of the body" without
    ever being told its coordinates. Output shape: (batch, 16, 16, 36).
    """
    batch = state.shape[0]
    padded = np.zeros((batch, GRID + 2, GRID + 2, CHANNELS), dtype=np.float32)
    padded[:, 1:-1, 1:-1] = state
    # Weighted columns/rows around every cell. The middle neighbour
    # counts double, which is what makes it a Sobel filter.
    left = padded[:, :-2, :-2] + 2 * padded[:, 1:-1, :-2] + padded[:, 2:, :-2]
    right = padded[:, :-2, 2:] + 2 * padded[:, 1:-1, 2:] + padded[:, 2:, 2:]
    top = padded[:, :-2, :-2] + 2 * padded[:, :-2, 1:-1] + padded[:, :-2, 2:]
    bottom = padded[:, 2:, :-2] + 2 * padded[:, 2:, 1:-1] + padded[:, 2:, 2:]
    sobel_x = (right - left) / 8.0
    sobel_y = (bottom - top) / 8.0
    return np.concatenate([state, sobel_x, sobel_y], axis=-1)


def perception_backward(grad_perception):
    """Reverse of perception(): send gradients back to the cells.

    Backpropagation needs the exact reverse of every operation. For the
    identity part the gradient passes straight through. For Sobel X,
    each output was (right column - left column) / 8, so in reverse we
    *add* the gradient to the right-hand neighbours and *subtract* it
    from the left-hand neighbours (middle neighbour counts double,
    same as forwards). Sobel Y is the same idea with rows.
    check_perception_backward() below proves this is exact.
    """
    batch = grad_perception.shape[0]
    grad_state = grad_perception[:, :, :, :CHANNELS].copy()  # identity part
    grad_x = grad_perception[:, :, :, CHANNELS:2 * CHANNELS] / 8.0
    grad_y = grad_perception[:, :, :, 2 * CHANNELS:] / 8.0

    # Scatter gradients into a padded grid, then crop the border off.
    scattered = np.zeros((batch, GRID + 2, GRID + 2, CHANNELS), dtype=np.float32)
    # Sobel X: right column gets +, left column gets -.
    scattered[:, :-2, 2:] += grad_x
    scattered[:, 1:-1, 2:] += 2 * grad_x
    scattered[:, 2:, 2:] += grad_x
    scattered[:, :-2, :-2] -= grad_x
    scattered[:, 1:-1, :-2] -= 2 * grad_x
    scattered[:, 2:, :-2] -= grad_x
    # Sobel Y: bottom row gets +, top row gets -.
    scattered[:, 2:, :-2] += grad_y
    scattered[:, 2:, 1:-1] += 2 * grad_y
    scattered[:, 2:, 2:] += grad_y
    scattered[:, :-2, :-2] -= grad_y
    scattered[:, :-2, 1:-1] -= 2 * grad_y
    scattered[:, :-2, 2:] -= grad_y
    return grad_state + scattered[:, 1:-1, 1:-1]


def check_perception_backward():
    """A 5-line proof that perception_backward() is the true reverse.

    For any linear operation f and its reverse (adjoint) f*, maths says
    sum(f(x) * y) must equal sum(x * f*(y)) for all x and y. We test
    that identity on random numbers; if the two sides match, the
    backward pass is correct.
    """
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, GRID, GRID, CHANNELS)).astype(np.float32)
    y = rng.standard_normal((2, GRID, GRID, 3 * CHANNELS)).astype(np.float32)
    left = float((perception(x) * y).sum())
    right = float((x * perception_backward(y)).sum())
    print(f"perception backward check: {left:.4f} vs {right:.4f} "
          f"(these should match)")


def nca_step(model, state, rng):
    """Advance every cell by one step. Returns (new_state, cache).

    The cache remembers what happened so training can backpropagate
    through this step later; when we are only showing off the model
    we simply ignore it.
    """
    batch = state.shape[0]
    was_alive = alive_mask(state)

    # 1) Each cell senses its neighbourhood: (batch, 16, 16, 36).
    sensed = perception(state)
    # Flatten batch+grid into one big list of cells, so the shared
    # network is just two matrix multiplications. einsum('ij,jk->ik')
    # is exactly the same maths as `sensed_flat @ model.W1`; we use
    # einsum because it is noticeably faster for these tiny matrices.
    sensed_flat = sensed.reshape(-1, 3 * CHANNELS)
    hidden = np.maximum(
        np.einsum("ij,jk->ik", sensed_flat, model.W1) + model.b1, 0.0)  # ReLU
    change = (hidden @ model.W2 + model.b2).reshape(state.shape)

    # 2) Stochastic update: each cell only applies its change with
    #    probability 1/2 each step, like cells in a real body not all
    #    dividing in perfect lockstep. This makes the grown octopus
    #    robust instead of depending on exact timing.
    update_mask = (rng.random((batch, GRID, GRID, 1)) < 0.5).astype(np.float32)
    new_state = state + update_mask * change

    # 3) Alive masking: a cell survives only if it was alive before the
    #    step AND is still alive after it. Everything else is zeroed.
    life = (was_alive & alive_mask(new_state)).astype(np.float32)
    new_state = new_state * life

    cache = (sensed, hidden, update_mask, life)
    return new_state, cache


def run_steps(model, state, steps, rng, snapshot_steps=()):
    """Run the automaton for `steps` steps.

    Returns (final_state, caches, snapshots) where snapshots maps a
    step number to a copy of the grid at that moment (used for the
    figure), and caches holds one entry per step (used for training).
    """
    caches = []
    snapshots = {}
    if 0 in snapshot_steps:
        snapshots[0] = state.copy()
    for step in range(1, steps + 1):
        state, cache = nca_step(model, state, rng)
        caches.append(cache)
        if step in snapshot_steps:
            snapshots[step] = state.copy()
    return state, caches, snapshots


def sample_loss(state):
    """Weighted squared error of each grid in the batch vs the target.

    Only the 4 visible channels (RGBA) are scored. The 8 hidden
    channels are the cells' private notebook -- they can hold whatever
    helps them grow the right shape.
    """
    diff = state[:, :, :, :4] - TARGET
    return np.mean(PIXEL_WEIGHTS * CHANNEL_WEIGHTS * diff ** 2, axis=(1, 2, 3))


def loss_and_gradients(model, start_state, steps, rng):
    """Grow for `steps` steps, score the result, backpropagate by hand.

    This is backpropagation through time: the same network is used at
    every step, so we walk backwards through the steps in reverse
    order, adding up each step's contribution to the gradient.
    The on/off decisions (stochastic mask, alive mask) are treated as
    constants -- we do not try to differentiate through a coin flip.
    """
    batch = start_state.shape[0]
    final_state, caches, _ = run_steps(model, start_state, steps, rng)

    per_sample = sample_loss(final_state)
    loss = float(per_sample.mean())

    # Gradient of the loss w.r.t. the final grid. The derivative of
    # mean(w * diff^2) is 2 * w * diff / (number of values averaged).
    grad_state = np.zeros_like(final_state)
    diff = final_state[:, :, :, :4] - TARGET
    grad_state[:, :, :, :4] = (2.0 * PIXEL_WEIGHTS * CHANNEL_WEIGHTS * diff
                               / (batch * GRID * GRID * 4))

    grads = [np.zeros_like(p) for p in model.parameters()]

    # Walk backwards through time, undoing one nca_step at a time.
    for sensed, hidden, update_mask, life in reversed(caches):
        # Undo alive masking and the stochastic mask.
        grad_before_life = grad_state * life
        grad_change = (grad_before_life * update_mask).reshape(-1, CHANNELS)

        # Undo the second layer: change = hidden @ W2 + b2.
        grads[2] += hidden.T @ grad_change          # gradient for W2
        grads[3] += grad_change.sum(axis=0)         # gradient for b2
        grad_hidden = grad_change @ model.W2.T
        grad_hidden = grad_hidden * (hidden > 0)    # undo ReLU

        # Undo the first layer: hidden = ReLU(sensed @ W1 + b1).
        # einsum('ij,ik->jk') is sensed_flat.T @ grad_hidden, and
        # einsum('ij,kj->ik') is grad_hidden @ W1.T.
        sensed_flat = sensed.reshape(-1, 3 * CHANNELS)
        grads[0] += np.einsum("ij,ik->jk", sensed_flat, grad_hidden)
        grads[1] += grad_hidden.sum(axis=0)
        grad_sensed = np.einsum(
            "ij,kj->ik", grad_hidden, model.W1).reshape(
                batch, GRID, GRID, 3 * CHANNELS)

        # Undo perception, and add the direct path: the new state also
        # contained the old state unchanged (state + change), so its
        # gradient flows straight back too.
        grad_state = grad_before_life + perception_backward(grad_sensed)

    return loss, grads, final_state


def damage_one(state, rng, cut_bottom):
    """Hurt one grown octopus in place: cut it, or punch a hole in it.

    Training on damaged octopuses is what teaches regrowth. The demo
    cut (bottom half removed) is one of the two damage types used here,
    which is only fair to say out loud.
    """
    if cut_bottom:
        state[GRID // 2:, :, :] = 0.0
    else:
        cy, cx = rng.integers(3, GRID - 3, size=2)
        radius = rng.integers(3, 6)
        yy, xx = np.mgrid[0:GRID, 0:GRID]
        state[(yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2, :] = 0.0


def iou(state):
    """Shape match score between 0 and 1 (intersection over union).

    A cell counts as filled if alpha > 0.5. IoU = (cells filled in
    both the grown shape and the target) / (cells filled in either).
    1.0 would be a pixel-perfect octopus.
    """
    grown = state[0, :, :, 3] > 0.5
    target = TARGET[:, :, 3] > 0.5
    return float((grown & target).sum() / max((grown | target).sum(), 1))


def grow_and_score(model, rng_seed):
    """Grow one octopus from a seed, cut it in half, let it regrow.

    Returns (grown_iou, regrown_iou) for this one random run. The
    update mask is random, so different seeds give slightly different
    octopuses -- a good model should score well on all of them.
    """
    grown, _, _ = run_steps(model, seed_state(1), GROW_STEPS,
                            np.random.default_rng(rng_seed))
    cut = grown.copy()
    cut[:, GRID // 2:, :, :] = 0.0  # remove the whole bottom half
    regrown, _, _ = run_steps(model, cut, GROW_STEPS,
                              np.random.default_rng(rng_seed + 1))
    return iou(grown), iou(regrown)


def train():
    """Train the cell network with a pool of saved grids + Adam.

    Why a pool? If we always trained from a fresh seed, the model would
    only practise the first moments of growth and the finished octopus
    would fall apart if left running. Instead we keep a pool of 128
    grids at different stages. Each round we take 4 from the pool,
    grow them further, and put the results back. The worst grid is
    replaced by a fresh seed (so growing from scratch is always being
    practised), and after the first quarter of training the *best*
    grid gets damaged (so regrowth is practised on a proper octopus,
    not on a half-grown blob).
    """
    rng = np.random.default_rng(SEED)
    model = CellNetwork(rng)
    params = model.parameters()

    # Adam optimiser state: running averages of gradients and their squares.
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]

    pool = np.repeat(seed_state(1), POOL_SIZE, axis=0)
    start_time = time.time()

    for iteration in range(1, TRAIN_ITERS + 1):
        # Pick 4 grids from the pool and sort them worst -> best.
        index = rng.choice(POOL_SIZE, size=BATCH, replace=False)
        batch_state = pool[index].copy()
        order = np.argsort(-sample_loss(batch_state))
        batch_state, index = batch_state[order], index[order]

        batch_state[0] = seed_state(1)[0]  # worst grid -> fresh seed
        if iteration > TRAIN_ITERS // 4:
            # Best grid gets damaged, alternating cut / hole.
            damage_one(batch_state[-1], rng, cut_bottom=(iteration % 2 == 0))

        # Grow for a random number of steps, so the model learns both
        # "grow quickly" and "stay a stable octopus once grown".
        steps = int(rng.integers(20, 37))
        loss, grads, final_state = loss_and_gradients(
            model, batch_state, steps, rng)
        pool[index] = final_state  # put the grown grids back in the pool

        # Normalise the gradient to length 1 before Adam. Gradients
        # through 20-36 steps can vary wildly in size; this keeps every
        # update a similar, safe size (another trick from the paper).
        grad_norm = np.sqrt(sum(float((g.astype(np.float64) ** 2).sum())
                                for g in grads)) + 1e-8

        # Learning rate: start brave, finish careful.
        if iteration < TRAIN_ITERS * 0.6:
            lr = 3e-3
        elif iteration < TRAIN_ITERS * 0.85:
            lr = 1.5e-3
        else:
            lr = 7e-4

        # One Adam update, written out in full.
        for i, param in enumerate(params):
            grad = grads[i] / grad_norm
            adam_m[i] = 0.9 * adam_m[i] + 0.1 * grad
            adam_v[i] = 0.999 * adam_v[i] + 0.001 * grad ** 2
            m_hat = adam_m[i] / (1 - 0.9 ** iteration)
            v_hat = adam_v[i] / (1 - 0.999 ** iteration)
            param -= (lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)

        if iteration % 100 == 0 or iteration == 1:
            grown_iou, regrown_iou = grow_and_score(model, rng_seed=123)
            print(f"iter {iteration:4d}  loss {loss:.4f}  "
                  f"grown IoU {grown_iou:.3f}  regrown IoU {regrown_iou:.3f}  "
                  f"({time.time() - start_time:.0f}s)")

    return model


def evaluate(model, trials=10):
    """Average grown/regrown IoU over several random runs.

    All trials grow side by side in one batch. Each grid still gets its
    own random update mask, so these are genuinely different runs.
    """
    grown, _, _ = run_steps(model, seed_state(trials), GROW_STEPS,
                            np.random.default_rng(1000))
    cut = grown.copy()
    cut[:, GRID // 2:, :, :] = 0.0
    regrown, _, _ = run_steps(model, cut, GROW_STEPS,
                              np.random.default_rng(2000))
    grown_ious = [iou(grown[i:i + 1]) for i in range(trials)]
    regrown_ious = [iou(regrown[i:i + 1]) for i in range(trials)]
    return float(np.mean(grown_ious)), float(np.mean(regrown_ious))


def state_to_image(state):
    """Turn one grid into a picture: RGB where alpha > 0.5, else white.

    The raw alpha is soft (values like 0.2 or 0.8 near the edges), so
    thresholding at 0.5 -- the same rule the IoU score uses -- gives
    the clean pixel-art view.
    """
    rgb = np.clip(state[0, :, :, :3], 0.0, 1.0)
    filled = (state[0, :, :, 3:4] > 0.5).astype(np.float32)
    return rgb * filled + (1.0 - filled)  # white background


def make_figure(model, assets_dir):
    """Grow one octopus on camera: seed -> growing -> cut -> regrown."""
    rng = np.random.default_rng(123)
    grown, _, snapshots = run_steps(
        model, seed_state(1), GROW_STEPS, rng, snapshot_steps=(0, 12, 24, 48))

    cut = grown.copy()
    cut[:, GRID // 2:, :, :] = 0.0  # cut away the bottom half
    regrown, _, _ = run_steps(model, cut, GROW_STEPS,
                              np.random.default_rng(124))

    panels = [
        ("Seed\n(1 cell)", snapshots[0]),
        ("Step 12", snapshots[12]),
        ("Step 24", snapshots[24]),
        (f"Grown\n(step {GROW_STEPS})", grown),
        ("Cut in half", cut),
        (f"Regrown\n(+{GROW_STEPS} steps)", regrown),
    ]

    fig, axes = plt.subplots(1, 6, figsize=(12, 2.9))
    for ax, (title, state) in zip(axes, panels):
        ax.imshow(state_to_image(state), interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("One seed cell grows an octopus - and regrows it after "
                 "being cut in half", fontsize=13)
    fig.tight_layout()

    assets_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets_dir / "output.png", dpi=200)
    fig.savefig(assets_dir / "output.svg")
    plt.close(fig)
    print(f"figure grown IoU {iou(grown):.3f}, regrown IoU {iou(regrown):.3f}")
    print(f"saved {assets_dir / 'output.png'}")
    print(f"saved {assets_dir / 'output.svg'}")


def main():
    start_time = time.time()
    check_perception_backward()
    model = train()

    grown_iou, regrown_iou = evaluate(model, trials=10)
    print(f"average over 10 runs: grown IoU {grown_iou:.3f}, "
          f"regrown-after-cut IoU {regrown_iou:.3f}")

    assets_dir = Path(__file__).resolve().parent / "assets"
    make_figure(model, assets_dir)
    print(f"total time: {time.time() - start_time:.0f}s")


if __name__ == "__main__":
    main()
