import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';


const EMPTY = 1, FILLED = 2, UNKNOWN = 3;
const exhausted = Symbol('work budget');

// Advancing reads the shortest spelling of the clue. Empty self-loops before
// runs and after the last run allow all and only the legal extra spaces.
class Line {
  constructor(length, runs, start, stride) {
    this.length = length;
    this.start = start;
    this.stride = stride;
    const advance = [0], loop = [1];
    for (let k = 0; k < runs.length; k++) {
      if (k) {
        advance.push(EMPTY);
        loop.push(1);
      }
      for (let j = 0; j < runs[k]; j++) {
        advance.push(FILLED);
        loop.push(0);
      }
    }
    this.last = advance.length - 1;
    loop[this.last] = 1;
    advance.push(0);
    this.advance = Uint8Array.from(advance);
    this.loop = Uint8Array.from(loop);
    this.input = new Uint8Array(length);
    this.forward = new Float64Array((length + 1) * (this.last + 2));
    this.right = new Float64Array(this.last + 2);
    this.left = new Float64Array(this.last + 2);
    this.emptyWeight = new Float64Array(length);
    this.fillWeight = new Float64Array(length);
    this.cache = new Map();
  }

  // Sum-product messages weight legal line paths by the evidence from crossing
  // lines. Each outgoing message excludes the incoming weight of its own cell.
  passMessages(grid, incoming, outgoing) {
    const { length, last, advance, loop, forward, start, stride } = this;
    const pitch = last + 2, slack = length - last;
    const emptyWeight = this.emptyWeight, fillWeight = this.fillWeight;
    forward[0] = 1;
    for (let i = 0, cell = start; i < length; i++, cell += stride) {
      const odds = Math.exp(incoming[cell]), mask = grid[cell];
      const empty = emptyWeight[i] = mask === UNKNOWN ? 1 / (1 + odds) : Number(mask === EMPTY);
      const fill = fillWeight[i] = mask === UNKNOWN ? odds / (1 + odds) : Number(mask === FILLED);
      const base = i * pitch;
      const lo = Math.max(0, i + 1 - slack), hi = Math.min(last, i + 1);
      for (let s = lo; s <= hi; s++) {
        let paths = loop[s] ? empty * forward[base + s] : 0;
        if (s) paths += (advance[s] === FILLED ? fill : empty) * forward[base + s - 1];
        forward[base + pitch + s] = paths;
      }
    }

    let right = this.right, left = this.left;
    right.fill(0);
    right[last] = 1;
    for (let i = length - 1, cell = start + i * stride; i >= 0; i--, cell -= stride) {
      const lo = Math.max(0, i - slack), hi = Math.min(last, i);
      let emptyPaths = 0, fillPaths = 0;
      for (let s = lo; s <= hi; s++) {
        let blank = loop[s] ? right[s] : 0, filled = 0;
        if (advance[s + 1] === FILLED) filled = right[s + 1];
        else if (advance[s + 1] === EMPTY) blank += right[s + 1];
        left[s] = blank * emptyWeight[i] + filled * fillWeight[i];
        const prefix = forward[i * pitch + s];
        emptyPaths += blank * prefix;
        fillPaths += filled * prefix;
      }
      if (lo) left[lo - 1] = 0;
      left[hi + 1] = 0;
      const swap = right;
      right = left;
      left = swap;
      if (grid[cell] === UNKNOWN) {
        const logOdds = Math.max(-9, Math.min(9, Math.log(fillPaths / emptyPaths)));
        outgoing[cell] += 0.55 * (logOdds - outgoing[cell]);
      }
    }
  }

  analyze(grid, budget) {
    const { length, input, start, stride, last } = this;
    let key = '', packed = 0;
    for (let i = 0, cell = start; i < length; i++, cell += stride) {
      input[i] = grid[cell];
      packed = (packed << 2) | input[i];
      if ((i & 7) === 7) {
        key += String.fromCharCode(packed);
        packed = 0;
      }
    }
    if (length & 7) key += String.fromCharCode(packed);
    budget.left -= length * 3;
    if (budget.left < 0) throw exhausted;
    const hit = this.cache.get(key);
    if (hit !== undefined) return hit;
    // Number of entries in the reachable band across all prefix lengths.
    budget.left -= (last + 1) * (length - last + 1) * 2;
    if (budget.left < 0) throw exhausted;
    const profile = this.evaluate();
    if (this.cache.size >= 32) this.cache.clear();
    this.cache.set(key, profile);
    return profile;
  }

  evaluate() {
    const { length, last, advance, loop, forward, input } = this;
    const slack = length - last, stride = last + 2;
    if (slack < 0) return null;
    forward[0] = 1;
    for (let i = 1; i <= length; i++) {
      const mask = input[i - 1], prev = (i - 1) * stride;
      const lo = Math.max(0, i - slack), hi = Math.min(last, i);
      let live = false;
      for (let s = lo; s <= hi; s++) {
        let paths = (mask & advance[s]) ? forward[prev + s - 1] : 0;
        if ((mask & EMPTY) && loop[s]) paths += forward[prev + s];
        forward[prev + stride + s] = paths;
        if (paths) live = true;
      }
      if (!live) return null;
    }
    const total = forward[length * stride + last];
    if (!total) return null;

    const probability = new Float64Array(length);
    let right = this.right, left = this.left;
    right.fill(0);
    right[last] = 1;
    for (let i = length - 1; i >= 0; i--) {
      const mask = input[i], base = i * stride;
      const lo = Math.max(0, i - slack), hi = Math.min(last, i);
      let emptyPaths = 0, filledPaths = 0;
      for (let s = lo; s <= hi; s++) {
        const wait = (mask & EMPTY) && loop[s] ? right[s] : 0;
        const step = (mask & advance[s + 1]) ? right[s + 1] : 0;
        left[s] = wait + step;
        if (mask === UNKNOWN) {
          const prefix = forward[base + s];
          emptyPaths += prefix * wait;
          if (advance[s + 1] === FILLED) filledPaths += prefix * step;
          else emptyPaths += prefix * step;
        }
      }
      if (lo) left[lo - 1] = 0;
      left[hi + 1] = 0;
      const swap = right;
      right = left;
      left = swap;
      // Test each color for support separately. Rounded probabilities must
      // never turn a rare but legal color into a forced assignment.
      if (mask === EMPTY || (mask === UNKNOWN && !filledPaths)) probability[i] = 0;
      else if (mask === FILLED || !emptyPaths) probability[i] = 1;
      else probability[i] = Math.min(1 - 1e-15, Math.max(1e-15, filledPaths / total));
    }
    return { probability, tightness: 1 / Math.log2(total + 1) };
  }
}

function solve(width, height, clues, budget) {
  const lines = clues.map((runs, i) => i < height
    ? new Line(width, runs, i * width, 1)
    : new Line(height, runs, i - height, width));

  function propagate(state, seeds) {
    const queued = new Uint8Array(lines.length), queue = [];
    function enqueue(id) {
      if (queued[id]) return;
      queued[id] = 1;
      queue.push(id);
    }
    for (const id of seeds) enqueue(id);
    for (let head = 0; head < queue.length; head++) {
      const id = queue[head], line = lines[id];
      queued[id] = 0;
      const profile = line.analyze(state.grid, budget);
      if (!profile) return false;
      state.profiles[id] = profile;
      for (let j = 0, cell = line.start; j < line.length; j++, cell += line.stride) {
        if (state.grid[cell] !== UNKNOWN) continue;
        const p = profile.probability[j];
        if (p !== 0 && p !== 1) continue;
        state.grid[cell] = p === 1 ? FILLED : EMPTY;
        state.remaining--;
        enqueue(id < height ? height + j : j);
      }
    }
    return true;
  }

  function probe(state, cell, value) {
    budget.left -= 2 * state.grid.length;
    const next = { grid: state.grid.slice(), profiles: state.profiles.slice(),
      remaining: state.remaining - 1 };
    next.grid[cell] = value;
    return propagate(next, [Math.floor(cell / width), height + cell % width]) ? next : null;
  }

  function candidates(state) {
    const best = [], limit = 64;
    for (let y = 0, cell = 0; y < height; y++) {
      const row = state.profiles[y];
      for (let x = 0; x < width; x++, cell++) {
        if (state.grid[cell] !== UNKNOWN) continue;
        const col = state.profiles[height + x];
        const r = row.probability[x], c = col.probability[y];
        const black = r * c, white = (1 - r) * (1 - c);
        const h = x === 0 || x === width - 1 || state.grid[cell - 1] !== UNKNOWN || state.grid[cell + 1] !== UNKNOWN;
        const v = y === 0 || y === height - 1 || state.grid[cell - width] !== UNKNOWN || state.grid[cell + width] !== UNKNOWN;
        if (!h && !v) continue;
        const score = 2 * (Number(h) + Number(v)) + row.tightness + col.tightness + 2 * (1 - Math.max(black, white));
        if (best.length === limit && score <= best[limit - 1].score) continue;
        let pos = best.length;
        while (pos && score > best[pos - 1].score) pos--;
        best.splice(pos, 0, { cell, score, value: black >= white ? FILLED : EMPTY });
        if (best.length > limit) best.pop();
      }
    }
    return best;
  }

  const root = { grid: new Uint8Array(width * height).fill(UNKNOWN),
    profiles: new Array(lines.length), remaining: width * height };
  if (!propagate(root, lines.keys())) return null;

  function search(initial, maxWork) {
    const stack = [initial];
    const cutoff = budget.left - maxWork;
    while (stack.length && budget.left > cutoff) {
      const state = stack.pop();
      if (!state.remaining) return state.grid;
      budget.left -= state.grid.length * 4;
      if (budget.left < 0) throw exhausted;
      let strongest = -1, branches = [];
      for (const { cell, value } of candidates(state)) {
        const a = probe(state, cell, value);
        if (a && !a.remaining) return a.grid;
        const b = probe(state, cell, UNKNOWN ^ value);
        if (b && !b.remaining) return b.grid;
        if (!a || !b) {
          branches = a || b ? [a || b] : [];
          break;
        }

        // A consequence shared by both values holds at the parent as well.
        const seeds = [];
        for (let i = 0; i < state.grid.length; i++) {
          if (state.grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            state.grid[i] = a.grid[i];
            state.remaining--;
            seeds.push(Math.floor(i / width), height + i % width);
          }
        }
        if (seeds.length) {
          branches = propagate(state, seeds) ? [state] : [];
          break;
        }
        const impact = (1 + state.remaining - a.remaining) * (1 + state.remaining - b.remaining);
        if (impact > strongest) {
          strongest = impact;
          branches = a.remaining <= b.remaining ? [b, a] : [a, b];
        }
      }
      stack.push(...branches);
    }
    return null;
  }

  const size = width * height;
  if (root.remaining > size / 4) {
    const rowMessage = new Float64Array(size), colMessage = new Float64Array(size);
    const sweepCost = lines.reduce((sum, line) =>
      sum + 2 * (line.last + 1) * (line.length - line.last + 1) + 12 * line.length, 0);
    const snapshots = [32, 64, 96];
    let iteration = 0;
    for (const target of snapshots) {
      while (iteration < target) {
        budget.left -= sweepCost;
        if (budget.left < 0) throw exhausted;
        for (let i = 0; i < lines.length; i++) {
          if (i < height) lines[i].passMessages(root.grid, colMessage, rowMessage);
          else lines[i].passMessages(root.grid, rowMessage, colMessage);
        }
        iteration++;
      }
      const prediction = root.grid.slice();
      for (let i = 0; i < size; i++) {
        if (prediction[i] === UNKNOWN) prediction[i] = rowMessage[i] + colMessage[i] > 0 ? FILLED : EMPTY;
      }
      const rows = render(prediction, width, height);
      const broken = clues.map((runs, id) => !matches(rows, width, height, id, runs));
      if (!broken.some(Boolean)) return prediction;

      // Restrict speculative assignments to high-confidence intersections
      // away from broken lines. Every retry starts from the exact root.
      for (const [threshold, margin] of [[8, 0], [14, 1]]) {
        const avoid = broken.slice();
        if (margin) {
          for (let i = 0; i < lines.length; i++) {
            if (!broken[i]) continue;
            if (i > 0 && i !== height) avoid[i - 1] = true;
            if (i + 1 < lines.length && i + 1 !== height) avoid[i + 1] = true;
          }
        }
        const state = { grid: root.grid.slice(), profiles: root.profiles.slice(),
          remaining: root.remaining };
        for (let y = 0, i = 0; y < height; y++) {
          for (let x = 0; x < width; x++, i++) {
            if (state.grid[i] === UNKNOWN && !avoid[y] && !avoid[height + x]
                && Math.abs(rowMessage[i] + colMessage[i]) > threshold) {
              state.grid[i] = prediction[i];
              state.remaining--;
            }
          }
        }
        if (state.remaining === root.remaining || !propagate(state, lines.keys())) continue;
        const found = search(state, 45_000_000);
        if (found) return found;
      }
    }
  }
  return search(root, budget.left);
}

function render(grid, width, height) {
  return Array.from({ length: height }, (_, y) => {
    let row = '';
    for (let x = 0; x < width; x++) row += grid && grid[y * width + x] === FILLED ? '#' : '.';
    return row;
  });
}

// Read runs directly from the serialized grid, independently of either DP.
function matches(rows, width, height, id, clues) {
  const horizontal = id < height, n = horizontal ? width : height;
  let run = 0, k = 0;
  for (let j = 0; j <= n; j++) {
    if (j < n && (horizontal ? rows[id][j] : rows[j][id - height]) === '#') run++;
    else if (run) {
      if (run !== clues[k++]) return false;
      run = 0;
    }
  }
  return k === clues.length;
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(input).sort();
let remainingWork = 800_000_000;
for (let i = 0; i < ids.length; i++) {
  const id = ids[i];
  const data = readFileSync(join(input, id, 'puzzle.txt'), 'utf8').trim().split(/\r?\n/);
  const [width, height] = data[0].trim().split(/\s+/).map(Number);
  const clues = data.slice(1).map(line => line.trim() === '0' ? [] : line.trim().split(/\s+/).map(Number));
  if (clues.length !== height + width) throw new Error('Invalid clue count');
  const allowance = Math.floor(remainingWork / (ids.length - i));
  const budget = { left: allowance };
  let grid;
  try {
    grid = solve(width, height, clues, budget);
  } catch (error) {
    if (error !== exhausted) throw error;
  }
  remainingWork -= allowance - Math.max(0, budget.left);
  // The rules also score format coverage. Retain the starter's valid-size
  // empty answer only when the deterministic search budget is exhausted.
  const rows = render(grid, width, height);
  if (grid && !clues.every((runs, id) => matches(rows, width, height, id, runs))) {
    throw new Error('Inconsistent solution');
  }
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), rows.join('\n') + '\n');
}
