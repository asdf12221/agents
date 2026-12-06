import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const root = process.argv[2] ?? 'steering_agent-error-mode-dtvb/research/steer2adapt-pr7/results';
const sources = ['abstract-contrast-fit10-20261127', 'abstract-rigor-fit10-20261127', 'equal-features-fit10-reviewed-20261127'];
const tasks = ['arithmetic', 'bias', 'code', 'game', 'hallu', 'logic', 'refuse', 'social', 'syco'];
const budgets = [18, 36, 60];
const trials = 60;

function random(seed) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}

function shuffle(items, rng) {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

function correct(logits, gold) {
  const order = Object.entries(logits).sort((a, b) => b[1] - a[1]);
  return Number(order[0][0] === gold);
}

function load(task) {
  const paths = sources.map(source => join(root, source, task, '43', 'selection-forward.json'));
  const tables = paths.filter(path => existsSync(path)).map(path => {
    const rows = JSON.parse(readFileSync(path, 'utf8'));
    return new Map(rows.map(row => [row.id, row]));
  });
  if (tables.length !== sources.length) return [];
  return [...tables[0].values()].filter(row => tables.every(table => table.has(row.id))).map(row => {
    const matched = tables.map(table => table.get(row.id));
    const signature = item => JSON.stringify(Object.entries(item.logits_off).sort());
    if (matched.some(item => item.gold !== row.gold || signature(item) !== signature(row))) {
      throw new Error(`Mismatched baseline for ${task}:${row.id}`);
    }
    const before = correct(row.logits_off, row.gold);
    const logits = Object.values(row.logits_off).sort((a,b) => b-a);
    return { before, margin: logits[0]-logits[1], delta: matched.map(item => correct(item.logits_on, item.gold)-before) };
  });
}

const mean = values => values.reduce((total, value) => total + value, 0) / values.length;

function bins(rows) {
  return [0, 1].flatMap(label => {
    const group = rows.filter(row => row.before === label).sort((a,b) => a.margin-b.margin);
    const mid = Math.ceil(group.length/2);
    return [group.slice(0, mid), group.slice(mid)].filter(part => part.length);
  });
}

function select(mode, rows, budget, rng) {
  const k = rows[0].delta.length;
  const groups = mode === 'uniform' ? [rows] : bins(rows);
  const cells = groups.flatMap((group, g) => Array.from({length:k}, (_, arm) => ({
    arm, g, pool: shuffle(group, rng), n: 0, sum: 0, flips: 0, mass: group.length / rows.length,
  })));
  const take = (cell) => {
    const delta = cell.pool[cell.n++].delta[cell.arm];
    cell.sum += delta;
    cell.flips += Math.abs(delta);
  };
  const score = (arm) => cells.filter(cell => cell.arm === arm).reduce((v, cell) => v + cell.mass * cell.sum / Math.max(1, cell.n), 0);
  let spend = 0;
  for (const cell of cells) {
    take(cell);
    spend++;
  }
  while (spend < budget) {
    const ranking = Array.from({length:k}, (_, arm) => arm).sort((a,b) => score(b)-score(a));
    const priority = (cell) => {
      if (mode === 'uniform') return -cell.n;
      if (mode === 'stratified') return cell.mass / (cell.n+1);
      const flipRate = (cell.flips + 0.5) / (cell.n + 1);
      const closestGap = Math.max(0, score(ranking[0]) - score(cell.arm));
      return cell.mass ** 2 * flipRate / ((cell.n + 1) * (cell.n + 2) * (0.02 + closestGap));
    };
    const choices = shuffle(cells.filter(cell => cell.n < cell.pool.length), rng).sort((a,b) => priority(b)-priority(a));
    if (!choices.length) break;
    take(choices[0]);
    spend++;
  }
  if (spend !== budget) throw new Error(`Only ${spend} available probes for budget ${budget}`);
  const scores = Array.from({length:k}, (_, arm) => score(arm));
  const best = Math.max(...scores);
  return best > 0 ? scores.indexOf(best) : -1;
}

const report = [];
for (const task of tasks) {
  const rows = load(task);
  if (rows.length < 48) continue;
  const candidateStats = rows[0].delta.map((_, arm) => ({
    repairs: rows.filter(row => row.delta[arm] === 1).length,
    regressions: rows.filter(row => row.delta[arm] === -1).length,
  }));
  for (const budget of budgets) {
    const totals = {uniform: [], stratified: [], adaptive: [], full_development: []};
    for (let seed = 0; seed < trials; seed++) {
      const mixed = shuffle(rows, random(9043 + seed));
      const train = mixed.slice(0, 25);
      const held = mixed.slice(25);
      const k = train[0].delta.length;
      const full = Array.from({length:k}, (_, arm) => mean(train.map(row => row.delta[arm])));
      const fullArm = Math.max(...full) > 0 ? full.indexOf(Math.max(...full)) : -1;
      const measure = arm => arm < 0 ? 0 : mean(held.map(row => row.delta[arm]));
      totals.full_development.push(measure(fullArm));
      for (const mode of ['uniform', 'stratified', 'adaptive']) {
        totals[mode].push(measure(select(mode, train, budget, random(222 + seed))));
      }
    }
    report.push({task, budget, examples: rows.length, candidate_count: rows[0].delta.length, candidate_stats: candidateStats,
      oracle_repair_count: rows.filter(row => row.delta.some(delta => delta === 1)).length,
      heldout_gain_pp: Object.fromEntries(Object.entries(totals).map(([mode, values]) => [mode, +(100*mean(values)).toFixed(3)]))});
  }
}
if (!report.length) throw new Error('No task had sufficient matched Selection rows');
console.log(JSON.stringify(report, null, 2));
