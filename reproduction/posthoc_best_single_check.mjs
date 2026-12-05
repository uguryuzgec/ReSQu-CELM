// Descriptive post-hoc comparison from frozen outer-fold records.
// The best single rule is identified after seeing all outer test scores;
// it is not a deployable model-selection procedure.
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(fileURLToPath(import.meta.url));
const ablation = root;
const matched = join(root, 'controlled_2026_10_17');
const datasets = ['WaveformEW', 'BreastCancer', 'Madelon', 'Hill-Valley', 'Digits'];

function splitCsv(line) {
  const fields = [];
  let field = '';
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const char = line[i];
    if (char === '"') {
      if (quoted && line[i + 1] === '"') { field += '"'; i++; }
      else quoted = !quoted;
    } else if (char === ',' && !quoted) {
      fields.push(field); field = '';
    } else field += char;
  }
  fields.push(field);
  return fields;
}

function readMeans(path) {
  const lines = readFileSync(path, 'utf8').trim().split(/\r?\n/);
  const header = splitCsv(lines.shift());
  const index = Object.fromEntries(header.map((key, i) => [key, i]));
  const byModel = new Map();
  for (const line of lines) {
    const row = splitCsv(line);
    const model = row[index.model];
    const fold = Number(row[index.fold]);
    if (!byModel.has(model)) byModel.set(model, new Map());
    const byFold = byModel.get(model);
    if (!byFold.has(fold)) byFold.set(fold, []);
    byFold.get(fold).push(Number(row[index.weighted_f1]));
  }
  const means = {};
  for (const [model, byFold] of byModel) {
    if (byFold.size !== 10 || [...byFold.values()].some(values => values.length !== 5))
      throw new Error(`Unexpected fold/seed count in ${path}: ${model}`);
    means[model] = [...byFold.values()].reduce((total, values) =>
      total + values.reduce((a, b) => a + b, 0) / values.length, 0) / byFold.size;
  }
  return means;
}

function report(title, dir, suffix, mixed, singles) {
  console.log(`\n${title}`);
  const regrets = Object.fromEntries([...mixed, ...singles].map(model => [model, []]));
  for (const dataset of datasets) {
    const scores = readMeans(join(dir, `${dataset}_${suffix}.csv`));
    const best = singles.reduce((a, b) => scores[a] > scores[b] ? a : b);
    const oracle = scores[best];
    let line = `${dataset.padEnd(14)} oracle=${oracle.toFixed(6)} (${best})`;
    for (const model of [...mixed, ...singles]) {
      const regret = 100 * (oracle - scores[model]);
      regrets[model].push(regret);
      line += `  ${model}=${scores[model].toFixed(6)}/${regret.toFixed(3)}pp`;
    }
    console.log(line);
  }
  console.log('mean / max regret in percentage points; datasets at or above oracle');
  for (const [model, values] of Object.entries(regrets)) {
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const wins = values.filter(value => value <= 0).length;
    console.log(`${model.padEnd(15)} ${mean.toFixed(3)} / ${Math.max(...values).toFixed(3)}; ${wins}/5`);
  }
}

report('Original ablation', ablation, 'ablation',
  ['random_order', 'fixed_order'], ['s1_only', 's2_only', 's3_only', 's4_only']);
report('Matched-pair control', matched, 'matched_pairs',
  ['equal_fixed', 'equal_shuffled'], ['s1', 's2', 's3', 's4']);
