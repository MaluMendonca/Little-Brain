'use strict';

const SIZE = 9;
const HOME = { x: 1, y: 7 };
const FOOD = { x: 7, y: 1 };
const WALLS = new Set([
  '3,1', '3,2', '3,3',
  '5,3', '6,3', '7,3',
  '1,4', '2,4', '3,4',
  '6,5', '6,6', '5,6',
  '2,6', '3,6', '4,7', '7,7'
]);
const ACTIONS = [
  { dx: 0, dy: -1, label: '↑ Cima' },
  { dx: 1, dy: 0, label: '→ Direita' },
  { dx: 0, dy: 1, label: '↓ Baixo' },
  { dx: -1, dy: 0, label: '← Esquerda' }
];
const MAX_STEPS = 110;
const ALPHA = 0.28;
const GAMMA = 0.95;
const EPSILON_DECAY = 0.992;
const EPSILON_MIN = 0.035;
const SPEED_STEPS = [1, 5, 24, 120, 500];
const SPEED_NAMES = ['Bem devagar', 'Devagar', 'Normal', 'Rápido', 'Turbo'];

const $ = (id) => document.getElementById(id);
const board = $('board');
const journal = $('journal');
const ctx = $('learningChart').getContext('2d');
const chart = $('learningChart');
let trainingTimer = null;
let replayTimer = null;
let toastTimer = null;
let comparisonTimer = null;

let model;
let cellNodes = [];
let miniNodes = { before: [], after: [] };

function key(pos) { return `${pos.x},${pos.y}`; }
function isInside(x, y) { return x >= 0 && x < SIZE && y >= 0 && y < SIZE; }
function canEnter(x, y) { return isInside(x, y) && !WALLS.has(`${x},${y}`); }
function equalPos(a, b) { return a.x === b.x && a.y === b.y; }
function copyPos(pos) { return { x: pos.x, y: pos.y }; }
function distance(a, b) { return Math.abs(a.x - b.x) + Math.abs(a.y - b.y); }
function stateIndex(pos) { return pos.y * SIZE + pos.x; }
function qIndex(pos, action) { return stateIndex(pos) * ACTIONS.length + action; }
function qValue(pos, action) { return model.q[qIndex(pos, action)]; }
function randomInt(max) { return Math.floor(Math.random() * max); }

function freshModel() {
  return {
    q: new Float64Array(SIZE * SIZE * ACTIONS.length),
    episodes: [],
    epsilon: 1,
    running: false,
    current: null,
    first: null,
    displayPath: [copyPos(HOME)],
    viewPos: copyPos(HOME),
    replaying: false,
    latestComparison: null
  };
}

function chooseAction(pos, exploratory = true) {
  if (exploratory && Math.random() < model.epsilon) return randomInt(ACTIONS.length);
  const values = ACTIONS.map((_, a) => qValue(pos, a));
  const highest = Math.max(...values);
  const best = values.flatMap((v, i) => (Math.abs(v - highest) < 1e-10 ? [i] : []));
  return best[randomInt(best.length)];
}

function chooseGreedyDeterministic(pos) {
  let choice = 0;
  for (let a = 1; a < ACTIONS.length; a++) {
    if (qValue(pos, a) > qValue(pos, choice) + 1e-10) choice = a;
  }
  return choice;
}

function transition(pos, action) {
  const next = { x: pos.x + ACTIONS[action].dx, y: pos.y + ACTIONS[action].dy };
  if (!canEnter(next.x, next.y)) return { next: copyPos(pos), reward: -2.5, hit: true, reached: false };
  const reached = equalPos(next, FOOD);
  const progress = distance(pos, FOOD) - distance(next, FOOD);
  return {
    next,
    reward: reached ? 35 : -0.15 + progress * 0.08,
    hit: false,
    reached
  };
}

function startingPosition() {
  if (model.episodes.length === 0 || Math.random() < 0.75) return copyPos(HOME);
  let pos;
  do { pos = { x: randomInt(SIZE), y: randomInt(SIZE) }; }
  while (!canEnter(pos.x, pos.y) || equalPos(pos, FOOD));
  return pos;
}

function startEpisode() {
  const pos = startingPosition();
  model.current = {
    pos, start: copyPos(pos), path: [copyPos(pos)],
    reward: 0, steps: 0, wallHits: 0
  };
}

function nextLearningStep() {
  if (!model.current) startEpisode();
  const e = model.current;
  const action = chooseAction(e.pos);
  const result = transition(e.pos, action);
  const oldQ = qValue(e.pos, action);
  const futureQ = result.reached ? 0 : Math.max(...ACTIONS.map((_, a) => qValue(result.next, a)));
  model.q[qIndex(e.pos, action)] = oldQ + ALPHA * (result.reward + GAMMA * futureQ - oldQ);

  e.pos = result.next;
  e.path.push(copyPos(e.pos));
  e.reward += result.reward;
  e.steps += 1;
  if (result.hit) e.wallHits += 1;
  model.viewPos = copyPos(e.pos);
  model.displayPath = e.path;

  if (result.reached || e.steps >= MAX_STEPS) {
    const record = {
      episode: model.episodes.length + 1,
      reached: result.reached,
      steps: e.steps,
      reward: Number(e.reward.toFixed(3)),
      wallHits: e.wallHits,
      epsilon: Number(model.epsilon.toFixed(5)),
      start: copyPos(e.start),
      path: e.path.map(copyPos)
    };
    model.episodes.push(record);
    if (!model.first) model.first = record;
    model.epsilon = Math.max(EPSILON_MIN, model.epsilon * EPSILON_DECAY);
    model.current = null;
    return true;
  }
  return false;
}

function runGreedy() {
  let pos = copyPos(HOME);
  const path = [copyPos(pos)];
  let wallHits = 0;
  for (let step = 0; step < MAX_STEPS; step++) {
    const action = chooseGreedyDeterministic(pos);
    const result = transition(pos, action);
    if (result.hit) wallHits++;
    pos = result.next;
    path.push(copyPos(pos));
    if (result.reached) return { reached: true, steps: step + 1, wallHits, path };
  }
  return { reached: false, steps: MAX_STEPS, wallHits, path };
}

function createBoard() {
  board.replaceChildren();
  cellNodes = [];
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const cell = document.createElement('div');
      cell.className = 'cell';
      board.append(cell);
      cellNodes.push({ cell, x, y });
    }
  }
  createMiniBoard('beforeBoard', 'before');
  createMiniBoard('afterBoard', 'after');
}

function createMiniBoard(id, variant) {
  const target = $(id);
  target.replaceChildren();
  miniNodes[variant] = [];
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const cell = document.createElement('div');
      cell.className = 'mini-cell';
      miniNodes[variant].push({ cell, x, y });
      target.append(cell);
    }
  }
}

function renderBoard() {
  const trace = new Set(model.displayPath.map(key));
  for (const { cell, x, y } of cellNodes) {
    const p = { x, y };
    const obstacle = WALLS.has(key(p));
    const home = equalPos(p, HOME);
    const food = equalPos(p, FOOD);
    const current = equalPos(p, model.viewPos);
    cell.className = `cell${obstacle ? ' wall' : ''}${trace.has(key(p)) && !obstacle && !food ? ' traveled' : ''}${home ? ' home' : ''}${food ? ' food' : ''}`;
    if (current) cell.innerHTML = '<span class="token agent-token" aria-hidden="true">🐰</span>';
    else if (food) cell.innerHTML = '<span class="token" aria-hidden="true">🥕</span>';
    else cell.textContent = '';
  }
}

function renderMini(variant, trace) {
  const nodes = miniNodes[variant];
  const pathSet = new Set(trace ? trace.path.map(key) : []);
  for (const { cell, x, y } of nodes) {
    const pos = { x, y };
    const wall = WALLS.has(key(pos));
    const home = equalPos(pos, HOME);
    const food = equalPos(pos, FOOD);
    const trail = pathSet.has(key(pos));
    cell.className = `mini-cell${wall ? ' wall' : ''}${trail && !wall ? ` path-${variant === 'before' ? 'old' : 'new'}` : ''}${home ? ' is-start' : ''}`;
    if (food) cell.innerHTML = '<span class="mini-token">🥕</span>';
    else if (home) cell.innerHTML = '<span class="mini-token petit">🐰</span>';
    else cell.textContent = '';
  }
}

function renderComparison() {
  const first = model.first;
  const now = model.episodes.length ? runGreedy() : null;
  model.latestComparison = now;
  renderMini('before', first);
  renderMini('after', now);
  $('beforeResult').textContent = first
    ? `${first.reached ? 'Encontrou a cenoura' : 'Não encontrou a cenoura'} · ${first.steps} movimentos · ${first.wallHits} esbarrões`
    : 'Treine um episódio para registrar a primeira tentativa.';
  $('afterResult').textContent = now
    ? `${now.reached ? 'Conseguiu chegar à cenoura!' : 'Ainda não encontrou o caminho.'} · ${now.steps} movimentos · ${now.wallHits} esbarrões`
    : 'Vamos descobrir se ele aprende a encontrar a cenoura?';
}

function recentAverage(records, fn) {
  if (!records.length) return 0;
  return records.reduce((total, record) => total + fn(record), 0) / records.length;
}

function renderMetrics() {
  const episodes = model.episodes;
  const recent = episodes.slice(-50);
  const success = recentAverage(recent, (e) => Number(e.reached)) * 100;
  const reward = recentAverage(recent, (e) => e.reward);
  $('episodeValue').textContent = episodes.length.toLocaleString('pt-BR');
  $('successValue').innerHTML = `${Math.round(success)}<span class="metric-unit">%</span>`;
  $('rewardValue').textContent = episodes.length ? reward.toFixed(1).replace('.', ',') : '—';
  $('epsilonValue').innerHTML = `${Math.round(model.epsilon * 100)}<span class="metric-unit">%</span>`;
}

function renderQ() {
  const pos = model.viewPos;
  const values = ACTIONS.map((_, a) => qValue(pos, a));
  const range = Math.max(1, ...values.map(Math.abs));
  const maximum = Math.max(...values);
  const rows = $('qBars').querySelectorAll('.q-row');
  rows.forEach((row, i) => {
    const value = values[i];
    row.querySelector('.bar-fill').style.width = `${Math.max(3, Math.abs(value) / range * 100)}%`;
    row.querySelector('.bar-fill').style.background = value < 0 ? '#d4bd9b' : '';
    row.querySelector('strong').textContent = value.toFixed(1);
    row.classList.toggle('best', value === maximum && maximum !== 0);
  });
  $('brainNote').textContent = values.every((val) => val === 0)
    ? 'Nesta posição, ele ainda não aprendeu qual movimento é melhor.'
    : `Na posição (${pos.x + 1}, ${pos.y + 1}), cada barra mostra o valor Q aprendido para uma ação.`;
}

function renderJournal() {
  const latest = model.episodes.slice(-4).reverse();
  if (!latest.length) {
    journal.innerHTML = '<div class="journal-placeholder">O diário está vazio. Dê o primeiro passo e veja o que acontece. <span>✧</span></div>';
    return;
  }
  journal.replaceChildren();
  for (const record of latest) {
    const el = document.createElement('div');
    el.className = `journal-entry${record.reached ? '' : ' fail'}`;
    const left = document.createElement('div');
    const label = document.createElement('div');
    label.className = 'entry-label';
    label.textContent = `Episódio ${record.episode} ${record.reached ? '🥕' : '🌿'}`;
    const sub = document.createElement('div');
    sub.className = 'entry-sub';
    sub.textContent = `${record.steps} movimentos · ${record.wallHits} esbarrões`;
    const right = document.createElement('div');
    right.className = 'entry-result';
    right.textContent = record.reached ? `+${record.reward.toFixed(1)}` : record.reward.toFixed(1);
    left.append(label, sub);
    el.append(left, right);
    journal.append(el);
  }
}

function plotLine(context, points, color, width, xFn, yFn) {
  if (points.length < 1) return;
  context.beginPath();
  points.forEach((point, i) => {
    const x = xFn(point, i);
    const y = yFn(point, i);
    if (i === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  });
  if (points.length === 1) context.lineTo(xFn(points[0], 0) + .1, yFn(points[0], 0));
  context.strokeStyle = color;
  context.lineWidth = width;
  context.lineJoin = 'round';
  context.lineCap = 'round';
  context.stroke();
}

function renderChart() {
  const bounds = chart.getBoundingClientRect();
  const w = Math.max(bounds.width, 50);
  const h = Math.max(bounds.height, 80);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  chart.width = Math.round(w * dpr);
  chart.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const pad = { left: 36, right: 34, top: 19, bottom: 29 };
  const cw = w - pad.left - pad.right;
  const ch = h - pad.top - pad.bottom;
  ctx.font = '10px Segoe UI, Arial, sans-serif';
  ctx.textBaseline = 'middle';
  if (!model.episodes.length) {
    ctx.fillStyle = '#98a293';
    ctx.textAlign = 'center';
    ctx.fillText('As curvas aparecerão quando o treinamento começar', w / 2, h / 2);
    return;
  }
  const episodes = model.episodes.slice(-220);
  const smoothed = episodes.map((e, index) => {
    const start = Math.max(0, index - 19);
    const window = episodes.slice(start, index + 1);
    return { episode: e.episode,
      reward: recentAverage(window, (item) => item.reward),
      success: recentAverage(window, (item) => Number(item.reached)) * 100 };
  });
  const allRewards = smoothed.map((e) => e.reward);
  const rMin = Math.floor((Math.min(0, ...allRewards) - 2) / 10) * 10;
  const rMax = Math.ceil((Math.max(35, ...allRewards) + 2) / 10) * 10;
  const x = (v, i) => pad.left + (smoothed.length === 1 ? cw / 2 : (i / (smoothed.length - 1)) * cw);
  const yReward = (e) => pad.top + (1 - (e.reward - rMin) / (rMax - rMin)) * ch;
  const ySuccess = (e) => pad.top + (1 - e.success / 100) * ch;
  ctx.textAlign = 'right';
  for (let i = 0; i < 5; i++) {
    const py = pad.top + ch * i / 4;
    ctx.beginPath();
    ctx.strokeStyle = '#edf0e7';
    ctx.lineWidth = 1;
    ctx.moveTo(pad.left, py);
    ctx.lineTo(w - pad.right, py);
    ctx.stroke();
    ctx.fillStyle = '#9ba499';
    ctx.fillText(String(Math.round(rMax + (rMin - rMax) * i / 4)), pad.left - 7, py);
    ctx.textAlign = 'left';
    ctx.fillText(`${100 - i * 25}%`, w - pad.right + 6, py);
    ctx.textAlign = 'right';
  }
  ctx.fillStyle = '#9ba499';
  ctx.textAlign = 'center';
  ctx.fillText(`ep. ${episodes[0].episode}`, pad.left + 8, h - 11);
  ctx.fillText(`ep. ${episodes[episodes.length - 1].episode}`, w - pad.right - 8, h - 11);
  plotLine(ctx, smoothed, '#e9a36d', 2.6, x, yReward);
  plotLine(ctx, smoothed, '#6d9e62', 2.6, x, ySuccess);
}

function setStatus(kind, text) {
  const badge = $('statusBadge');
  badge.className = `status-badge status-${kind}`;
  badge.innerHTML = `<span class="status-dot"></span> ${text}`;
}
function toast(message) {
  const el = $('toast');
  el.textContent = message;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 3300);
}
function refreshEverything(refreshComparison = false) {
  renderBoard();
  renderMetrics();
  renderQ();
  renderJournal();
  renderChart();
  if (refreshComparison) renderComparison();
}

function pauseTraining() {
  if (trainingTimer !== null) {
    clearInterval(trainingTimer);
    trainingTimer = null;
  }
  model.running = false;
  $('trainLabel').textContent = 'Continuar treinamento';
  $('trainIcon').textContent = '▶';
  if (!model.replaying) setStatus('paused', 'Pausado');
}

function stopReplay() {
  if (replayTimer !== null) {
    clearInterval(replayTimer);
    replayTimer = null;
  }
  model.replaying = false;
  $('replayBtn').disabled = false;
}

function trainingTick() {
  const speed = Number($('speed').value);
  const budget = SPEED_STEPS[speed - 1];
  let finished = 0;
  for (let i = 0; i < budget; i++) {
    if (nextLearningStep()) finished++;
  }
  renderBoard();
  renderQ();
  if (finished > 0) {
    renderMetrics();
    renderJournal();
    renderChart();
    if (model.episodes.length <= 2 || model.episodes.length % 20 < finished) {
      renderComparison();
    }
  }
}

function toggleTraining() {
  if (model.running) {
    pauseTraining();
    return;
  }
  stopReplay();
  model.displayPath = model.current?.path || [copyPos(HOME)];
  model.viewPos = model.current?.pos || copyPos(HOME);
  model.running = true;
  setStatus('learning', 'Aprendendo ao vivo');
  $('trainLabel').textContent = 'Pausar treinamento';
  $('trainIcon').textContent = 'Ⅱ';
  trainingTimer = setInterval(trainingTick, 70);
}

function oneEpisode() {
  pauseTraining();
  stopReplay();
  const initial = model.episodes.length;
  while (model.episodes.length === initial) nextLearningStep();
  refreshEverything(true);
  const last = model.episodes.at(-1);
  toast(last.reached ? `Episódio ${last.episode}: cenoura encontrada! 🥕` : `Episódio ${last.episode}: ainda não encontrou a cenoura.`);
}

function replay() {
  pauseTraining();
  stopReplay();
  const result = runGreedy();
  model.replaying = true;
  model.displayPath = [copyPos(HOME)];
  model.viewPos = copyPos(HOME);
  let index = 0;
  $('replayBtn').disabled = true;
  setStatus('replay', 'Mostrando o que aprendeu');
  renderBoard();
  replayTimer = setInterval(() => {
    index++;
    model.displayPath = result.path.slice(0, index + 1);
    model.viewPos = copyPos(result.path[Math.min(index, result.path.length - 1)]);
    renderBoard();
    renderQ();
    if (index >= result.path.length - 1) {
      stopReplay();
      setStatus('paused', 'Demonstração concluída');
      toast(result.reached
        ? `Aprendeu! Chegou à cenoura em ${result.steps} passos. 🥕`
        : 'Ainda não conseguiu. Tente treinar mais episódios e assista novamente.');
    }
  }, 125);
}

function reset() {
  if (trainingTimer !== null) clearInterval(trainingTimer);
  trainingTimer = null;
  stopReplay();
  model = freshModel();
  $('trainLabel').textContent = 'Começar treinamento';
  $('trainIcon').textContent = '▶';
  setStatus('waiting', 'Aguardando');
  refreshEverything(true);
  toast('Cérebro reiniciado! Agora ele vai aprender novamente.');
}

function exportResults() {
  if (!model.episodes.length) {
    toast('Treine ao menos um episódio antes de exportar.');
    return;
  }
  const header = 'episodio;sucesso;movimentos;recompensa;colisoes;exploracao_epsilon;inicio_x;inicio_y';
  const lines = model.episodes.map((e) => [
    e.episode, e.reached ? 1 : 0, e.steps,
    e.reward.toFixed(3).replace('.', ','), e.wallHits,
    e.epsilon.toFixed(5).replace('.', ','), e.start.x, e.start.y
  ].join(';'));
  const csv = '\ufeff' + [header, ...lines].join('\r\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = `little-brain-resultados-${model.episodes.length}-episodios.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast('Resultados CSV exportados!');
}

function init() {
  model = freshModel();
  createBoard();
  $('trainBtn').addEventListener('click', toggleTraining);
  $('oneBtn').addEventListener('click', oneEpisode);
  $('replayBtn').addEventListener('click', replay);
  $('resetBtn').addEventListener('click', reset);
  $('compareBtn').addEventListener('click', () => { renderComparison(); toast('Comparação atualizada com a política aprendida!'); });
  $('exportBtn').addEventListener('click', exportResults);
  $('speed').addEventListener('input', (e) => {
    $('speedName').textContent = SPEED_NAMES[Number(e.target.value) - 1];
  });
  window.addEventListener('resize', renderChart);
  refreshEverything(true);
}

document.addEventListener('DOMContentLoaded', init);
