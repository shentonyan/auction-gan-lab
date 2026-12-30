(() => {
  const $ = (id) => document.getElementById(id);
  const palette = { coral: '#16976d', mint: '#a767b5', discriminator: '#6799c5', grid: '#edf0ee', text: '#8d989d', ink: '#68757b' };
  const marketLabels = { uniform: '均匀估值', bimodal: '双峰估值', skewed: '偏态估值' };
  const els = {
    bidders: $('bidders'), biddersValue: $('biddersValue'), noise: $('noise'), noiseValue: $('noiseValue'), market: $('market'),
    ruleNote: $('ruleNote'), epoch: $('epochCount'), state: $('trainingState'), progress: $('progressBar'), dLoss: $('dLoss'), gLoss: $('gLoss'), quality: $('quality'),
    train: $('trainButton'), step: $('stepButton'), stop: $('stopButton'), toast: $('toast')
  };
  let rule = 'first', generator, discriminator, combined, discriminatorOptimizer, generatorOptimizer, real = [], generated = [], lossesD = [], lossesG = [], epoch = 0;
  let running = false, trainingNow = false, toastTimer, refreshTimer, loopId = 0;
  let canTrain = false;
  let sampleEpoch = 0;
  let decisionSurface = null, generatorManifold = null;

  function gaussian() { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function valuation() {
    if (els.market.value === 'bimodal') return clamp(Math.random() < .56 ? .31 + gaussian() * .105 : .72 + gaussian() * .105, .015, .99);
    if (els.market.value === 'skewed') return clamp(Math.pow(Math.random(), 1.85), .01, .99);
    return .015 + Math.random() * .97;
  }
  function clamp(x, lo, hi) { return Math.max(lo, Math.min(hi, x)); }
  function condition() { return { rule: rule === 'second' ? 1 : 0, n: Number(els.bidders.value), noise: Number(els.noise.value) / 100 }; }
  function sampleMarket(count = 256) {
    const c = condition();
    return Array.from({ length: count }, () => {
      const value = valuation();
      const ideal = c.rule ? 1 : (c.n - 1) / c.n;
      const ratio = clamp(ideal + gaussian() * c.noise * (c.rule ? .2 : .36), .04, 1.04);
      return { value, ratio, bid: value * ratio };
    });
  }
  function initModel() {
    if (!window.tf) return false;
    disposeModels();
    const tf = window.tf;
    const gi = tf.input({ shape: [10] });
    let gx = tf.layers.dense({ units: 32, activation: 'relu', kernelInitializer: 'glorotUniform' }).apply(gi);
    gx = tf.layers.dense({ units: 32, activation: 'relu' }).apply(gx);
    const go = tf.layers.dense({ units: 2, activation: 'sigmoid' }).apply(gx);
    generator = tf.model({ inputs: gi, outputs: go });

    const di = tf.input({ shape: [4] });
    let dx = tf.layers.dense({ units: 32, activation: 'relu' }).apply(di);
    dx = tf.layers.dense({ units: 32, activation: 'relu' }).apply(dx);
    const dout = tf.layers.dense({ units: 1, activation: 'sigmoid' }).apply(dx);
    discriminator = tf.model({ inputs: di, outputs: dout });
    discriminatorOptimizer = tf.train.adam(.0007, .5);
    discriminator.compile({ optimizer: discriminatorOptimizer, loss: 'binaryCrossentropy' });
    discriminator.trainable = false;
    const noiseInput = tf.input({ shape: [8] });
    const conditionInput = tf.input({ shape: [2] });
    const ci = tf.layers.concatenate().apply([noiseInput, conditionInput]);
    const fake = generator.apply(ci);
    const joined = tf.layers.concatenate().apply([fake, conditionInput]);
    const validity = discriminator.apply(joined);
    combined = tf.model({ inputs: [noiseInput, conditionInput], outputs: validity });
    generatorOptimizer = tf.train.adam(.0007, .5);
    combined.compile({ optimizer: generatorOptimizer, loss: 'binaryCrossentropy' });
    discriminator.trainable = true;
    return true;
  }
  function disposeModels() {
    // The combined model shares both networks' layers. Disposing all three
    // containers separately disposes shared Layers more than once in tfjs.
    if (combined) combined.dispose();
    else { if (generator) generator.dispose(); if (discriminator) discriminator.dispose(); }
    if (discriminatorOptimizer) discriminatorOptimizer.dispose();
    if (generatorOptimizer) generatorOptimizer.dispose();
    generator = discriminator = combined = null;
    discriminatorOptimizer = generatorOptimizer = null;
  }
  function genConditions(count, noise = true) {
    const c = condition();
    return Array.from({ length: count }, () => [...Array.from({ length: 8 }, () => noise ? Math.random() * 2 - 1 : 0), c.rule, (c.n - 2) / 18]);
  }
  function packDiscriminator(samples) {
    const c = condition();
    return samples.map((s) => [s.value, s.ratio, c.rule, (c.n - 2) / 18]);
  }
  function getGenerated(count = 256) {
    if (!generator) return [];
    const tf = window.tf;
    const input = tf.tensor2d(genConditions(count));
    const output = generator.predict(input);
    const values = output.dataSync();
    const samples = Array.from({ length: count }, (_, i) => ({ value: values[i * 2], ratio: values[i * 2 + 1] * 1.05, bid: values[i * 2] * values[i * 2 + 1] * 1.05 }));
    input.dispose(); output.dispose();
    return samples;
  }
  function refreshGenerated() {
    // Continuous training redraws every fourth epoch. Keep the snapshot's
    // own iteration for exports taken between redraws.
    generated = getGenerated(256);
    sampleEpoch = epoch;
  }
  function scalar(x) { if (Array.isArray(x)) return scalar(x[0]); if (x && typeof x.dataSync === 'function') { const v = x.dataSync()[0]; x.dispose(); return v; } return Number(x); }
  async function trainOne() {
    if (!generator || trainingNow) return false;
    trainingNow = true;
    const tf = window.tf, batch = 64, c = condition(), owned = [];
    const keep = (tensor) => { owned.push(tensor); return tensor; };
    try {
      const realX = keep(tf.tensor2d(packDiscriminator(sampleMarket(batch))));
      const realY = keep(tf.ones([batch, 1]));
      const gIn = keep(tf.tensor2d(genConditions(batch)));
      const fakePair = keep(generator.predict(gIn));
      const ruleCol = keep(tf.fill([batch, 1], c.rule));
      const nCol = keep(tf.fill([batch, 1], (c.n - 2) / 18));
      const fakeX = keep(tf.concat([fakePair, ruleCol, nCol], 1));
      const fakeY = keep(tf.zeros([batch, 1]));
      const dInput = keep(tf.concat([realX, fakeX], 0));
      const dTargets = keep(tf.concat([realY, fakeY], 0));
      const dl = scalar(await discriminator.trainOnBatch(dInput, dTargets));
      const noiseInput = keep(tf.slice(gIn, [0, 0], [-1, 8]));
      const conditionInput = keep(tf.slice(gIn, [0, 8], [-1, 2]));
      const gTargets = keep(tf.ones([batch, 1]));
      const gl = scalar(await combined.trainOnBatch([noiseInput, conditionInput], gTargets));
      if (!Number.isFinite(dl) || !Number.isFinite(gl)) throw new Error(`损失值异常（D=${dl}, G=${gl}）。可重置模型后再训练。`);
      epoch += 1; lossesD.push(dl); lossesG.push(gl);
      if (lossesD.length > 2000) { lossesD.shift(); lossesG.shift(); }
      return true;
    } finally {
      owned.forEach((tensor) => { if (tensor && !tensor.isDisposedInternal) tensor.dispose(); });
      trainingNow = false;
    }
  }
  function fitCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(rect.width * ratio), height = Math.round(rect.height * ratio);
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    const ctx = canvas.getContext('2d'); ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return { ctx, w: rect.width, h: rect.height };
  }
  function axes(ctx, w, h, xLabel, yLabel, maxX = 1, maxY = 1) {
    const p = { l: 32, r: 8, t: 8, b: 27 }, cw = w - p.l - p.r, ch = h - p.t - p.b;
    ctx.clearRect(0, 0, w, h); ctx.font = '8px "DM Mono", monospace'; ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = p.t + ch * i / 4; ctx.strokeStyle = palette.grid; ctx.beginPath(); ctx.moveTo(p.l, y); ctx.lineTo(w - p.r, y); ctx.stroke();
      ctx.fillStyle = palette.text; ctx.textAlign = 'right'; ctx.fillText((maxY * (1 - i / 4)).toFixed(maxY <= 10 ? 1 : 0), p.l - 6, y + 3);
      const x = p.l + cw * i / 4; ctx.strokeStyle = palette.grid; ctx.beginPath(); ctx.moveTo(x, p.t); ctx.lineTo(x, p.t + ch); ctx.stroke();
      ctx.textAlign = 'center'; ctx.fillStyle = palette.text; ctx.fillText((maxX * i / 4).toFixed(maxX <= 10 ? 1 : 0), x, h - 13);
    }
    ctx.fillStyle = palette.ink; ctx.font = '8px "Noto Sans SC", sans-serif'; ctx.textAlign = 'center'; ctx.fillText(xLabel, p.l + cw / 2, h - 1);
    ctx.save(); ctx.translate(9, p.t + ch / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(yLabel, 0, 0); ctx.restore();
    return { p, cw, ch };
  }
  function drawScatter() {
    const plot = fitCanvas($('scatterChart')); if (!plot) return;
    const { ctx, w, h } = plot, { p, cw, ch } = axes(ctx, w, h, '估值', '报价');
    if (decisionSurface) {
      const cellW = cw / decisionSurface.size, cellH = ch / decisionSurface.size;
      decisionSurface.values.forEach((score, i) => {
        const strength = Math.abs(score - .5) * .64;
        const color = score >= .5 ? [22, 151, 109] : [167, 103, 181];
        ctx.fillStyle = `rgba(${color[0]},${color[1]},${color[2]},${strength})`;
        ctx.fillRect(p.l + (i % decisionSurface.size) * cellW, p.t + Math.floor(i / decisionSurface.size) * cellH, cellW + .5, cellH + .5);
      });
      ctx.strokeStyle = palette.grid; ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) { const x = p.l + cw * i / 4, y = p.t + ch * i / 4; ctx.beginPath(); ctx.moveTo(x, p.t); ctx.lineTo(x, p.t + ch); ctx.moveTo(p.l, y); ctx.lineTo(p.l + cw, y); ctx.stroke(); }
    }
    const dots = (arr, color) => { ctx.fillStyle = color; arr.forEach((s) => { const x = p.l + clamp(s.value, 0, 1) * cw, y = p.t + ch - clamp(s.bid, 0, 1) * ch; ctx.globalAlpha = .57; ctx.beginPath(); ctx.arc(x, y, 2.1, 0, Math.PI * 2); ctx.fill(); }); ctx.globalAlpha = 1; };
    dots(real, palette.coral); dots(generated, palette.mint);
  }
  function refreshDecisionSurface() {
    if (!discriminator) return;
    const tf = window.tf, size = 28, c = condition();
    const inputs = [];
    for (let row = 0; row < size; row++) for (let col = 0; col < size; col++) {
      const value = (col + .5) / size, bid = 1 - (row + .5) / size;
      inputs.push([value, bid / Math.max(value, .04), c.rule, (c.n - 2) / 18]);
    }
    const batch = tf.tensor2d(inputs); let output;
    try { output = discriminator.predict(batch); decisionSurface = { size, values: Array.from(output.dataSync()) }; }
    finally { batch.dispose(); if (output) output.dispose(); }
  }
  function refreshGeneratorManifold() {
    if (!generator) return;
    const tf = window.tf, size = 9, c = condition(), inputs = [];
    for (let row = 0; row < size; row++) for (let col = 0; col < size; col++) {
      const z = Array(8).fill(0); z[0] = (col / (size - 1)) * 2 - 1; z[1] = (row / (size - 1)) * 2 - 1;
      inputs.push([...z, c.rule, (c.n - 2) / 18]);
    }
    const batch = tf.tensor2d(inputs); let output;
    try {
      output = generator.predict(batch); const data = output.dataSync();
      generatorManifold = Array.from({length:size*size}, (_,i) => ({value:data[i*2], bid:data[i*2]*data[i*2+1]*1.05}));
    } finally { batch.dispose(); if (output) output.dispose(); }
  }
  function drawGeneratorManifold() {
    const plot = fitCanvas($('generatorPreview')); if (!plot || !generatorManifold) return;
    const {ctx,w,h} = plot, size = 9, point = (row,col) => generatorManifold[row*size+col];
    ctx.clearRect(0,0,w,h); ctx.strokeStyle='rgba(154,105,171,.62)'; ctx.lineWidth=.8;
    for (let i=0;i<size;i++) {
      ctx.beginPath(); for(let j=0;j<size;j++){const p=point(i,j),x=3+p.value*(w-6),y=h-3-p.bid*(h-6); if(!j)ctx.moveTo(x,y);else ctx.lineTo(x,y);} ctx.stroke();
      ctx.beginPath(); for(let j=0;j<size;j++){const p=point(j,i),x=3+p.value*(w-6),y=h-3-p.bid*(h-6); if(!j)ctx.moveTo(x,y);else ctx.lineTo(x,y);} ctx.stroke();
    }
  }
  function histogram(arr, bins = 12) { const counts = new Array(bins).fill(0); arr.forEach((s) => { const i = clamp(Math.floor(s.ratio / 1.2 * bins), 0, bins - 1); counts[i]++; }); return counts.map((x) => x / Math.max(1, arr.length)); }
  function drawDensity() {
    const plot = fitCanvas($('densityChart')); if (!plot) return;
    const { ctx, w, h } = plot, bins = 12, realBins = histogram(real, bins), fakeBins = histogram(generated, bins), max = Math.max(.15, ...realBins, ...fakeBins) * 1.15;
    const { p, cw, ch } = axes(ctx, w, h, '报价 / 估值', '样本占比', 1.2, max);
    const bw = cw / bins;
    const bars = (values, color, offset) => values.forEach((v, i) => { ctx.fillStyle = color; ctx.globalAlpha = .76; ctx.fillRect(p.l + i * bw + offset, p.t + ch - v / max * ch, bw * .35, v / max * ch); });
    bars(realBins, palette.coral, bw * .12); bars(fakeBins, palette.mint, bw * .52); ctx.globalAlpha = 1;
  }
  function drawLoss() {
    const plot = fitCanvas($('lossChart')); if (!plot) return;
    const { ctx, w, h } = plot, max = Math.max(2, ...lossesD, ...lossesG) * 1.08;
    const { p, cw, ch } = axes(ctx, w, h, '训练迭代', '损失值', Math.max(100, epoch), max);
    const line = (values, color) => { if (values.length < 2) return; ctx.strokeStyle = color; ctx.lineWidth = 1.7; ctx.lineJoin = 'round'; ctx.beginPath(); const start = Math.max(0, epoch - values.length); values.forEach((v, i) => { const x = p.l + (start + i) / Math.max(100, epoch) * cw, y = p.t + ch - v / max * ch; if (!i) ctx.moveTo(x, y); else ctx.lineTo(x, y); }); ctx.stroke(); };
    line(lossesD, palette.discriminator); line(lossesG, palette.mint);
  }
  function drawModelPreviews() {
    const drawSamples = (id, samples, color) => {
      const plot = fitCanvas($(id)); if (!plot) return;
      const { ctx, w, h } = plot; ctx.clearRect(0, 0, w, h); ctx.fillStyle = color;
      samples.forEach((s) => { ctx.globalAlpha = .7; ctx.beginPath(); ctx.arc(4 + clamp(s.value, 0, 1) * (w - 8), h - 4 - clamp(s.bid, 0, 1) * (h - 8), 1.4, 0, Math.PI * 2); ctx.fill(); }); ctx.globalAlpha = 1;
    };
    drawSamples('generatedPreview', generated, palette.mint);
    drawGeneratorManifold();
    const plot = fitCanvas($('discriminatorPreview'));
    if (plot && decisionSurface) {
      const { ctx, w, h } = plot; ctx.clearRect(0, 0, w, h);
      decisionSurface.values.forEach((score, i) => {
        const color = score >= .5 ? '22,151,109' : '167,103,181';
        ctx.fillStyle = `rgba(${color},${Math.abs(score - .5) * .8})`;
        ctx.fillRect((i % decisionSurface.size) * w / decisionSurface.size, Math.floor(i / decisionSurface.size) * h / decisionSurface.size, w / decisionSurface.size + .3, h / decisionSurface.size + .3);
      });
    }
  }
  function evaluate(arr) {
    const n = condition().n, groups = Math.floor(arr.length / n); let revenue = 0, efficient = 0, count = 0;
    for (let g = 0; g < groups; g++) {
      const lot = arr.slice(g * n, (g + 1) * n).slice().sort((a, b) => b.bid - a.bid);
      if (lot.length < 2) continue;
      revenue += rule === 'first' ? lot[0].bid : lot[1].bid;
      const bestValue = Math.max(...lot.map((x) => x.value)); if (lot[0].value >= bestValue - 1e-9) efficient++;
      count++;
    }
    return { revenue: count ? revenue / count : 0, efficiency: count ? efficient / count : 0 };
  }
  function csvCell(value) {
    const text = String(value === undefined || value === null ? '' : value);
    return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  }
  function exportSamples() {
    if (!real.length) { showToast('模拟市场尚未生成，请稍候再试'); return; }
    const c = condition(), market = evaluate(real), fake = generated.length ? evaluate(generated) : null;
    const last = (arr) => (arr.length ? arr[arr.length - 1].toFixed(4) : '—');
    const rows = [
      // Keep existing metadata positions and the line-15 header for skiprows=14 readers.
      ['# BidLab 数据导出', '# 样本状态', !fake ? '仅模拟市场' : sampleEpoch ? '已训练' : '模型未训练',
       '# 生成样本迭代', fake ? sampleEpoch : '—'],
      ['# 导出时间', new Date().toISOString()],
      ['# 拍卖机制', c.rule ? '第二价格' : '第一价格'], ['# 估值市场', marketLabels[els.market.value] || els.market.value],
      ['# 竞买人数', c.n], ['# 报价噪声', els.noise.value], ['# 训练迭代', epoch],
      ['# 判别器损失', last(lossesD)], ['# 生成器损失', last(lossesG)],
      ['# 平均成交价 · 市场', market.revenue.toFixed(4)], ['# 平均成交价 · 生成', fake ? fake.revenue.toFixed(4) : '—'],
      ['# 配置效率 · 市场', `${(market.efficiency * 100).toFixed(2)}%`], ['# 配置效率 · 生成', fake ? `${(fake.efficiency * 100).toFixed(2)}%` : '—'],
      [], ['来源', '序号', '估值', '报价', '折扣率']
    ];
    const push = (source, arr) => arr.forEach((s, i) => rows.push([source, i + 1, s.value.toFixed(6), s.bid.toFixed(6), s.ratio.toFixed(6)]));
    push('market', real); push('generated', generated);
    const csv = `\ufeff${rows.map((row) => row.map(csvCell).join(',')).join('\r\n')}\r\n`;
    const stamp = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '');
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url; link.download = `bidlab-${stamp}.csv`;
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast(`已导出 ${real.length + generated.length} 条样本`);
  }
  function updateMetrics() {
    const a = evaluate(real);
    $('realRevenue').textContent = a.revenue.toFixed(3);
    $('realEfficiency').textContent = `${Math.round(a.efficiency * 100)}%`;
    const quality = $('quality'), insight = $('insightText');
    if (!generated.length) {
      $('fakeRevenue').textContent = $('fakeEfficiency').textContent = '—';
      quality.textContent = '不可用';
      insight.textContent = '模型未加载。仍可调整拍卖参数，查看和导出模拟市场样本。联网刷新后可重试训练。';
      return;
    }
    const b = evaluate(generated);
    $('fakeRevenue').textContent = b.revenue.toFixed(3);
    $('fakeEfficiency').textContent = `${Math.round(b.efficiency * 100)}%`;
    const h1 = histogram(real), h2 = histogram(generated), gap = h1.reduce((s, x, i) => s + Math.abs(x - h2[i]), 0) / 2;
    if (!sampleEpoch) { quality.textContent = '待训练'; insight.textContent = '紫色样本来自尚未训练的生成器。开始训练后，可以比较两组分布。'; }
    else if (epoch < 10) { quality.textContent = '学习中'; insight.textContent = '生成器正在探索估值与报价之间的关系。继续训练，观察两组分布逐步靠近。'; }
    else if (gap < .18) { quality.textContent = '分布接近'; insight.textContent = '生成样本的折扣率分布已接近模拟市场。成交价和配置效率仍会受抽样波动影响。'; }
    else { quality.textContent = '持续拟合'; insight.textContent = '生成样本仍与市场分布存在差异。试着增加迭代，或调整竞买人数与报价噪声。'; }
  }
  function render() { drawScatter(); drawDensity(); drawLoss(); drawModelPreviews(); updateMetrics(); }
  function showToast(message) { els.toast.textContent = message; els.toast.classList.add('visible'); clearTimeout(toastTimer); toastTimer = setTimeout(() => els.toast.classList.remove('visible'), 2400); }
  function setRuleNote() { els.ruleNote.textContent = rule === 'first' ? '第一价格拍卖下，竞买者需要在提高中标概率与压低支付价格之间权衡。' : '第二价格拍卖下，诚实报价是私人价值模型中的基准策略。'; }
  function updateSliders() {
    els.biddersValue.textContent = `${els.bidders.value} 人`;
    const n = Number(els.noise.value); els.noiseValue.textContent = n < 8 ? '低' : n < 25 ? '中等' : '高';
    [els.bidders, els.noise].forEach((input) => { const pct = (Number(input.value) - Number(input.min)) / (Number(input.max) - Number(input.min)) * 100; input.style.background = `linear-gradient(90deg,${palette.coral} ${pct}%,#e8e9e8 ${pct}%)`; });
  }
  function lockControls(pending) {
    els.train.disabled = els.step.disabled = els.stop.disabled = pending || !canTrain;
    $('exportCsv').disabled = pending;
  }
  function reset() {
    running = false;
    epoch = 0; lossesD = []; lossesG = []; decisionSurface = null; generatorManifold = null; $('trainingError').hidden = true; els.epoch.textContent = '0000'; els.dLoss.textContent = '—'; els.gLoss.textContent = '—'; els.state.textContent = '等待开始'; els.progress.style.width = '0%';
    real = sampleMarket(256); generated = []; sampleEpoch = 0; $('sampleCount').textContent = String(real.length);
    if (canTrain) {
      try {
        if (!initModel()) throw new Error('模型库不可用');
        refreshDecisionSurface(); refreshGeneratorManifold();
        refreshGenerated();
      } catch (err) {
        console.error(err);
        canTrain = false;
        decisionSurface = generatorManifold = null;
      }
    }
    els.state.textContent = canTrain ? '模型就绪' : '仅模拟市场';
    els.train.title = canTrain ? '开始训练' : '模型不可用';
    $('exportCsv').title = canTrain ? '导出当前模拟市场与生成样本（CSV）' : '仅导出模拟市场（CSV）';
    document.body.classList.toggle('market-only', !canTrain);
    lockControls(false);
    render();
  }
  async function startLoop() {
    if (running) return;
    if (!generator) { showToast('模型尚未准备好，请稍候片刻'); return; }
    running = true; const thisLoop = ++loopId; $('trainingError').hidden = true; els.train.disabled = true; els.state.textContent = '正在对抗训练';
    const loop = async () => {
      if (!running || thisLoop !== loopId) return;
      try {
        const ok = await trainOne(); if (!running || thisLoop !== loopId) return;
        if (!ok) { setTimeout(loop, 80); return; }
        els.epoch.textContent = String(epoch).padStart(4, '0'); els.dLoss.textContent = lossesD.at(-1).toFixed(3); els.gLoss.textContent = lossesG.at(-1).toFixed(3); els.progress.style.width = `${Math.min(100, epoch / 2)}%`;
        if (epoch % 4 === 0) refreshGenerated();
        if (epoch % 8 === 0 || !decisionSurface) { refreshDecisionSurface(); refreshGeneratorManifold(); }
        if (epoch % 4 === 0) render();
        setTimeout(loop, 35);
      } catch (err) { reportTrainingError(err); }
    };
    els.train.title = '训练进行中'; loop();
  }
  async function singleStep() {
    if (!generator || trainingNow || running) { showToast(running ? '请先暂停连续训练，再执行单步迭代' : '模型正在准备，请稍候'); return; }
    $('trainingError').hidden = true;
    els.state.textContent = '单步训练中';
    try {
      await trainOne(); els.epoch.textContent = String(epoch).padStart(4, '0'); els.dLoss.textContent = lossesD.at(-1).toFixed(3); els.gLoss.textContent = lossesG.at(-1).toFixed(3); els.progress.style.width = `${Math.min(100, epoch / 2)}%`;
      refreshGenerated(); refreshDecisionSurface(); refreshGeneratorManifold(); render(); els.state.textContent = '单步完成';
    } catch (err) { reportTrainingError(err); }
  }
  function reportTrainingError(err) {
    running = false; loopId += 1; trainingNow = false; els.train.disabled = false; els.train.title = '继续训练';
    els.state.textContent = '训练已暂停 · 出现错误';
    const detail = err && err.message ? `${err.name || 'Error'}: ${err.message}` : String(err);
    $('trainingError').textContent = `训练中断：${detail}`; $('trainingError').hidden = false;
    console.error('BidLab training interrupted:', err); showToast(`训练已暂停：${detail.slice(0, 130)}`);
  }
  function scheduleReset() {
    clearTimeout(refreshTimer); running = false; loopId += 1; updateSliders();
    // The displayed samples still belong to the preceding parameter set.
    lockControls(true);
    const apply = () => {
      if (trainingNow) { refreshTimer = setTimeout(apply, 70); return; }
      reset(); showToast(canTrain ? '市场参数已更新，模型已重置' : '模拟市场已更新');
    };
    refreshTimer = setTimeout(apply, 180);
  }

  document.querySelectorAll('.segment').forEach((button) => button.addEventListener('click', () => {
    document.querySelectorAll('.segment').forEach((b) => { b.classList.remove('selected'); b.setAttribute('aria-pressed', 'false'); });
    button.classList.add('selected'); button.setAttribute('aria-pressed', 'true'); rule = button.dataset.rule; setRuleNote(); scheduleReset();
  }));
  [els.bidders, els.noise, els.market].forEach((input) => input.addEventListener('input', scheduleReset));
  $('resetData').addEventListener('click', () => { scheduleReset(); });
  $('exportCsv').addEventListener('click', exportSamples);
  els.train.addEventListener('click', startLoop);
  els.step.addEventListener('click', singleStep);
  els.stop.addEventListener('click', () => { running = false; loopId += 1; els.train.disabled = false; els.train.title = '继续训练'; els.state.textContent = '训练已暂停'; });
  window.addEventListener('resize', () => requestAnimationFrame(render));

  async function boot() {
    updateSliders(); setRuleNote(); lockControls(true);
    if (window.tf) {
      try { await window.tf.ready(); canTrain = true; }
      catch (err) { console.error(err); }
    }
    clearTimeout(refreshTimer);
    reset();
    if (!canTrain) showToast('模型未加载，当前仅显示模拟市场');
  }
  boot();
})();
