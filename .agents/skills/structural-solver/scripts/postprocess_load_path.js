(() => {
  const byId = (id) => document.getElementById(id);
  const model = JSON.parse(byId("result-data").textContent);
  const path = model.loadPath;
  if (!path) return;

  const fmt = (x) => Number(x.toPrecision(5)).toString();
  const chart = byId("path-plot");
  const driveSelect = byId("path-drive");
  const stepSelect = byId("path-step");
  const context = chart.getContext("2d");
  let screenPoints = [];
  const last = path.steps.length - 1;
  byId("analysis-grid").classList.add("analysis-grid--path");
  byId("load-path").hidden = false;
  const status = byId("path-status");
  status.textContent = path.unmetScale === null
    ? "已完成所请求的加载路径"
    : `求解在位移倍数 ${fmt(path.finalScale)} 停止 · 下一未完成倍数 ${fmt(path.unmetScale)}`;
  status.classList.toggle("path-stop", path.unmetScale !== null);
  byId("path-field-scope").textContent = `3D 云图对应末步，位移倍数 ${fmt(path.finalScale)}。`;
  path.drives.forEach(({ face, axis }, i) => driveSelect.add(new Option(`${face} · ${axis.toUpperCase()}`, i)));
  const withReference = path.drives.findIndex((d) => d.reference);
  driveSelect.value = withReference < 0 ? "0" : String(withReference);
  path.steps.forEach((step, i) => {
    const kind = i === 0 ? "初始" : step.requested ? "请求步" : "自动细分";
    stepSelect.add(new Option(`倍数 ${fmt(step.scale)} · ${kind}`, i));
  });
  stepSelect.value = String(last);

  function axisBounds(values) {
    const lo = values.reduce((a, b) => Math.min(a, b));
    const hi = values.reduce((a, b) => Math.max(a, b));
    if (lo === hi) {
      const pad = Math.abs(lo) * .1 || 1;
      return { min: lo - pad, max: hi + pad, ticks: [lo - pad, lo, hi + pad] };
    }
    const ideal = (hi - lo) / 4;
    const base = 10 ** Math.floor(Math.log10(ideal));
    const step = [1, 2, 2.5, 5, 10].find((n) => n * base >= ideal) * base;
    const minTick = Math.floor(lo / step + 1e-10);
    const maxTick = Math.ceil(hi / step - 1e-10);
    return { min: minTick * step, max: maxTick * step,
      ticks: Array.from({ length: maxTick - minTick + 1 }, (_, i) => (minTick + i) * step) };
  }

  function draw(drive, selected) {
    if (!context) return;
    const width = chart.clientWidth;
    const height = chart.clientHeight;
    if (!width || !height) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    chart.width = Math.round(width * ratio);
    chart.height = Math.round(height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.font = "11px sans-serif";
    const reference = drive.reference;
    const x = axisBounds(drive.x.concat(reference?.x || []));
    const y = axisBounds(drive.y.concat(reference?.y || []));
    const left = 22 + Math.max(...y.ticks.map((n) => context.measureText(fmt(n)).width));
    const right = width - 18;
    const top = 17;
    const bottom = height - 45;
    const posX = (n) => left + (n - x.min) * (right - left) / (x.max - x.min);
    const posY = (n) => bottom - (n - y.min) * (bottom - top) / (y.max - y.min);
    context.lineWidth = 1;
    context.strokeStyle = "#dce3e1";
    context.fillStyle = "#425752";
    context.textBaseline = "middle";
    context.textAlign = "right";
    for (const tick of y.ticks) {
      const at = posY(tick);
      context.beginPath();
      context.moveTo(left, at);
      context.lineTo(right, at);
      context.stroke();
      context.fillText(fmt(tick), left - 5, at);
    }
    context.textAlign = "center";
    for (const tick of x.ticks) context.fillText(fmt(tick), posX(tick), bottom + 12);
    context.fillText(`指定位移 (${model.unit})`, (left + right) / 2, height - 9);
    context.textAlign = "left";
    context.fillText("反力 (N)", left, 7);

    function trace(xValues, yValues, color, dashed) {
      context.lineWidth = 2;
      context.strokeStyle = color;
      context.setLineDash(dashed ? [5, 3] : []);
      context.beginPath();
      context.moveTo(posX(xValues[0]), posY(yValues[0]));
      for (let i = 1; i < xValues.length; i++) context.lineTo(posX(xValues[i]), posY(yValues[i]));
      context.stroke();
      context.setLineDash([]);
    }
    if (reference) trace(reference.x, reference.y, "#af5f32", true);
    trace(drive.x, drive.y, "#12695d", false);
    screenPoints = drive.x.map((n, i) => [posX(n), posY(drive.y[i])]);
    for (let i = 0; i < screenPoints.length; i++) {
      const [px, py] = screenPoints[i];
      context.beginPath();
      context.arc(px, py, i === selected ? 5 : 2.7, 0, 2 * Math.PI);
      context.fillStyle = i === selected || path.steps[i].requested ? "#12695d" : "#fff";
      context.fill();
      context.strokeStyle = i === selected ? "#202e35" : "#12695d";
      context.lineWidth = i === selected ? 2 : 1;
      context.stroke();
    }
  }

  function update() {
    const drive = path.drives[Number(driveSelect.value)];
    const index = Number(stepSelect.value);
    const step = path.steps[index];
    byId("path-reference-key").hidden = !drive.reference;
    byId("path-reference-label").textContent = drive.reference?.label || "";
    byId("path-displacement").textContent = `${fmt(drive.x[index])} ${model.unit}`;
    byId("path-reaction").textContent = `${fmt(drive.y[index])} N`;
    byId("path-residual").textContent = fmt(step.residual);
    byId("path-energy").textContent = `${fmt(step.energy)} J`;
    draw(drive, index);
  }
  driveSelect.addEventListener("change", update);
  stepSelect.addEventListener("change", update);
  chart.addEventListener("click", (event) => {
    const box = chart.getBoundingClientRect();
    const x = event.clientX - box.left;
    const y = event.clientY - box.top;
    let nearest = -1;
    let distance = Infinity;
    screenPoints.forEach(([px, py], i) => {
      const current = Math.hypot(px - x, py - y);
      if (current < distance) {
        nearest = i;
        distance = current;
      }
    });
    if (nearest >= 0) {
      stepSelect.value = String(nearest);
      update();
    }
  });
  new ResizeObserver(update).observe(chart);
  update();
})();
