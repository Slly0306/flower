/* ==========================================================================
   CV-1 花卉图像分类系统 · 前端交互逻辑
   五大模块：数据管理 / 模型配置 / 训练管理 / 模型管理 / 推理预测
   ========================================================================== */

const $ = (id) => document.getElementById(id);
const STATE = {
  selectedModel: localStorage.getItem("flower_selected_model") || "custom_cnn",
  dataset: null,
  split: null,
  charts: { loss: null, acc: null },
  pollTimer: null,
  pendingFile: null,
  lastLogLen: 0,
  activeModelFile: null,
};

/* ------------------------------------------------------------------ 工具 */
async function api(url, options = {}) {
  const opts = { method: options.method || "GET", headers: {} };
  if (options.body instanceof FormData) {
    opts.body = options.body;
  } else if (options.body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(options.body);
  }
  const res = await fetch(url, opts);
  let data = null;
  try { data = await res.json(); } catch (e) { /* 非 JSON */ }
  if (!res.ok || (data && data.ok === false)) {
    throw new Error((data && data.message) || `请求失败（HTTP ${res.status}）`);
  }
  return data;
}

function toast(message, type = "ok", timeout = 3400) {
  const wrap = $("toastWrap");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  const icon = type === "ok" ? "✅" : type === "err" ? "⚠️" : "ℹ️";
  el.innerHTML = `<span>${icon}</span><span>${message}</span>`;
  wrap.appendChild(el);
  setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 320); }, timeout);
}

function thumbUrl(p) { return `/api/thumb?path=${encodeURIComponent(p)}`; }

function fmtPct(v) { return (v == null ? "—" : v + "%"); }

/* ------------------------------------------------------------------ 导航 */
function switchView(view, updateHash = true) {
  if (!$(`view-${view}`)) view = "data";
  document.querySelectorAll(".nav-item").forEach((b) =>
    b.classList.toggle("active", b.dataset.view === view));
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  $(`view-${view}`).classList.add("active");
  if (updateHash && location.hash !== `#/${view}`) {
    history.replaceState(null, "", `#/${view}`);
  }
  if (view === "manage") loadModelFiles();
  if (view === "train") refreshTrainState();
}

function initNav() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  window.addEventListener("hashchange", () => {
    const v = location.hash.replace("#/", "") || "data";
    switchView(v, false);
  });
}

/* ------------------------------------------------------------------ 全局状态 */
async function loadStatus() {
  try {
    const s = await api("/api/status");
    $("gpuName").textContent = s.device_name;
    $("deviceName").textContent = s.device;
    $("torchVer").textContent = s.torch_version.replace("+cpu", " (CPU)");
    $("gpuDot").classList.toggle("off", !s.cuda_available);
    STATE.activeModelFile = s.active_model ? s.active_model.file : null;
    if (s.dataset_root) $("datasetPath").value = s.dataset_root;
    if (s.dataset_found) {
      renderDatasetSummary(s.dataset_total, s.dataset_classes || null);
    }
    if (s.split) renderSplit(s.split, false);
    if (s.active_model) {
      $("resultModel").textContent = `当前模型：${s.active_model.file}`;
    }
  } catch (e) { /* 状态接口失败不阻塞 */ }
}

/* ================================================================ 数据管理 */
function initDataView() {
  $("btnLoadDataset").addEventListener("click", loadDataset);
  $("datasetPath").addEventListener("keydown", (e) => { if (e.key === "Enter") loadDataset(); });

  // 比例滑块联动（保持三者之和为 100）
  const ranges = { train: $("trainRange"), val: $("valRange"), test: $("testRange") };
  const labels = { train: $("trainVal"), val: $("valVal"), test: $("testVal") };
  const ratios = { train: 70, val: 15, test: 15 };

  function rebalance(changed) {
    const v = +ranges[changed].value;
    ratios[changed] = v;
    const others = Object.keys(ratios).filter((k) => k !== changed);
    const remain = 100 - v;
    const sumOthers = ratios[others[0]] + ratios[others[1]];
    if (sumOthers <= 0) {
      ratios[others[0]] = Math.round(remain / 2);
      ratios[others[1]] = remain - ratios[others[0]];
    } else {
      ratios[others[0]] = Math.round(remain * ratios[others[0]] / sumOthers);
      ratios[others[1]] = remain - ratios[others[0]];
    }
    Object.keys(ranges).forEach((k) => {
      ranges[k].value = ratios[k];
      labels[k].textContent = ratios[k] + "%";
    });
  }
  Object.keys(ranges).forEach((k) => ranges[k].addEventListener("input", () => rebalance(k)));

  $("btnSplit").addEventListener("click", doSplit);

  // 增强配置
  $("rotRange").addEventListener("input", (e) => { $("rotVal").textContent = e.target.value + "°"; });
  $("btnAugApply").addEventListener("click", applyAugment);
}

async function loadDataset() {
  const path = $("datasetPath").value.trim();
  if (!path) { toast("请先输入数据集路径", "err"); return; }
  const btn = $("btnLoadDataset");
  btn.disabled = true; btn.textContent = "加载中…";
  try {
    const data = await api("/api/data/load", { method: "POST", body: { path } });
    if (data.ok) {
      STATE.dataset = data.dataset;
      renderDataset(data.dataset);
      toast(data.message || "数据集加载成功");
    } else {
      toast(data.message || "加载失败", "err");
    }
  } catch (e) {
    toast(e.message, "err");
  } finally {
    btn.disabled = false; btn.textContent = "加载数据集";
  }
}

function renderDataset(ds) {
  STATE.dataset = ds;
  $("dataBadge").textContent = `已加载 · ${ds.total} 张`;
  $("dataBadge").style.background = "var(--jade-100)";
  $("dataBadge").style.color = "var(--jade-600)";
  renderDatasetSummary(ds.total, ds.classes);

  // 类别 chips
  const chips = $("classChips");
  chips.innerHTML = ds.classes.map((c) => `
    <span class="chip"><span class="chip-dot" style="background:${c.color}"></span>
      ${c.cn} <span style="color:var(--ink-3);font-weight:500">${c.name}</span>
      <span class="chip-count">${c.count}</span></span>`).join("");
  $("classDistCard").style.display = "";

  // 样本预览
  const grid = $("sampleGrid");
  grid.innerHTML = ds.classes.map((c) => `
    <div class="sample-col">
      <div class="sample-head"><span class="dot" style="background:${c.color}"></span>${c.cn}
        <small>${c.name}</small></div>
      <div class="sample-imgs">
        ${c.samples.map((p) => `<img src="${thumbUrl(p)}" alt="${c.name}" loading="lazy" data-full="${thumbUrl(p)}" />`).join("")}
      </div>
    </div>`).join("");
  $("sampleCard").style.display = "";

  // 示例图片（推理页）
  const pickRow = $("samplePickRow");
  pickRow.innerHTML = ds.classes.map((c) => `
    <div class="sample-pick" data-path="${c.samples[0] || ""}">
      <img src="${thumbUrl(c.samples[0])}" alt="${c.name}" loading="lazy" />
      <span>${c.cn} · ${c.name}</span>
    </div>`).join("");
  pickRow.querySelectorAll(".sample-pick").forEach((el) => {
    el.addEventListener("click", () => predictByPath(el.dataset.path));
  });

  // 灯箱
  grid.querySelectorAll("img").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.full));
  });
}

function renderDatasetSummary(total, classes) {
  $("statTotal").textContent = total || "—";
  $("statClasses").textContent = classes ? classes.length : "—";
}

async function doSplit() {
  const payload = {
    train: +$("trainRange").value,
    val: +$("valRange").value,
    test: +$("testRange").value,
    batch_size: +$("splitBatch").value,
  };
  const btn = $("btnSplit");
  btn.disabled = true; btn.textContent = "划分中…";
  try {
    const data = await api("/api/data/split", { method: "POST", body: payload });
    STATE.split = data.split;
    renderSplit(data.split, true);
    toast(`划分完成：训练 ${data.split.counts.train} / 验证 ${data.split.counts.val} / 测试 ${data.split.counts.test}`);
  } catch (e) {
    toast(e.message, "err");
  } finally {
    btn.disabled = false; btn.textContent = "执行划分";
  }
}

function renderSplit(split, animate) {
  if (!split) return;
  const c = split.counts;
  $("splitResult").style.display = "";
  $("splitTrainNum").textContent = c.train;
  $("splitValNum").textContent = c.val;
  $("splitTestNum").textContent = c.test;
  $("splitTrainPct").textContent = Math.round(split.ratios.train * 100) + "%";
  $("splitValPct").textContent = Math.round(split.ratios.val * 100) + "%";
  $("splitTestPct").textContent = Math.round(split.ratios.test * 100) + "%";
  $("statSplit").textContent = `${c.train}/${c.val}/${c.test}`;
  $("splitHint").textContent = `划分时间 ${split.created_at || ""}`;
}

async function applyAugment() {
  const payload = {
    hflip: $("augHflip").checked,
    random_crop: $("augCrop").checked,
    color_jitter: $("augColor").checked,
    random_erasing: $("augErase").checked,
    rotation: +$("rotRange").value,
  };
  try {
    await api("/api/data/augment", { method: "POST", body: payload });
    $("augHint").textContent = "✓ 已应用，下次训练生效";
    toast("数据增强配置已保存");
    setTimeout(() => { $("augHint").textContent = ""; }, 3000);
  } catch (e) { toast(e.message, "err"); }
}

/* ================================================================ 模型配置 */
async function loadModels() {
  try {
    const data = await api("/api/models");
    const grid = $("modelGrid");
    grid.innerHTML = data.cards.map((c) => `
      <button class="model-card ${c.key === STATE.selectedModel ? "selected" : ""}" data-model="${c.key}">
        <span class="mc-check">✓</span>
        <div class="mc-head">
          <div class="mc-icon">${modelIcon(c.key)}</div>
          <div>
            <div class="mc-name">${c.name}</div>
            <div class="mc-title">${c.title}</div>
          </div>
        </div>
        <div class="mc-desc">${c.desc}</div>
        <div class="mc-tags">${c.tags.map((t) => `<span class="mc-tag">${t}</span>`).join("")}</div>
        <div class="mc-params"><span class="p-label">参数量</span><span class="p-val">~${c.params_m}M</span></div>
      </button>`).join("");
    grid.querySelectorAll(".model-card").forEach((card) => {
      card.addEventListener("click", () => selectModel(card.dataset.model));
    });
    updateModelBadges();
  } catch (e) { toast("模型列表加载失败：" + e.message, "err"); }
}

function modelIcon(key) {
  return { custom_cnn: "🧠", mobilenet_v2: "📱", resnet18: "🛤️", vgg16: "🏛️" }[key] || "🧠";
}

function selectModel(key) {
  STATE.selectedModel = key;
  localStorage.setItem("flower_selected_model", key);
  document.querySelectorAll(".model-card").forEach((c) =>
    c.classList.toggle("selected", c.dataset.model === key));
  updateModelBadges();
  toast(`已选择模型：${key}`, "info", 1800);
}

function updateModelBadges() {
  const name = { custom_cnn: "Custom CNN", mobilenet_v2: "MobileNetV2", resnet18: "ResNet18", vgg16: "VGG16" }[STATE.selectedModel];
  $("selectedModelBadge").textContent = "当前：" + name;
  $("trainModelBadge").textContent = "模型：" + name;
}

/* ================================================================ 训练管理 */
let trainFormFilled = false;
// 用最近一次 Checkpoint 记录的真实超参回填表单（首次进入 / 训练刚结束时）
function fillTrainFormFromState(s) {
  const cfg = s && s.checkpoint && s.checkpoint.config;
  if (!cfg) return;
  if (trainFormFilled && s.status !== "done") return;
  const setVal = (id, v) => { const el = $(id); if (el && v != null && v !== "") el.value = v; };
  setVal("cfgEpochs", cfg.epochs);
  setVal("cfgLr", cfg.lr);
  setVal("cfgBatch", cfg.batch_size);
  setVal("cfgOpt", cfg.optimizer);
  setVal("cfgWd", cfg.weight_decay);
  setVal("cfgSched", cfg.scheduler);
  setVal("cfgCkpt", cfg.ckpt_interval);
  const pre = $("cfgPretrained");
  if (pre) pre.checked = !!cfg.pretrained;
  trainFormFilled = true;
}

function initTrainView() {
  $("btnStartTrain").addEventListener("click", startTraining);
  $("btnStopTrain").addEventListener("click", stopTraining);
  $("btnResume").addEventListener("click", resumeTraining);
  $("btnDeleteCkpt").addEventListener("click", deleteCheckpoint);
  initCharts();
}

function gatherTrainConfig() {
  return {
    model: STATE.selectedModel,
    epochs: +$("cfgEpochs").value,
    lr: +$("cfgLr").value,
    batch_size: +$("cfgBatch").value,
    optimizer: $("cfgOpt").value,
    weight_decay: +$("cfgWd").value,
    scheduler: $("cfgSched").value,
    ckpt_interval: +$("cfgCkpt").value,
    pretrained: $("cfgPretrained").checked,
  };
}

async function startTraining() {
  if (!STATE.split) {
    toast("请先在“数据管理”页加载数据集并执行划分", "err");
    return;
  }
  try {
    const data = await api("/api/train/start", { method: "POST", body: gatherTrainConfig() });
    toast(data.message, "ok");
    STATE.lastLogLen = 0;
    startPolling();
  } catch (e) { toast(e.message, "err"); }
}

async function resumeTraining() {
  try {
    const data = await api("/api/train/resume", { method: "POST", body: gatherTrainConfig() });
    toast(data.message, "ok");
    STATE.lastLogLen = 0;
    startPolling();
  } catch (e) { toast(e.message, "err"); }
}

async function stopTraining() {
  try {
    const data = await api("/api/train/stop", { method: "POST" });
    toast(data.message, "info");
  } catch (e) { toast(e.message, "err"); }
}

async function deleteCheckpoint() {
  if (!confirm("确定删除当前 Checkpoint 吗？删除后将无法断点续训。")) return;
  try {
    await api("/api/train/checkpoint", { method: "DELETE" });
    toast("Checkpoint 已删除");
    refreshTrainState();
  } catch (e) { toast(e.message, "err"); }
}

function startPolling() {
  if (STATE.pollTimer) clearInterval(STATE.pollTimer);
  STATE.pollTimer = setInterval(refreshTrainState, 1200);
  refreshTrainState();
}

async function refreshTrainState() {
  try {
    const s = await api("/api/train/state");
    renderTrainState(s);
    if (s.status === "running") {
      if (!STATE.pollTimer) startPolling();
    } else if (STATE.pollTimer) {
      clearInterval(STATE.pollTimer);
      STATE.pollTimer = null;
      loadModelFiles();
      loadStatus();
    }
  } catch (e) { /* 轮询静默 */ }
}

function renderTrainState(s) {
  const running = s.status === "running";
  $("btnStartTrain").style.display = running ? "none" : "";
  $("btnStopTrain").style.display = running ? "" : "none";
  $("trainPhase").textContent = s.phase || "空闲";
  $("progressFill").style.width = (s.progress || 0) + "%";
  $("progressPct").textContent = (s.progress || 0).toFixed(1) + "%";
  $("progressText").textContent = running
    ? `${s.phase}…`
    : (s.message || "等待开始…");
  $("epochLine").textContent = `Epoch ${s.epoch || 0} / ${s.total_epochs || 0}`;

  // 日志（增量渲染，自动滚动到底部）
  const consoleEl = $("logConsole");
  const logs = s.logs || [];
  if (logs.length !== STATE.lastLogLen) {
    const nearBottom = consoleEl.scrollHeight - consoleEl.scrollTop - consoleEl.clientHeight < 60;
    consoleEl.innerHTML = logs.map((l) => {
      let cls = "log-line";
      if (/异常|错误|失败|Traceback/.test(l)) cls += " err";
      else if (/★|警告|停止/.test(l)) cls += " warn";
      return `<div class="${cls}">${escapeHtml(l)}</div>`;
    }).join("");
    if (nearBottom) consoleEl.scrollTop = consoleEl.scrollHeight;
    STATE.lastLogLen = logs.length;
  }

  // 曲线
  if (s.history) updateCharts(s.history);

  // Checkpoint 面板
  renderCheckpoint(s.checkpoint, s.status);

  // 回填最近一次训练的超参数
  fillTrainFormFromState(s);

  // 测试评估
  if (s.test_acc != null) renderEval(s);
}

function renderCheckpoint(ck, trainStatus) {
  const panel = $("ckptPanel");
  if (!ck) { panel.style.display = "none"; return; }
  panel.style.display = "";
  $("ckptEpoch").textContent = ck.epoch ?? "—";
  $("ckptTotal").textContent = ck.total_epochs ?? "—";
  $("ckptBest").textContent = ck.best_acc != null ? ck.best_acc + "%" : "—";
  $("ckptTime").textContent = ck.saved_at || "—";
  const st = $("ckptStatus");
  const done = trainStatus === "done" || ck.status === "completed";
  const stopped = trainStatus === "stopped" || ck.status === "stopped";
  if (done) { st.textContent = "已完成"; st.style.background = "var(--jade-100)"; st.style.color = "var(--jade-600)"; }
  else if (stopped) { st.textContent = "已停止 · 可续训"; st.style.background = "var(--amber-100)"; st.style.color = "#e8590c"; }
  else { st.textContent = "训练中"; st.style.background = "var(--jade-100)"; st.style.color = "var(--jade-600)"; }
}

function renderEval(s) {
  $("evalCard").style.display = "";
  $("evalAccBadge").textContent = `测试集 Top-1 准确率 ${s.test_acc}%`;
  const img = $("cmImg");
  img.src = `/outputs/curves/confusion_matrix.png?t=${Date.now()}`;
  const report = s.class_report || {};
  const tbody = $("reportTable").querySelector("tbody");
  const cnMap = { daisy: "雏菊", dandelion: "蒲公英", rose: "玫瑰", sunflower: "向日葵", tulip: "郁金香" };
  tbody.innerHTML = Object.keys(cnMap).map((k) => {
    const r = report[k];
    if (!r) return "";
    return `<tr><td>${cnMap[k]} <span style="color:var(--ink-3);font-weight:400">${k}</span></td>
      <td>${(r.precision * 100).toFixed(1)}%</td><td>${(r.recall * 100).toFixed(1)}%</td>
      <td>${(r.f1 * 100).toFixed(1)}%</td><td>${r.support}</td></tr>`;
  }).join("") + (report.macro_avg ? `<tr style="background:var(--cream);font-weight:700">
      <td>宏平均</td><td>${(report.macro_avg.precision * 100).toFixed(1)}%</td>
      <td>${(report.macro_avg.recall * 100).toFixed(1)}%</td><td>${(report.macro_avg.f1 * 100).toFixed(1)}%</td><td>—</td></tr>` : "");
}

/* ------------------------------------------------------------------ 图表 */
function initCharts() {
  const gridColor = "#efe8dd";
  const common = {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { position: "top", labels: { usePointStyle: true, pointStyle: "circle", color: "#6f655b", font: { size: 12 } } },
      tooltip: { backgroundColor: "rgba(22,41,31,.92)", padding: 11, cornerRadius: 10, titleFont: { size: 12 }, bodyFont: { size: 12 } },
    },
    scales: {
      x: { grid: { color: gridColor }, ticks: { color: "#a3988c", font: { size: 11 } }, title: { display: true, text: "Epoch", color: "#a3988c" } },
      y: { grid: { color: gridColor }, ticks: { color: "#a3988c", font: { size: 11 } } },
    },
  };

  STATE.charts.loss = new Chart($("lossChart"), {
    type: "line",
    data: { labels: [], datasets: [
      { label: "训练损失", data: [], borderColor: "#e85d8a", backgroundColor: "rgba(232,93,138,.14)", fill: true, tension: .35, pointRadius: 3, borderWidth: 2.4 },
      { label: "验证损失", data: [], borderColor: "#845ef7", backgroundColor: "rgba(132,94,247,.12)", fill: true, tension: .35, pointRadius: 3, borderWidth: 2.4 },
    ]},
    options: { ...common, scales: { ...common.scales, y: { ...common.scales.y, title: { display: true, text: "Loss", color: "#a3988c" } } } },
  });

  STATE.charts.acc = new Chart($("accChart"), {
    type: "line",
    data: { labels: [], datasets: [
      { label: "训练准确率", data: [], borderColor: "#e85d8a", backgroundColor: "rgba(232,93,138,.14)", fill: true, tension: .35, pointRadius: 3, borderWidth: 2.4 },
      { label: "验证准确率", data: [], borderColor: "#12b886", backgroundColor: "rgba(18,184,134,.12)", fill: true, tension: .35, pointRadius: 3, borderWidth: 2.4 },
    ]},
    options: { ...common, scales: { ...common.scales, y: { ...common.scales.y, min: 0, max: 100, title: { display: true, text: "Accuracy (%)", color: "#a3988c" } } } },
  });
}

function updateCharts(h) {
  const n = h.train_loss.length;
  if (!n) return;
  const labels = Array.from({ length: n }, (_, i) => i + 1);
  const lc = STATE.charts.loss, ac = STATE.charts.acc;
  lc.data.labels = labels;
  lc.data.datasets[0].data = h.train_loss;
  lc.data.datasets[1].data = h.val_loss;
  lc.update("none");
  ac.data.labels = labels;
  ac.data.datasets[0].data = h.train_acc;
  ac.data.datasets[1].data = h.val_acc;
  ac.update("none");
}

/* ================================================================ 模型管理 */
function initManageView() {
  $("btnRefreshModels").addEventListener("click", loadModelFiles);
  $("btnSaveModel").addEventListener("click", saveCurrentModel);
  $("btnExportOnnx").addEventListener("click", exportOnnx);
  $("modelList").addEventListener("click", onModelListClick);
}

async function loadModelFiles() {
  try {
    const data = await api("/api/model-files");
    const list = $("modelList");
    if (!data.files.length) {
      list.innerHTML = `<div class="mr-empty">暂无已保存模型，完成训练后可在上方保存，或训练结束后自动生成 _last_trained.pth</div>`;
      return;
    }
    list.innerHTML = data.files.map((f) => {
      const isActive = STATE.activeModelFile === f.filename;
      const acc = f.test_acc != null ? `测试准确率 ${f.test_acc}%` : (f.best_acc != null ? `最佳准确率 ${f.best_acc}%` : "");
      const modelName = f.model_name ? `<span style="color:var(--violet-600);font-weight:600">${f.model_name}</span>` : "";
      const actions = f.kind === "pth"
        ? `<button class="btn btn-soft btn-sm" data-act="load" data-file="${f.filename}">加载</button>
           <button class="btn btn-ghost btn-sm" data-act="download" data-file="${f.filename}">下载</button>
           <button class="btn btn-danger-ghost btn-sm" data-act="delete" data-file="${f.filename}">删除</button>`
        : `<button class="btn btn-ghost btn-sm" data-act="download" data-file="${f.filename}">下载</button>
           <button class="btn btn-danger-ghost btn-sm" data-act="delete" data-file="${f.filename}">删除</button>`;
      return `<div class="model-row ${isActive ? "active" : ""}">
        <div class="mr-icon">${f.kind === "pth" ? "🧠" : "📦"}</div>
        <div class="mr-main">
          <div class="mr-name">${f.filename} ${isActive ? '<span class="mr-badge">推理中</span>' : ""}</div>
          <div class="mr-meta">
            <span>${f.size_mb} MB</span><span>${f.mtime}</span>${modelName}<span>${acc}</span>
          </div>
        </div>
        <div class="mr-actions">${actions}</div>
      </div>`;
    }).join("");
  } catch (e) { toast("模型列表加载失败：" + e.message, "err"); }
}

async function onModelListClick(e) {
  const btn = e.target.closest("button[data-act]");
  if (!btn) return;
  const act = btn.dataset.act, file = btn.dataset.file;
  if (act === "load") {
    try {
      const r = await api("/api/model-files/load", { method: "POST", body: { filename: file } });
      STATE.activeModelFile = file;
      toast(r.message);
      loadModelFiles(); loadStatus();
    } catch (err) { toast(err.message, "err"); }
  } else if (act === "download") {
    window.open(`/api/model-files/download/${encodeURIComponent(file)}`);
  } else if (act === "delete") {
    if (!confirm(`确定删除模型文件 ${file} 吗？`)) return;
    try {
      await api(`/api/model-files/${encodeURIComponent(file)}`, { method: "DELETE" });
      toast("已删除");
      loadModelFiles();
    } catch (err) { toast(err.message, "err"); }
  }
}

async function saveCurrentModel() {
  const name = $("saveModelName").value.trim();
  if (!name) { toast("请输入模型名称", "err"); return; }
  try {
    const r = await api("/api/model-files/save", { method: "POST", body: { name } });
    toast(r.message);
    $("saveModelName").value = "";
    loadModelFiles();
  } catch (e) { toast(e.message, "err"); }
}

async function exportOnnx() {
  const name = $("onnxName").value.trim();
  if (!name) { toast("请输入 ONNX 模型名称", "err"); return; }
  const btn = $("btnExportOnnx");
  btn.disabled = true; btn.textContent = "导出中…";
  try {
    const r = await api("/api/model-files/export-onnx", { method: "POST", body: { name } });
    toast(`${r.message}（${r.size_mb} MB）`);
    $("onnxName").value = "";
    loadModelFiles();
  } catch (e) { toast(e.message, "err"); }
  finally { btn.disabled = false; btn.textContent = "导出 ONNX"; }
}

/* ================================================================ 推理预测 */
function initPredictView() {
  const dz = $("dropzone"), fi = $("fileInput");
  dz.addEventListener("click", () => fi.click());
  fi.addEventListener("change", () => { if (fi.files[0]) handleFile(fi.files[0]); });
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => {
    e.preventDefault(); dz.classList.add("dragover");
  }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => {
    e.preventDefault(); dz.classList.remove("dragover");
  }));
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  });
  $("btnPredict").addEventListener("click", () => { if (STATE.pendingFile) predictUpload(STATE.pendingFile); });
  $("btnRechoose").addEventListener("click", () => {
    $("fileInput").value = "";
    STATE.pendingFile = null;
    $("predictPreview").style.display = "none";
    $("dropzone").style.display = "";
  });
}

function handleFile(file) {
  const okExt = /\.(jpe?g|png|bmp|webp)$/i.test(file.name);
  if (!okExt) { toast("仅支持 JPG / PNG / BMP / WEBP 格式", "err"); return; }
  STATE.pendingFile = file;
  const url = URL.createObjectURL(file);
  $("previewImg").src = url;
  $("dropzone").style.display = "none";
  $("predictPreview").style.display = "flex";
  predictUpload(file);  // 选择后自动预测
}

function setPill(text, type) {
  const pill = $("predictPill");
  pill.textContent = text;
  pill.className = "predict-pill " + (type || "");
}

async function predictUpload(file) {
  setPill("正在预测…", "loading");
  const fd = new FormData();
  fd.append("image", file);
  try {
    const r = await api("/api/predict", { method: "POST", body: fd });
    renderResult(r.result);
  } catch (e) {
    setPill("预测失败", "error");
    toast(e.message, "err");
  }
}

async function predictByPath(path) {
  if (!path) return;
  setPill("正在预测…", "loading");
  try {
    const r = await api("/api/predict-path", { method: "POST", body: { path } });
    renderResult(r.result);
  } catch (e) {
    setPill("预测失败", "error");
    toast(e.message, "err");
  }
}

function renderResult(res) {
  $("resultCard").style.display = "";
  $("resultImg").src = res.image_url;
  const top1 = res.top1;
  $("resultClass").textContent = top1.cn;
  $("resultClassEn").textContent = `${top1.class} · 置信度 ${top1.prob}%`;
  $("resultConf").textContent = top1.prob + "%";
  $("resultModel").textContent = `模型：${res.model_file || "默认"}`;

  const list = $("top5List");
  list.innerHTML = res.topk.map((item, i) => `
    <div class="top5-item">
      <div class="top5-name"><span class="t-dot" style="background:${item.color}"></span>${item.cn} <span style="color:var(--ink-3);font-weight:400;font-size:12px">${item.class}</span></div>
      <div class="top5-track"><div class="top5-fill" data-w="${item.prob}" style="background:linear-gradient(90deg, ${item.color}cc, ${item.color})"></div></div>
      <div class="top5-pct">${item.prob}%</div>
    </div>`).join("");
  requestAnimationFrame(() => {
    list.querySelectorAll(".top5-fill").forEach((el) => { el.style.width = el.dataset.w + "%"; });
  });

  setPill(`预测完成：${top1.class} (${top1.prob}%)`, "done");
  $("resultCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ------------------------------------------------------------------ 灯箱 */
function openLightbox(src) {
  let lb = document.querySelector(".lightbox");
  if (!lb) {
    lb = document.createElement("div");
    lb.className = "lightbox";
    lb.innerHTML = `<span class="lightbox-close">×</span><img alt="预览" />`;
    lb.addEventListener("click", (e) => { if (e.target === lb || e.target.classList.contains("lightbox-close")) lb.classList.remove("show"); });
    document.body.appendChild(lb);
  }
  lb.querySelector("img").src = src;
  lb.classList.add("show");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

/* ------------------------------------------------------------------ 初始化 */
document.addEventListener("DOMContentLoaded", async () => {
  initNav();
  initDataView();
  initTrainView();
  initManageView();
  initPredictView();
  updateModelBadges();
  const initialView = location.hash.replace("#/", "") || "data";
  switchView(initialView, false);
  await loadStatus();
  await loadModels();
  await loadModelFiles();
  await refreshTrainState();
  // 恢复数据集视图
  try {
    const ds = await api("/api/data/state");
    if (ds.dataset && ds.dataset.found) renderDataset(ds.dataset);
    if (ds.split) renderSplit(ds.split, false);
    if (ds.augment) {
      $("augHflip").checked = ds.augment.hflip;
      $("augCrop").checked = ds.augment.random_crop;
      $("augColor").checked = ds.augment.color_jitter;
      $("augErase").checked = ds.augment.random_erasing;
      $("rotRange").value = ds.augment.rotation;
      $("rotVal").textContent = ds.augment.rotation + "°";
      $("splitBatch").value = ds.batch_size || 16;
      $("cfgBatch").value = ds.batch_size || 16;
    }
  } catch (e) { /* ignore */ }
});
