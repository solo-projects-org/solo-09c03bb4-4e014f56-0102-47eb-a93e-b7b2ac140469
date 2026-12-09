/* GAE shard service dashboard — vanilla JS, no build step, no external deps. */
"use strict";

const API = "";
const BUILTIN_EXAMPLES = ["arm-grasp-natural", "arm-grasp-truncated", "arm-grasp-gap-demo"];

const state = {
  episodes: [],
  currentEpisodeId: null,
  currentStart: null,
  advantages: null,      // /advantages payload for current episode
  detail: null,          // single-fragment query payload
  correction: null,      // { start, stepCount } when editing an existing range
  gapPayload: null,      // missing fragment payload from gap demo loader
};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function f6(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  const v = Number(x);
  if (!Number.isFinite(v)) return String(v);
  const abs = Math.abs(v);
  // Near the binary64 ceiling (e.g. 1e308) toFixed would emit hundreds of
  // digits; use exponential notation for very large / very small magnitudes.
  if (abs !== 0 && (abs >= 1e12 || abs < 1e-6)) return v.toExponential(4);
  return v.toFixed(6);
}
function f9(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  const v = Number(x);
  if (!Number.isFinite(v)) return "超出范围";
  const abs = Math.abs(v);
  if (abs !== 0 && (abs >= 1e7 || abs < 1e-9)) return v.toExponential(4);
  return v.toFixed(9);
}

function flash(msg, kind = "ok") {
  const el = $("flash");
  el.textContent = msg || "";
  el.className = "flash" + (kind === "err" ? " err" : kind === "warn" ? " warn" : "");
  if (msg) {
    clearTimeout(flash._t);
    flash._t = setTimeout(() => { el.textContent = ""; el.className = "flash"; }, 9000);
  }
}

async function api(path, options = {}) {
  const opts = { headers: { "Content-Type": "application/json" }, ...options };
  if (opts.body && typeof opts.body !== "string") opts.body = JSON.stringify(opts.body);
  let res;
  try {
    res = await fetch(API + path, opts);
  } catch (e) {
    throw { status: 0, body: { detail: { code: "network", message: "无法连接服务：" + e } } };
  }
  let body = null;
  const text = await res.text();
  if (text) { try { body = JSON.parse(text); } catch { body = { raw: text }; } }
  if (!res.ok) {
    throw { status: res.status, body: body || {} };
  }
  return body;
}

function errorText(err) {
  const d = err && err.body && err.body.detail;
  if (d && typeof d === "object") {
    let text = `[${d.code || err.status}] ${d.message || JSON.stringify(d)}`;
    if (d.episode_id) text += `\n回合 episode_id：${d.episode_id}`;
    if (Array.isArray(d.out_of_range_steps) && d.out_of_range_steps.length) {
      const seen = new Set();
      const parts = d.out_of_range_steps.map((v) => {
        const key = `${v.index}:${v.field}`;
        if (seen.has(key)) return null;
        seen.add(key);
        return `步号 ${v.index} · ${v.field} = ${v.value_text != null ? v.value_text : v.value}`;
      }).filter(Boolean);
      text += `\n超出有限数值范围的最终结果：\n  - ${parts.join("\n  - ")}`;
    }
    return text;
  }
  return `请求失败（HTTP ${err && err.status}）：${JSON.stringify(err && err.body || "")}`;
}

function endChip(end) {
  if (!end) return '<span class="end-chip status-unknown">结束未知</span>';
  if (end.kind === "natural") return '<span class="end-chip end-natural">自然终止 · bootstrap 0</span>';
  return `<span class="end-chip end-truncated">时限截断 · tail=${esc(end.tail_value)}</span>`;
}

// ---------------------------------------------------------------------------
// data loading
// ---------------------------------------------------------------------------

async function loadHealth() {
  try {
    const h = await api("/api/health");
    const b = $("health-badge");
    b.textContent = `服务正常 · γ=${h.gamma} λ=${h.lambda}`;
    b.className = "badge badge-ok";
    $("decay-chip").textContent = String(h.gae_decay);
  } catch (e) {
    const b = $("health-badge");
    b.textContent = "服务不可达";
    b.className = "badge badge-err";
  }
}

async function loadStats() {
  try {
    const s = await api("/api/stats");
    $("st-submit").textContent = s.submissions_accepted ?? 0;
    $("st-correct").textContent = s.corrections_accepted ?? 0;
    $("st-reject").textContent = s.submissions_rejected ?? 0;
    $("st-ingest-steps").textContent = s.raw_steps_ingested_total ?? 0;
    $("st-query").textContent = s.queries_total ?? 0;
    $("st-query-steps").textContent = s.raw_steps_read_by_queries_total ?? 0;
  } catch { /* ignore */ }
}

async function loadEpisodes(selectId) {
  const data = await api("/api/episodes");
  state.episodes = data.episodes || [];
  renderEpisodeList();
  const want = selectId || state.currentEpisodeId;
  if (want && state.episodes.some((e) => e.episode_id === want)) {
    await selectEpisode(want, { keepStart: state.currentStart });
  } else if (state.currentEpisodeId && !state.episodes.some((e) => e.episode_id === state.currentEpisodeId)) {
    state.currentEpisodeId = null;
    state.currentStart = null;
    state.advantages = null;
    state.detail = null;
    renderFragmentList(null);
    renderDetailPlaceholder();
  }
}

function renderEpisodeList() {
  const box = $("episode-list");
  if (!state.episodes.length) {
    box.innerHTML = '<div class="muted">暂无回合。点击上方样例按钮，或在右侧表单提交第一个片段。</div>';
    return;
  }
  box.innerHTML = state.episodes.map((ep) => {
    const active = ep.episode_id === state.currentEpisodeId ? " active" : "";
    const tLen = ep.length;
    let bar = "";
    if (tLen) {
      const segs = [];
      const covered = new Set();
      (ep.coverage_ranges || []).forEach(([s, e]) => {
        segs.push([s, e, "cov-seg"]);
        for (let i = s; i < e; i++) covered.add(i);
      });
      // gaps
      let k = 0;
      while (k < tLen) {
        if (covered.has(k)) { k++; continue; }
        const s = k;
        while (k < tLen && !covered.has(k)) k++;
        segs.push([s, k, "cov-gap"]);
      }
      bar = '<div class="coverage-bar">' + segs
        .map(([s, e, cls]) => `<div class="${cls}" style="width:${((e - s) / tLen) * 100}%"></div>`)
        .join("") + "</div>";
    }
    const status = ep.complete
      ? '<span class="status status-computed">已接齐</span>'
      : tLen ? '<span class="status status-pending">有缺口</span>'
             : '<span class="status status-unknown">末段未到</span>';
    return `
      <div class="ep-item${active}" data-id="${esc(ep.episode_id)}">
        <div class="ep-row1">
          <span class="ep-id">${esc(ep.episode_id)}</span>
          ${status}
        </div>
        <div class="ep-meta">
          <span class="range-chip">T=${tLen == null ? "?" : tLen}</span>
          <span class="range-chip">${ep.fragment_count} 片</span>
          ${endChip(ep.end)}
        </div>
        ${bar}
      </div>`;
  }).join("");
  box.querySelectorAll(".ep-item").forEach((el) => {
    el.addEventListener("click", () => selectEpisode(el.dataset.id));
  });
}

async function selectEpisode(id, opts = {}) {
  state.currentEpisodeId = id;
  $("f-episode").value = id;
  document.querySelectorAll(".ep-item").forEach((el) =>
    el.classList.toggle("active", el.dataset.id === id));
  try {
    state.advantages = await api(`/api/episodes/${encodeURIComponent(id)}/advantages`);
  } catch (e) {
    flash("加载回合片段失败：" + errorText(e), "err");
    return;
  }
  renderFragmentList(state.advantages);
  // Decide which fragment to show.
  const starts = (state.advantages.fragments || []).map((f) => f.start_step);
  let start = opts.keepStart != null && starts.includes(opts.keepStart) ? opts.keepStart
    : (state.currentStart != null && starts.includes(state.currentStart) ? state.currentStart
    : starts[0]);
  state.currentStart = start;
  if (start != null) await selectFragment(start);
  else renderDetailPlaceholder();
}

function renderFragmentList(adv) {
  const box = $("fragment-list");
  $("frag-count").textContent = adv ? `${(adv.fragments || []).length} 片` : "";
  if (!adv || !adv.fragments.length) {
    box.innerHTML = '<div class="muted">该回合还没有片段。</div>';
    return;
  }
  box.innerHTML = adv.fragments.map((f) => {
    const active = f.start_step === state.currentStart ? " active" : "";
    const badge = f.status === "computed"
      ? '<span class="status status-computed">可算</span>'
      : '<span class="status status-pending">待算</span>';
    const miss = f.missing_ranges && f.missing_ranges.length
      ? `<span class="range-chip">缺 ${f.missing_ranges.map((r) => `[${r[0]},${r[1]})`).join("、")}</span>`
      : "";
    return `
      <div class="frag-item${active}" data-start="${f.start_step}">
        <div class="frag-row1">
          <span class="ep-id">片段 [${f.range[0]}, ${f.range[1]})</span>
          ${badge}
        </div>
        <div class="frag-meta">
          <span class="range-chip">${f.step_count} 步</span>
          <span class="range-chip">收片读 ${f.ingest_read_raw_steps}</span>
          <span class="range-chip">查片读 ${f.query_read_raw_steps}</span>
          ${miss}
        </div>
      </div>`;
  }).join("");
  box.querySelectorAll(".frag-item").forEach((el) => {
    el.addEventListener("click", () => selectFragment(Number(el.dataset.start)));
  });
}

async function selectFragment(start) {
  if (!state.currentEpisodeId) return;
  state.currentStart = start;
  document.querySelectorAll(".frag-item").forEach((el) =>
    el.classList.toggle("active", Number(el.dataset.start) === start));
  try {
    state.detail = await api(
      `/api/episodes/${encodeURIComponent(state.currentEpisodeId)}/fragments/${start}`);
  } catch (e) {
    renderDetailError(e);
    return;
  }
  renderDetail(state.detail);
  $("btn-correct-frag").disabled = false;
  $("btn-delete-frag").disabled = false;
  $("btn-demo-correct").disabled = !BUILTIN_EXAMPLES.includes(state.currentEpisodeId);
}

function renderDetailPlaceholder() {
  state.detail = null;
  $("detail-title").textContent = "片值查看";
  $("detail-body").innerHTML =
    '<div class="muted big-hint">在左侧选择一个片段，查看逐步奖励 / 价值 / TD 误差 / GAE 优势，以及收片与查片各自读取的原始轨迹步数。</div>';
  $("btn-correct-frag").disabled = true;
  $("btn-delete-frag").disabled = true;
  $("btn-demo-correct").disabled = true;
}

function renderDetailError(err) {
  $("detail-title").textContent = "查询失败";
  $("detail-body").innerHTML =
    `<div class="form-error">${esc(errorText(err))}</div>`;
}

function renderDetail(q) {
  const f = q.fragment;
  $("detail-title").textContent = `片段 [${f.range[0]}, ${f.range[1]}) · 全局起始步 ${f.start_step}`;
  const ingestSteps = q.ingest && q.ingest.read_raw_steps;
  const compute = q.compute || {};
  const querySteps = compute.read_raw_steps;
  const sources = (compute.source_ranges || []).map((r) => `[${r[0]},${r[1]})`).join(" ");

  let html = `
    <div class="detail-meta">
      <span class="meta-chip">回合 <b>${esc(q.episode_id)}</b></span>
      <span class="meta-chip">修订号 <b>v${f.revision}</b></span>
      <span class="meta-chip">γ <b>${q.gamma}</b> · λ <b>${q.lambda}</b></span>
      ${endChip(q.end)}
      ${q.bootstrap_value !== null && q.bootstrap_value !== undefined
        ? `<span class="meta-chip">bootstrap v_T = <b>${f9(q.bootstrap_value)}</b></span>` : ""}
    </div>
    <div class="count-cards">
      <div class="count-card ingest">
        <div class="count-label">收片读取的原始轨迹步数（本片入库）</div>
        <div class="count-num">${ingestSteps ?? "–"}</div>
        <div class="count-desc">POST/PUT 提交时解析并校验的本片段逐步记录数 = 片段长度</div>
        <div class="count-range">范围 [${f.range[0]}, ${f.range[1]})</div>
      </div>
      <div class="count-card query">
        <div class="count-label">查片计算读取的原始轨迹步数（GAE 后缀窗口）</div>
        <div class="count-num">${querySteps ?? "–"}</div>
        <div class="count-desc">${esc(compute.meaning || "")}</div>
        <div class="count-range">窗口 ${compute.window_range ? `[${compute.window_range[0]}, ${compute.window_range[1]})` : "–"} ｜ 来源片 ${esc(sources || "–")}</div>
      </div>
    </div>`;

  if (q.status === "pending") {
    const miss = (compute.missing_ranges || []).map((r) => `[${r[0]},${r[1]})`).join("、");
    html += `
      <div class="pending-banner">
        <b>⏳ 待算（pending）</b>：${esc(q.message || q.reason || "")}<br/>
        缺失范围：<code>${esc(miss || "—")}</code>
        ${compute.required_raw_steps != null ? `；计算需连续读取 <b>${compute.required_raw_steps}</b> 步，当前连续可用 <b>${compute.read_raw_steps}</b> 步` : ""}
      </div>`;
    html += renderStepsTable(q.steps, false);
  } else {
    html += `<div class="table-wrap">${renderStepsTable(q.steps, true)}</div>
      <p class="table-caption">优势按 A_t = δ_t + 0.72·A_{t+1} 从回合末反向递推；表中为本片 [${f.range[0]},${f.range[1]}) 的切片，计算实际使用了上述整个后缀窗口。</p>`;
  }
  $("detail-body").innerHTML = html;
}

function renderStepsTable(steps, withGae) {
  const head = `
    <table class="steps">
      <thead><tr>
        <th>全局步 t</th><th>奖励 r_t</th><th>价值 V(s_t)</th>
        ${withGae ? "<th>TD 误差 δ_t</th><th>GAE 优势 A_t</th><th>回报估计 A_t+V</th>" : "<th>GAE 优势</th>"}
      </tr></thead>
      <tbody>`;
  const rows = (steps || []).map((s) => {
    if (withGae) {
      const advCls = s.advantage >= 0 ? "adv" : "adv-neg";
      return `<tr>
        <td class="idx-cell">${s.index}</td>
        <td>${f6(s.reward)}</td>
        <td>${f6(s.value)}</td>
        <td>${f9(s.td_error)}</td>
        <td class="${advCls}">${f9(s.advantage)}</td>
        <td>${f9(s.return_estimate)}</td>
      </tr>`;
    }
    return `<tr>
      <td class="idx-cell">${s.index}</td>
      <td>${f6(s.reward)}</td>
      <td>${f6(s.value)}</td>
      <td><span class="status status-pending">待算</span></td>
    </tr>`;
  }).join("");
  return head + rows + "</tbody></table>";
}

// ---------------------------------------------------------------------------
// form: parse + submit + correction mode
// ---------------------------------------------------------------------------

function parseStepsText(text) {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("请填写至少一步记录");
  if (trimmed.startsWith("[")) {
    let arr;
    try { arr = JSON.parse(trimmed); } catch (e) { throw new Error("JSON 数组解析失败：" + e.message); }
    if (!Array.isArray(arr) || !arr.length) throw new Error("JSON 必须是非空数组");
    return arr.map((item, i) => {
      let r, v;
      if (Array.isArray(item)) { [r, v] = item; }
      else if (item && typeof item === "object") { r = item.reward; v = item.value; }
      else throw new Error(`第 ${i + 1} 项格式错误`);
      r = Number(r); v = Number(v);
      if (!Number.isFinite(r) || !Number.isFinite(v)) throw new Error(`第 ${i + 1} 步的 reward/value 必须是有限数`);
      return { reward: r, value: v };
    });
  }
  const lines = trimmed.split(/\r?\n/);
  const out = [];
  lines.forEach((line, i) => {
    const ln = line.split("#")[0].trim();
    if (!ln) return;
    const parts = ln.split(/[,\s，]+/).filter(Boolean);
    if (parts.length < 2) throw new Error(`第 ${i + 1} 行应为 “reward,value”：${line}`);
    const r = Number(parts[0]); const v = Number(parts[1]);
    if (!Number.isFinite(r) || !Number.isFinite(v)) throw new Error(`第 ${i + 1} 行包含非数字：${line}`);
    out.push({ reward: r, value: v });
  });
  if (!out.length) throw new Error("没有解析到任何步骤");
  return out;
}

function currentEndPayload() {
  const kind = document.querySelector('input[name="endkind"]:checked').value;
  if (kind === "none") return null;
  if (kind === "natural") return { kind: "natural" };
  const tv = $("f-tail").value.trim();
  if (tv === "" || !Number.isFinite(Number(tv))) {
    throw new Error("截断结束必须填写有限的末观测价值 tail_value");
  }
  return { kind: "truncated", tail_value: Number(tv) };
}

function setCorrectionMode(corr) {
  state.correction = corr;
  $("form-title").textContent = corr ? "更正：按原范围重报片段" : "收片：提交片段";
  const badge = $("form-mode");
  if (corr) {
    badge.textContent = `更正 [${corr.start}, ${corr.start + corr.stepCount})`;
    badge.className = "mode-badge mode-correct";
    $("btn-cancel-correct").classList.remove("hidden");
    $("f-start").readOnly = true;
    $("btn-submit").textContent = "提交更正（PUT 原范围）";
  } else {
    badge.textContent = "新建";
    badge.className = "mode-badge mode-create";
    $("btn-cancel-correct").classList.add("hidden");
    $("f-start").readOnly = false;
    $("btn-submit").textContent = "提交片段（收片）";
  }
  $("form-error").classList.add("hidden");
}

function fillFormFromFragment(q) {
  const epId = q.episode_id;
  const start = q.fragment.start_step;
  const steps = q.steps || [];
  // For computed queries q.steps only contains the fragment slice — which is
  // exactly the fragment's own steps. For pending, q.steps also mirrors them.
  $("f-episode").value = epId;
  $("f-start").value = start;
  $("f-steps").value = steps.map((s) => `${s.reward},${s.value}`).join("\n");
  // Prefer THIS fragment's own end marker.  q.end is the episode-level terminal
  // marker repeated on every slice; using it for a middle-fragment correction
  // would wrongly re-attach the terminal marker to the corrected fragment.
  const end = (q.fragment && Object.prototype.hasOwnProperty.call(q.fragment, "end"))
    ? q.fragment.end
    : q.end;
  if (!end) {
    document.querySelector('input[name="endkind"][value="none"]').checked = true;
    $("f-tail").disabled = true; $("f-tail").value = "";
  } else if (end.kind === "natural") {
    document.querySelector('input[name="endkind"][value="natural"]').checked = true;
    $("f-tail").disabled = true; $("f-tail").value = "";
  } else {
    document.querySelector('input[name="endkind"][value="truncated"]').checked = true;
    $("f-tail").disabled = false; $("f-tail").value = end.tail_value ?? "";
  }
  setCorrectionMode({ start, stepCount: q.fragment.step_count });
  scrollToEl($("fragment-form"), "start");
}

function scrollToEl(el, block = "center") {
  try {
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block });
    }
  } catch { /* scrolling is best-effort (e.g. headless DOMs) */ }
}

async function onSubmitForm(ev) {
  ev.preventDefault();
  const errBox = $("form-error");
  errBox.classList.add("hidden");
  let steps, end;
  try {
    steps = parseStepsText($("f-steps").value);
    end = currentEndPayload();
  } catch (e) {
    errBox.textContent = "输入解析失败：" + e.message;
    errBox.classList.remove("hidden");
    return;
  }
  const episodeId = $("f-episode").value.trim();
  if (!episodeId) { errBox.textContent = "请填写回合 ID"; errBox.classList.remove("hidden"); return; }
  let start = Number($("f-start").value);
  if (!Number.isInteger(start) || start < 0) {
    errBox.textContent = "起始步必须是非负整数"; errBox.classList.remove("hidden"); return;
  }

  const corr = state.correction;
  if (corr) {
    if (start !== corr.start) {
      errBox.textContent = `更正必须按原范围：起始步应为 ${corr.start}`;
      errBox.classList.remove("hidden"); return;
    }
    if (steps.length !== corr.stepCount) {
      errBox.textContent = `更正必须按原范围：原片段 ${corr.stepCount} 步，当前解析出 ${steps.length} 步`;
      errBox.classList.remove("hidden"); return;
    }
  }

  const payload = { start_step: start, steps, end };
  const btn = $("btn-submit");
  btn.disabled = true;
  try {
    let res;
    if (corr) {
      res = await api(
        `/api/episodes/${encodeURIComponent(episodeId)}/fragments/${corr.start}`,
        { method: "PUT", body: { ...payload, expected_step_count: corr.stepCount } });
      flash(`更正已接受（revision v${res.fragment.revision}）：范围 ${res.fragment.range.join("–")}，相关片段已按新数据重算`, "ok");
      setCorrectionMode(null);
      $("f-steps").value = "";
    } else {
      res = await api(`/api/episodes/${encodeURIComponent(episodeId)}/fragments`,
        { method: "POST", body: payload });
      flash(res.action === "corrected"
        ? `同范围重报识别为更正（revision v${res.fragment.revision}），结果已重算`
        : `收片成功：${res.fragment.range.join("–")} 共 ${res.counts.ingest_read_raw_steps} 个原始步`);
      $("f-steps").value = "";
    }
    state.currentEpisodeId = episodeId;
    state.currentStart = start;
    await loadStats();
    // Reload the episode (by id) so the left fragment list/badges and the
    // detail pane both reflect the accepted write; keep the submitted start
    // selected via state.currentStart.
    await loadEpisodes(episodeId);
    await selectFragment(start);
  } catch (e) {
    errBox.textContent = "上报被退回，原轨迹与结果保持不变：\n" + errorText(e);
    errBox.classList.remove("hidden");
    flash("上报被退回（见右侧表单错误，提交前的片段与数值仍在左侧/中间展示）", "err");
    await loadStats();
  } finally {
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// example-driven flows
// ---------------------------------------------------------------------------

async function loadDataset(dataset, patchGapFirst = false) {
  flash("正在载入内置样例（按乱序顺序提交）…", "warn");
  try {
    const res = await api(`/api/examples/load?dataset=${encodeURIComponent(dataset)}`, { method: "POST" });
    await loadStats();
    const summary = (res.loaded || []).map((e) => `${e.title}（${e.submissions.length} 片）`).join("；");
    flash("样例已载入：" + summary);
    if (res.gap && res.gap.missing_fragment) {
      state.gapPayload = res.gap.missing_fragment;
      const m = res.gap.missing_fragment;
      const mr = res.gap.missing_range || [m.start_step, m.start_step + m.steps.length];
      $("gap-note").innerHTML =
        `缺口片段 <b>[${mr[0]}, ${mr[1]})</b>（${m.steps.length} 步）尚未回传；` +
        `当前头段查询为<b>待算</b>。点击下方按钮模拟该工作进程补片。`;
      $("gap-action").classList.remove("hidden");
    } else {
      state.gapPayload = null;
      $("gap-action").classList.add("hidden");
    }
    const firstId = (res.loaded && res.loaded[0] && res.loaded[0].episode_id) || "arm-grasp-natural";
    await loadEpisodes(firstId);
  } catch (e) {
    flash("载入样例失败：" + errorText(e), "err");
  }
}

async function patchGap() {
  if (!state.gapPayload) return;
  const p = state.gapPayload;
  const epId = "arm-grasp-gap-demo";
  flash(`正在补入缺失片 [${p.start_step}, ${p.start_step + p.steps.length})…`, "warn");
  try {
    const res = await api(`/api/episodes/${encodeURIComponent(epId)}/fragments`,
      { method: "POST", body: p });
    state.gapPayload = null;
    $("gap-action").classList.add("hidden");
    flash(`补片成功（${res.action}）：缺口已补齐，前段 [0,3) 现在可算`);
    await loadStats();
    await loadEpisodes(epId);
    await selectFragment(0);
  } catch (e) {
    flash("补片失败：" + errorText(e), "err");
  }
}

async function applyDemoCorrection() {
  if (!state.currentEpisodeId) return;
  const id = state.currentEpisodeId;
  if (!BUILTIN_EXAMPLES.includes(id)) {
    flash("脚本化末段更正仅用于内置样例回合；自建回合请用“按原范围更正此片”", "warn");
    return;
  }
  try {
    const res = await api(`/api/examples/apply-correction/${encodeURIComponent(id)}`, { method: "POST" });
    flash("已更正末段：" + res.change + "；前段查询已按新数据重算");
    await loadStats();
    await loadEpisodes(id);
    if (state.currentStart != null) await selectFragment(state.currentStart);
  } catch (e) {
    flash("更正失败：" + errorText(e), "err");
  }
}

async function deleteCurrentFragment() {
  if (!state.currentEpisodeId || state.currentStart == null) return;
  if (!confirm(`确认删除回合 ${state.currentEpisodeId} 的片段起始步 ${state.currentStart}？`)) return;
  try {
    await api(
      `/api/episodes/${encodeURIComponent(state.currentEpisodeId)}/fragments/${state.currentStart}`,
      { method: "DELETE" });
    flash("片段已删除");
    state.currentStart = null;
    await loadStats();
    await loadEpisodes();
  } catch (e) {
    flash("删除失败：" + errorText(e), "err");
  }
}

// ---------------------------------------------------------------------------
// wiring + init
// ---------------------------------------------------------------------------

function wire() {
  $("fragment-form").addEventListener("submit", onSubmitForm);
  document.querySelectorAll('input[name="endkind"]').forEach((r) => {
    r.addEventListener("change", () => {
      const kind = document.querySelector('input[name="endkind"]:checked').value;
      $("f-tail").disabled = kind !== "truncated";
    });
  });
  $("btn-cancel-correct").addEventListener("click", () => {
    setCorrectionMode(null);
    $("f-steps").value = "";
    $("f-start").readOnly = false;
  });
  $("btn-load-both").addEventListener("click", () => loadDataset("both"));
  $("btn-load-gap").addEventListener("click", () => loadDataset("gap"));
  $("btn-patch-gap").addEventListener("click", patchGap);
  $("btn-refresh").addEventListener("click", async () => {
    await loadStats();
    await loadEpisodes();
    if (state.currentEpisodeId && state.currentStart != null) {
      await selectEpisode(state.currentEpisodeId, { keepStart: state.currentStart });
    }
    flash("已刷新");
  });
  $("btn-new-episode").addEventListener("click", () => {
    $("f-episode").focus();
    scrollToEl($("fragment-form"), "center");
  });
  $("btn-correct-frag").addEventListener("click", () => {
    if (state.detail) fillFormFromFragment(state.detail);
  });
  $("btn-demo-correct").addEventListener("click", applyDemoCorrection);
  $("btn-delete-frag").addEventListener("click", deleteCurrentFragment);
}

async function init() {
  wire();
  await loadHealth();
  await loadStats();
  try {
    await loadEpisodes();
  } catch (e) {
    flash("加载回合失败：" + errorText(e), "err");
  }
  setInterval(loadHealth, 20000);
  setInterval(loadStats, 8000);
}

document.addEventListener("DOMContentLoaded", init);
