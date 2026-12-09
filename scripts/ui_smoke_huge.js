/* jsdom dashboard smoke for the 1e308 fix: drives the real app.js against a
 * running server (default http://127.0.0.1:8000, override with argv[2] or
 * BASE_URL).  jsdom is not a project dependency; install it in a scratch dir
 * and point NODE_PATH at its node_modules, e.g.:
 *   mkdir -p /tmp/ui-smoke && cd /tmp/ui-smoke && npm i jsdom@24
 *   NODE_PATH=/tmp/ui-smoke/node_modules node scripts/ui_smoke_huge.js \
 *       http://127.0.0.1:8000
 * The script reads the dashboard straight from this checkout. */
"use strict";
const fs = require("fs");
const path = require("path");
const { JSDOM } = require("jsdom");

const BASE = process.argv[2] || process.env.BASE_URL || "http://127.0.0.1:8000";
const ROOT = path.resolve(__dirname, "..");
const html = fs.readFileSync(path.join(ROOT, "app/static/index.html"), "utf8");
const appjs = fs.readFileSync(path.join(ROOT, "app/static/app.js"), "utf8");

const errors = [];
const virtualConsole = new (require("jsdom").VirtualConsole)();
virtualConsole.on("jsdomError", (e) => errors.push("jsdomError: " + ((e && e.message) || e)));
virtualConsole.on("error", (...a) => errors.push("console.error: " + a.map(String).join(" ")));
const dom = new JSDOM(html.replace(
  '<script src="/static/app.js"></script>',
  `<script>${appjs}</script>`
), {
  url: "http://localhost/",
  runScripts: "dangerously",
  pretendToBeVisual: true,
  virtualConsole,
});
const { window } = dom;
window.addEventListener("error", (e) => errors.push("window.error: " + (e.message || e.error)));

// Route the app's relative fetch() to the real server.
window.fetch = (input, init) => {
  const url = typeof input === "string" ? input : input.url;
  return globalThis.fetch(BASE + url, init);
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(pred, timeout = 15000, label = "condition") {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    try { if (pred()) return true; } catch (e) { /* re-check */ }
    await sleep(120);
  }
  throw new Error("timeout waiting for: " + label);
}
const $ = (id) => window.document.getElementById(id);
function setVal(id, v) {
  const el = $(id);
  el.value = v;
  el.dispatchEvent(new window.Event("input", { bubbles: true }));
  el.dispatchEvent(new window.Event("change", { bubbles: true }));
}
function chooseEnd(kind) {
  const radio = window.document.querySelector(`input[name="endkind"][value="${kind}"]`);
  radio.checked = true;
  radio.dispatchEvent(new window.Event("change", { bubbles: true }));
}
function submitForm() {
  $("fragment-form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
}
function bodyText() { return $("detail-body").textContent; }
function detailAll() { return $("detail-title").textContent + "\n" + bodyText(); }
function diag() {
  return {
    title: $("detail-title") && $("detail-title").textContent,
    formError: $("form-error") && $("form-error").textContent,
    formErrorHidden: $("form-error") && $("form-error").classList.contains("hidden"),
    flash: $("flash") && $("flash").textContent,
    bodyHead: bodyText().slice(0, 300),
  };
}

let failures = 0;
function check(name, cond, detail = "") {
  console.log((cond ? "  ✅ " : "  ❌ ") + name + (cond ? "" : " -- " + detail));
  if (!cond) failures++;
}

(async () => {
  try {
    await waitFor(() => $("health-badge").textContent.includes("服务正常"), 10000, "health badge");
    console.log("health badge:", $("health-badge").textContent.trim());

    const ts = Date.now();

    // ---- Flow A: submit the canonical huge two-step episode via the form --
    const eidA = `ui-huge-${ts}`;
    setVal("f-episode", eidA);
    setVal("f-start", "0");
    setVal("f-steps", "1e308,1e308\n0,1e308");
    chooseEnd("natural");
    submitForm();
    await waitFor(() => detailAll().includes("片段 [0, 2)") && bodyText().includes("9.0000e+307"),
      15000, "huge detail rendered")
    const txtA = detailAll();
    check("网页渲染首步 TD 误差 9.0000e+307", txtA.includes("9.0000e+307"), txtA.slice(0, 600));
    check("网页渲染首步优势 1.8000e+307（非空）", txtA.includes("1.8000e+307"), txtA.slice(0, 600));
    check("网页渲染回报估计 1.1800e+308", txtA.includes("1.1800e+308"), txtA.slice(0, 600));
    check("网页渲染超大原始 r/V 为指数格式", txtA.includes("1.0000e+308"), txtA.slice(0, 600));
    await sleep(300);
    const listText = $("fragment-list").textContent;
    check("片段列表对 [0,2) 标为可算", listText.includes("[0, 2)") && listText.includes("可算"), listText.slice(0, 300));
    const flashA = $("flash").textContent;
    check("成功回执 flash 提示收片成功", flashA.includes("收片成功") || flashA.includes("更正"), flashA);

    // ---- Flow B: good two-step episode, then overflow correction rejected --
    const eidB = `ui-rej-${ts}`;
    // head [0,1) without end
    setVal("f-episode", eidB);
    setVal("f-start", "0");
    setVal("f-steps", "0.1,0.2");
    chooseEnd("none");
    submitForm();
    await waitFor(() => detailAll().includes("片段 [0, 1)") && bodyText().includes("0.100000"),
      15000, "good head detail")
    // tail [1,2) natural with huge value
    setVal("f-start", "1");
    setVal("f-steps", "0,1e308");
    chooseEnd("natural");
    submitForm();
    await waitFor(() => detailAll().includes("片段 [1, 2)"), 15000, "tail detail");
    // select the head fragment in the left list
    const headItem = window.document.querySelector('.frag-item[data-start="0"]');
    check("左侧列表出现头片 [0,1)", !!headItem, $("fragment-list").textContent.slice(0, 300));
    headItem.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    await waitFor(() => detailAll().includes("片段 [0, 1)") && bodyText().includes("1.8000e+307"),
      15000, "head recomputed with huge tail")
    const oldDetail = detailAll();
    check("退回前头部显示旧优势 1.8000e+307", oldDetail.includes("1.8000e+307"));

    // click "按原范围更正此片" -> correction mode prefilled
    $("btn-correct-frag").click();
    await waitFor(() => $("form-mode").textContent.includes("更正 [0, 1)"), 5000, "correction mode");
    check("更正模式起始步只读", $("f-start").readOnly === true);
    check("更正表单预填原一步", $("f-steps").value.trim() === "0.1,0.2", $("f-steps").value);
    // replace with overflow-inducing values and submit (PUT)
    setVal("f-steps", "1e308,0");
    submitForm();
    await waitFor(() => !$("form-error").classList.contains("hidden")
      && $("form-error").textContent.includes("result_out_of_range"),
      15000, "rejection error box");
    const errTxt = $("form-error").textContent;
    check("表单错误显示 result_out_of_range", errTxt.includes("result_out_of_range"), errTxt.slice(0, 400));
    check("错误指出回合 id", errTxt.includes(eidB), errTxt.slice(0, 400));
    check("错误指出步号 0", errTxt.includes("步号 0"), errTxt.slice(0, 600));
    check("错误说明原轨迹保持不变", errTxt.includes("保持不变"), errTxt.slice(0, 400));
    await sleep(300);
    // The detail pane must still show the PRE-submission head values.
    const detailAfter = detailAll();
    check("退回后中间详情仍为 [0,1) 旧片", $("detail-title").textContent.includes("片段 [0, 1)"), $("detail-title").textContent);
    check("退回后详情仍显示旧 r=0.100000", detailAfter.includes("0.100000"), detailAfter.slice(0, 500));
    check("退回后详情仍显示旧优势 1.8000e+307", detailAfter.includes("1.8000e+307"), detailAfter.slice(0, 500));
    check("退回后左侧头片仍标可算", $("fragment-list").textContent.includes("[0, 1)")
      && window.document.querySelector('.frag-item[data-start="0"] .status').textContent.includes("可算"),
      $("fragment-list").textContent.slice(0, 300));
    const flashB = $("flash").textContent;
    check("flash 提示已退回且旧数据仍展示", flashB.includes("退回"), flashB);

    // Leave correction mode (a rejected correction keeps the mode so the user
    // can edit and retry); Flow C starts a fresh episode via POST.
    $("btn-cancel-correct").click();
    await sleep(100);
    check("取消更正后回到新建模式", $("form-mode").textContent.includes("新建")
      && $("f-start").readOnly === false, $("form-mode").textContent);

    // ---- Flow C: pending huge gap still renders 待算 banner -------------
    const eidC = `ui-gap-${ts}`;
    setVal("f-episode", eidC);
    setVal("f-start", "0");
    setVal("f-steps", "1e308,1e308");
    chooseEnd("none");
    submitForm();
    // Wait for the head submit's whole async handler (and its re-render) to
    // finish; the submit button is re-enabled only in its finally block.
    await waitFor(() => $("btn-submit").disabled === false
      && bodyText().includes(eidC), 15000, "flow C head submit finished");
    check("Flow C 头片提交完成并渲染新回合", bodyText().includes(eidC));
    setVal("f-start", "3");
    setVal("f-steps", "0,1e308");
    chooseEnd("natural");
    submitForm();
    await waitFor(() => $("btn-submit").disabled === false
      && detailAll().includes("片段 [3, 4)"),
      15000, "flow C tail submit finished");
    check("Flow C 末片 [3,4) 提交后选中末片且可算", detailAll().includes("片段 [3, 4)"));
    // Select the HEAD fragment [0,1): its suffix [0,4) still lacks [1,3), so
    // the dashboard must show the pending banner with the missing range.
    const gapHeadItem = window.document.querySelector('.frag-item[data-start="0"]');
    check("Flow C 左侧存在头片 [0,1)", !!gapHeadItem, $("fragment-list").textContent.slice(0, 300));
    gapHeadItem.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    await waitFor(() => $("detail-title").textContent.includes("片段 [0, 1)")
      && bodyText().includes("待算（pending）") && (bodyText().includes("[1,3)") || bodyText().includes("[1, 3)")),
      15000, "pending banner with gap");
    check("缺轨迹时网页显示待算与缺失范围 [1,3)", bodyText().includes("待算") && (bodyText().includes("[1,3)") || bodyText().includes("[1, 3)")));

    await sleep(500);
    console.log("\nJS errors:", errors.length ? errors : "none");
    if (errors.length) failures++;
  } catch (e) {
    console.error("SMOKE FATAL:", e && e.stack || e);
    try { console.error("DIAG:", JSON.stringify(diag(), null, 2)); } catch (_) {}
    failures++;
  } finally {
    console.log(`\nUI SMOKE ${failures === 0 && errors.length === 0 ? "PASS" : "FAIL"} (failures=${failures}, js_errors=${errors.length})`);
    process.exit(failures === 0 && errors.length === 0 ? 0 : 1);
  }
})();
