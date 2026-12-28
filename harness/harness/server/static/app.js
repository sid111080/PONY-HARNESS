// PONY HARNESS UI: vanilla JS + fetch-stream для SSE. Без сборки и зависимостей.
const $ = (id) => document.getElementById(id);
const chatEl = $("chat"), inputEl = $("input"), sendBtn = $("send"),
      statsBar = $("statsbar"), attachBtn = $("attach-btn"), fileInput = $("file-input"),
      attachmentsEl = $("attachments");
let pendingAttachments = [];  // [{name, path, file}] — готово к отправке
let currentSession = "web-" + new Date().toISOString().slice(0, 10);
let history = [];   // append-only история текущего чата
let busy = false;
let abortCtrl = null;  // abort текущего стрима (кнопка ■)
let modelsData = { models: [], default: null, levels: [] };
let saveTimer = null;
let loadedModels = {};              // id -> loaded (кэш из /api/server/status)
let serverLoading = {};             // id -> is_loading (загрузка на стороне oMLX)
const loadingModels = new Set();    // id — прямо сейчас идёт загрузка

// --- тема (светлая/тёмная): тумблер в шапке, выбор хранится в localStorage ---
(function themeToggle(){
  const root = document.documentElement;
  const btnDark = $("theme-dark"), btnLight = $("theme-light");
  function setTheme(t){
    root.setAttribute("data-theme", t);
    if (btnDark) btnDark.classList.toggle("active", t === "dark");
    if (btnLight) btnLight.classList.toggle("active", t === "light");
    try { localStorage.setItem("pony-theme", t); } catch(e){}
  }
  if (btnDark) btnDark.addEventListener("click", () => setTheme("dark"));
  if (btnLight) btnLight.addEventListener("click", () => setTheme("light"));
  let saved = null;
  try { saved = localStorage.getItem("pony-theme"); } catch(e){}
  if (saved === "light" || saved === "dark") setTheme(saved);
})();

// --- статус ---
async function refreshStatus() {
  const el = $("status");
  try {
    const r = await fetch("/api/status").then((x) => x.json());
    el.textContent = r.ok ? "oMLX: онлайн" : "oMLX: недоступен";
    el.className = "status " + (r.ok ? "ok" : "err");
    if (r.ok) await refreshModels(); else refreshServerStatus();
  } catch { el.textContent = "сервер harness не отвечает"; el.className = "status err"; }
}

async function refreshModels() {
  const data = await fetch("/api/models").then((x) => x.json());
  modelsData = data;
  const sel = $("model");
  // сохраняем выбор юзера: интервал 15с сбрасывал на default; + localStorage
  const prevModel = sel.value || localStorage.getItem("pony.model") || "";
  sel.innerHTML = "";
  for (const m of data.models) {
    const opt = document.createElement("option");
    opt.value = m.id;
    // статус прямо в селекторе (как в Unsloth): ● — в памяти, ⏳ — грузится сейчас
    const mark = loadedModels[m.id] ? "  ●"
      : ((loadingModels.has(m.id) || serverLoading[m.id]) ? "  ⏳" : "");
    opt.textContent = m.id + "  (" + m.backend + ")" + mark;
    sel.appendChild(opt);
  }
  // FIX: сохранять выбор пользователя даже если модель пропала из списка.
  // Раньше: если prevModel не найден в sel.options → fallback на data.default
  // → селектор прыгал на oQ4e-mtp, даже если пользователь выбрал MLX-4bit.
  if (prevModel) {
    if ([...sel.options].some((o) => o.value === prevModel)) {
      sel.value = prevModel;
    } else {
      // модель не в списке (выгружена из oMLX) — добавляем опцию
      const opt = document.createElement("option");
      opt.value = prevModel;
      opt.textContent = prevModel + "  (не загружена)";
      sel.appendChild(opt);
      sel.value = prevModel;
    }
  } else if (data.default && [...sel.options].some((o) => o.value === data.default)) {
    sel.value = data.default;
  }
  localStorage.setItem("pony.model", sel.value);
  fillReasoning();
  applyAutoRouteUI();
}

function currentModel() {
  return modelsData.models.find((x) => x.id === $("model").value) || { levels: ["off"], caps: {} };
}

function fillReasoning() {
  const m = currentModel();
  const sel = $("reasoning");
  // сохраняем уровень юзера: интервал 15с сбрасывал на off; + localStorage
  const prev = sel.value || localStorage.getItem("pony.reasoning") || "";
  sel.innerHTML = "";
  for (const lv of m.levels) {
    const opt = document.createElement("option");
    opt.value = lv;
    opt.textContent = lv === "off" ? "off (без размышлений)" : lv;
    sel.appendChild(opt);
  }
  if (m.levels.includes(prev)) sel.value = prev;
  else if (m.levels.includes("off")) sel.value = "off";
  else sel.value = m.levels[0] || "off";
  localStorage.setItem("pony.reasoning", sel.value);
  $("budget-hint").textContent = m.levels.length === 1
    ? "эта модель: только off"
    : "бюджеты: " + Object.entries(paramsCache.budgets || {}).map(([k, v]) => k + "=" + v).join(" · ")
      + ". Размышление расходует max_tokens — держите запас.";
}

// --- параметры (round-trip с config.json) ---
let paramsCache = { temperature: 0.6, max_tokens: 2048, top_p: 1.0, auto_route: false, budgets: {} };

async function loadParams() {
  try {
    const p = await fetch("/api/params").then((x) => x.json());
    paramsCache = p;
    $("temperature").value = p.temperature;
    $("max-tokens").value = p.max_tokens;
    $("top-p").value = p.top_p;
    $("auto-route").checked = !!p.auto_route;
    applyAutoRouteUI();
  } catch { /* сервер не отвечает — остаёмся с дефолтами */ }
}

function scheduleSaveParams() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveParams, 400);
}

async function saveParams() {
  const body = {
    temperature: parseFloat($("temperature").value),
    max_tokens: parseInt($("max-tokens").value),
    top_p: parseFloat($("top-p").value),
    auto_route: $("auto-route").checked,
  };
  try {
    const r = await fetch("/api/params", {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const p = await r.json();
    if (!r.ok) { console.warn("params:", p.errors || r.status); return; }
    paramsCache = p;
    const hint = $("budget-hint");
    hint.textContent = "✓ сохранено в config.json";
    setTimeout(() => fillReasoning(), 1200);
  } catch (e) { console.warn("saveParams:", e); }
}

function applyAutoRouteUI() {
  const on = $("auto-route").checked;
  // селектор больше не блокируем: auto-route лишь понижает лёгкие задачи до 2B,
  // остальные идут в выбранную модель — пользователь должен видеть и менять выбор
  $("model").disabled = false;
  $("model").title = on
    ? "auto-route: лёгкие запросы → 2B, остальные → выбранная модель"
    : "";
}

// --- сервер oMLX (кнопки = явные команды, RUNBOOK) ---
async function refreshServerStatus() {
  const el = $("srv-status");
  try {
    const s = await fetch("/api/server/status").then((x) => x.json());
    // кэш «что в памяти» — маркеры ● в селекторе моделей (обновляется каждые 15с)
    loadedModels = {};
    serverLoading = {};
    for (const m of s.models || []) {
      loadedModels[m.id] = !!m.loaded;
      serverLoading[m.id] = !!m.is_loading;
    }
    if (!s.running) { el.textContent = "остановлен"; el.className = "hint"; return; }
    const loaded = (s.models || []).filter((m) => m.loaded);
    const parts = loaded.map((m) => m.id.replace("-MLX-4bit", "") + " " + m.size_gb + "GB");
    el.textContent = "работает" + (parts.length ? ": " + parts.join(", ") : " (модели ленивые)");
    el.className = "hint accent";  // стиль страницы (синий акцент), не зелёный
  } catch { el.textContent = "—"; }
}

let srvBusy = false;
async function srvAction(action) {
  if (srvBusy) return;
  if (action === "stop" && !confirm("Остановить oMLX? Незавершённые запросы оборвутся.")) return;
  srvBusy = true;
  const el = $("srv-status");
  el.textContent = action === "start" ? "запускаю… (модель прогреется при первом запросе)" : "останавливаю…";
  try {
    const r = await fetch("/api/server/" + action, { method: "POST" }).then((x) => x.json());
    el.textContent = (r.ok ? "✓ " : "⚠ ") + (r.msg || JSON.stringify(r));
    el.className = "hint " + (r.ok ? "ok" : "err");
  } catch (e) {
    el.textContent = "ошибка: " + e;
    el.className = "hint err";
  } finally {
    srvBusy = false;
    setTimeout(() => { refreshServerStatus(); refreshStatus(); }, 1500);
  }
}

// --- доктор ---
// --- инлайн «Доктор»/«Модели»: nav-кнопки + панели внизу сайдбара (макет) ---
function navToggle(which) {
  // «Модели» — прежнее полное меню (модалка: локальные + HF-загрузка);
  // «Доктор» — инлайн-панель внизу сайдбара
  if (which === "models") { hfOpen("local"); return; }
  const show = !$("docpanel").classList.contains("show");
  $("nav-doctor").classList.toggle("on", show);
  $("docpanel").classList.toggle("show", show);
  if (show) renderDoctor();
}

async function renderDoctor() {
  const box = $("docpanel");
  box.textContent = "";
  const note = document.createElement("div");
  note.className = "note";
  note.textContent = "диагностика…";
  box.appendChild(note);
  try {
    const d = await fetch("/api/doctor").then((x) => x.json());
    const list = d.checks || [];
    const bad = list.filter((c) => c.status !== "OK");
    box.textContent = "";
    const sum = document.createElement("div");
    sum.className = "m";
    const s1 = document.createElement("span");
    s1.className = "nm";
    s1.textContent = bad.length ? "требуют внимания" : "проверка пройдена";
    const s2 = document.createElement("span");
    s2.className = "val " + (bad.length ? "doc-warn" : "doc-ok");
    s2.textContent = (list.length - bad.length) + "/" + list.length;
    sum.appendChild(s1); sum.appendChild(s2);
    box.appendChild(sum);
    const shown = bad.length ? bad.slice(0, 4) : list.filter((c) => c.status === "OK").slice(0, 2);
    for (const c of shown) {
      const row = document.createElement("div");
      row.className = "m";
      const a = document.createElement("span");
      a.className = "nm";
      a.textContent = c.msg + (c.hint ? " — " + c.hint : "");
      const b = document.createElement("span");
      b.className = "val " + (c.status === "OK" ? "doc-ok" : c.status === "WARN" ? "doc-warn" : "doc-fail");
      b.textContent = c.status;
      row.appendChild(a); row.appendChild(b);
      box.appendChild(row);
    }
    const rf = document.createElement("div");
    rf.className = "m";
    const btn = document.createElement("button");
    btn.textContent = "↻ перепроверить";
    btn.addEventListener("click", renderDoctor);
    rf.appendChild(btn);
    box.appendChild(rf);
  } catch (e) {
    box.textContent = "";
    const er = document.createElement("div");
    er.className = "error";
    er.textContent = "ошибка: " + e;
    box.appendChild(er);
  }
}

// --- сессии ---
async function refreshSessions() {
  const list = await fetch("/api/sessions").then((x) => x.json());
  const ul = $("sessions");
  ul.innerHTML = "";
  for (const s of list) {
    const li = document.createElement("li");
    const st = document.createElement("span");
    st.className = "st";
    st.textContent = s.title || s.name;
    st.title = s.title || s.name;
    const sd = document.createElement("span");
    sd.className = "sd";
    sd.textContent = new Date(s.updated * 1000).toLocaleString("ru-RU",
      { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })
      + " · " + s.messages;
    if (s.name === currentSession) li.classList.add("active");
    const del = document.createElement("span");
    del.className = "del";
    del.textContent = "✕";
    del.title = "Удалить чат";
    del.onclick = async (e) => {
      e.stopPropagation();
      if (!confirm("Удалить чат «" + (s.title || s.name) + "»?")) return;
      await fetch("/api/sessions/" + encodeURIComponent(s.name), { method: "DELETE" });
      refreshSessions();
    };
    li.appendChild(st);
    li.appendChild(sd);
    li.appendChild(del);
    li.onclick = () => loadSession(s.name);
    ul.appendChild(li);
  }
}

// при загрузке страницы восстанавливаем самый свежий чат — история не теряется
async function initSessions() {
  try {
    const list = await fetch("/api/sessions").then((x) => x.json());
    if (list.length) { await loadSession(list[0].name); return; }
  } catch (e) { /* сервер не отвечает — покажет статус */ }
  refreshSessions();
}

async function loadSession(name) {
  const r = await fetch("/api/sessions/" + encodeURIComponent(name));
  if (!r.ok) return;
  const data = await r.json();
  currentSession = name;
  history = data.messages.filter((m) => m.role === "user" || m.role === "assistant");
  // FIX: восстанавливать модель из meta сессии, а не из localStorage/default.
  // Сессия была создана с MLX-4bit — при загрузке должна остаться MLX-4bit,
  // а не переключиться на default (oQ4e-mtp) из localStorage.
  if (data.meta && data.meta.model) {
    const sel = $("model");
    const savedModel = data.meta.model;
    // пробуем найти в текущем списке, если нет — добавляем опцию
    if ([...sel.options].some((o) => o.value === savedModel)) {
      sel.value = savedModel;
    } else {
      const opt = document.createElement("option");
      opt.value = savedModel;
      opt.textContent = savedModel + "  (не загружена)";
      sel.appendChild(opt);
      sel.value = savedModel;
    }
    localStorage.setItem("pony.model", savedModel);
    fillReasoning();
  }
  renderHistory();
  restoreStats();  // панель статистики переживает перезагрузку (localStorage)
  refreshSessions();
}

function newChat() {
  currentSession = "web-" + new Date().toISOString().slice(0, 16)
    .replace("T", "-").replace(":", "");
  history = [];
  chatEl.innerHTML = "";
  statsBar.innerHTML = "";  // новый чат — статистика пока пуста
  refreshSessions();
}

// --- рендер ---
function renderHistory() {
  chatEl.innerHTML = "";
  for (const m of history) {
    if (Array.isArray(m.content)) {
      // вложения в сообщении: текст документа (📄/📊/📑-часть) — сворачиваемым чипом,
      // картинка — карточкой; обычный текст — пузырём
      for (const p of m.content) {
        if (p.type === "text") {
          if (/^[\uD83D\uDCC4\uD83D\uDCCA\uD83D\uDCC5]/.test(p.text || ""))
            addDocPart(p.text, (p.text || "").split("\n")[0].slice(0, 50));
          else addBubble(m.role, p.text);
        } else if (p.type === "image_path")
          addImageCard((p.path || "").split("/").pop(), p.path,
                       m.role === "user" ? "📎 вложение" : "🖼 скриншот");
      }
    } else {
      addBubble(m.role, m.content);
    }
  }
  chatEl.scrollTop = chatEl.scrollHeight;
}

function addImageCard(name, path, label) {
  const div = document.createElement("div");
  div.className = "toolcard imgcard";
  div.innerHTML = '<div class="th"><span class="ti">🖼</span><b></b></div>';
  div.querySelector("b").textContent =
    (label ? label + " · " : "") + (name || "изображение");
  const img = document.createElement("img");
  img.className = "shot";
  img.loading = "lazy";
  img.src = "/screenshots/" + encodeURIComponent(name || "");
  img.onerror = () => img.replaceWith(Object.assign(document.createElement("div"),
    { className: "targs", textContent: "изображение недоступно: " + (path || "") }));
  div.appendChild(img);
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function addBubble(role, text) {
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.innerHTML = '<div class="who">' + (role === "user" ? "вы" : "pony") + '</div><div class="body"></div>';
  div.querySelector(".body").textContent = text;
  chatEl.appendChild(div);
  return div.querySelector(".body");
}

function addThinking() {
  const det = document.createElement("details");
  det.className = "think";
  det.open = false;  // свёрнуты по умолчанию (запрос пользователя 27.12): виден только финальный ответ
  det.innerHTML = "<summary>размышление…</summary><div class=\'body\'></div>";
  chatEl.appendChild(det);
  return det;
}

// --- панель статистики (#statsbar между чатом и вводом) ---
// живьём во время генерации (токены/сек), финал по done-метрикам сервера;
// переживает перезагрузку: localStorage per-session.
let liveTimer = null, liveTokens = 0, liveT0 = 0;

function plural(n, one, few, many) {
  const a = n % 10, b = n % 100;
  if (a === 1 && b !== 11) return one;
  if (a >= 2 && a <= 4 && (b < 12 || b > 14)) return few;
  return many;
}

function statsParts(m, elapsed, label) {
  const parts = [];
  if (label) parts.push("модель: " + label);
  if (m && m.ctx_total) {
    const pct = Math.round((m.ctx_used || 0) * 100 / m.ctx_total);
    parts.push("контекст " + (m.ctx_used || 0).toLocaleString("ru-RU") + "/"
      + m.ctx_total.toLocaleString("ru-RU") + " (" + pct + "%)");
  }
  if (m && m.gen_tps) parts.push("gen " + Math.round(m.gen_tps) + " t/s");
  if (m && m.prefill_tps) parts.push("prefill " + Math.round(m.prefill_tps) + " t/s");
  if (m && m.ttft_s) parts.push("ttft " + m.ttft_s + " s");
  if (m && m.cached_tokens) parts.push("cached " + m.cached_tokens);
  if (elapsed != null) parts.push("всего " + elapsed + " с");
  return parts;
}

function showStats(parts, live) {
  statsBar.innerHTML = parts.map((p, i) =>
    "<span" + (live && i === parts.length - 1 ? ' class="live"' : "") + ">"
    + p + "</span>").join("");
}

function persistStats(label, m, elapsed) {
  try {
    localStorage.setItem("harness.stats." + currentSession,
      JSON.stringify({ label: label, m: m, elapsed: elapsed }));
  } catch { /* localStorage недоступен — не критично */ }
}

function restoreStats() {
  try {
    const s = JSON.parse(localStorage.getItem("harness.stats." + currentSession) || "null");
    if (s) showStats(statsParts(s.m, s.elapsed, s.label));
    else statsBar.innerHTML = "";
  } catch { statsBar.innerHTML = ""; }
}

function liveTick(label) {
  const sec = (Date.now() - liveT0) / 1000;
  const parts = [];
  if (label) parts.push("модель: " + label);
  parts.push(liveTokens + " " + plural(liveTokens, "токен", "токена", "токенов"));
  if (sec > 0.5) parts.push("~" + Math.round(liveTokens / sec) + " t/s");
  parts.push(sec.toFixed(1) + " с");
  showStats(parts, true);
}

function startLive(label) {
  clearInterval(liveTimer);
  liveTokens = 0;
  liveT0 = Date.now();
  liveTick(label);
  liveTimer = setInterval(() => liveTick(label), 500);
}

function stopLive() { clearInterval(liveTimer); liveTimer = null; }

function addError(text) {
  const div = document.createElement("div");
  div.className = "error";
  div.textContent = "⚠ " + text;
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function addNotice(text) {
  const div = document.createElement("div");
  div.style.cssText = "margin:6px 0;padding:6px 10px;border-left:3px solid #6b7cff;" +
    "background:rgba(107,124,255,0.08);border-radius:6px;color:#aab4d8;font-size:13px;";
  div.textContent = text;
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
  return div;  // вызывающий может обновить текст (прогресс загрузки модели)
}

// --- агентский режим (фаза 2): карточки инструментов и подтверждения ---
let agentMode = localStorage.getItem("pony-agent") === "1";
const toolCards = new Map();  // approval/tool id -> карточка

function addToolCard(id, name, args) {
  // 27.12: лог тулзов свёрнут по умолчанию — одна строка «🔧 имя ✓ · превью аргументов».
  // Полный JSON аргументов и результат — внутри, раскрывается кликом.
  const det = document.createElement("details");
  det.className = "toolcard";
  const sum = document.createElement("summary");
  sum.className = "th";
  sum.innerHTML = '<span class="ti">🔧</span><b></b><span class="tprev"></span><span class="tst">…</span>';
  sum.querySelector("b").textContent = name;
  sum.querySelector(".tprev").textContent = (args || "").replace(/\s+/g, " ").slice(0, 70);
  const argsEl = document.createElement("div");
  argsEl.className = "targs";
  argsEl.textContent = args;
  det.appendChild(sum);
  det.appendChild(argsEl);
  chatEl.appendChild(det);
  chatEl.scrollTop = chatEl.scrollHeight;
  if (id) toolCards.set(id, det);
  return det;
}

// подтверждение — модальное окно (как в Unsloth): «Разрешить один раз / Всегда / Запретить»
let pendingApproval = null;  // {id, name} — активный запрос подтверждения

function openApprovalModal(id, name, args) {
  pendingApproval = { id, name };
  $("approval-name").textContent = name;
  $("approval-args").textContent = args;
  $("approval-modal").classList.remove("hidden");
}

async function decideApproval(decision) {
  if (!pendingApproval) return;
  const { id } = pendingApproval;
  pendingApproval = null;
  $("approval-modal").classList.add("hidden");
  await fetch("/api/approval", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id, decision }),
  }).catch(() => {});
}

function fillToolResult(id, name, ok, output) {
  let card = id && toolCards.get(id);
  if (!card) {
    const all = chatEl.querySelectorAll(".toolcard");
    for (let i = all.length - 1; i >= 0; i--) {
      const b = all[i].querySelector("b");
      if (b && b.textContent === name) { card = all[i]; break; }
    }
  }
  if (!card) card = addToolCard(null, name, "");
  const st = card.querySelector(".tst");
  if (st) {
    st.textContent = ok ? "✓" : "✗";
    st.className = "tst " + (ok ? "ok" : "err");
  }
  const det = document.createElement("details");
  det.className = "tout";
  const sm = document.createElement("summary");
  sm.textContent = "результат";
  const pre = document.createElement("pre");
  pre.textContent = output;
  det.appendChild(sm);
  det.appendChild(pre);
  card.appendChild(det);
  chatEl.scrollTop = chatEl.scrollHeight;
}

// --- вложения: загрузка + превью ---
async function uploadAttachment(file) {
  const fd = new FormData();
  fd.append("file", file);
  try {
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      addError("ошибка загрузки: " + (e.error || r.status));
      return null;
    }
    return await r.json();  // {ok, name, path}
  } catch (e) {
    addError("ошибка загрузки: " + e);
    return null;
  }
}

const DOC_ICONS = { pdf: "📄", xlsx: "📊", pptx: "📑", docx: "📄", text: "📃" };

function renderAttachments() {
  attachmentsEl.innerHTML = "";
  pendingAttachments.forEach((att, i) => {
    const div = document.createElement("div");
    const btn = document.createElement("button");
    btn.className = "remove";
    btn.textContent = "×";
    btn.title = "Убрать";
    btn.onclick = () => {
      pendingAttachments.splice(i, 1);
      renderAttachments();
    };
    if (att.kind === "image") {
      div.className = "attachment-item";
      const img = document.createElement("img");
      img.src = "/screenshots/" + encodeURIComponent(att.name);
      div.appendChild(img);
    } else {
      div.className = "attachment-item doc";
      const icon = document.createElement("div");
      icon.className = "docicon";
      icon.textContent = DOC_ICONS[att.kind] || "📎";
      const nm = document.createElement("div");
      nm.className = "docname";
      nm.textContent = att.name;
      div.appendChild(icon);
      div.appendChild(nm);
    }
    div.appendChild(btn);
    attachmentsEl.appendChild(div);
  });
}

async function handleFiles(files) {
  for (const file of files) {
    const res = await uploadAttachment(file);
    if (res) {
      pendingAttachments.push({ name: res.name, kind: res.kind, parts: res.parts || [] });
    }
  }
  renderAttachments();
}

// сворачиваемый чип документа в чате (содержимое не раздувает ленту)
function addDocPart(text, label) {
  const det = document.createElement("details");
  det.className = "think docpart";
  const sum = document.createElement("summary");
  const first = (text || "").split("\n")[0].slice(0, 70);
  sum.textContent = (label ? label + " · " : "") + first + " · " + (text || "").length + " симв.";
  const body = document.createElement("div");
  body.className = "body";
  body.textContent = text;
  det.appendChild(sum);
  det.appendChild(body);
  chatEl.appendChild(det);
  chatEl.scrollTop = chatEl.scrollHeight;
}

attachBtn.onclick = () => fileInput.click();
attachBtn.title = "Прикрепить файл · или вставить из буфера (⌘V) · или перетащить";
fileInput.onchange = (e) => {
  handleFiles(Array.from(e.target.files));
  e.target.value = "";  // сброс для повторного выбора того же файла
};

// вставка картинок/документов из буфера обмена (запрос 27.12): ⌘V/Ctrl+V
// работает в любой точке страницы. Скриншоты из буфера приходят без имени
// («image.png») — переименовываем во временное, файлы из Finder сохраняют имена.
// Обычный текст не трогаем (вставка в поле ввода работает как раньше).
function clipboardFile(file) {
  const generic = !file.name || file.name === "image.png" ||
    !/\.[A-Za-z0-9]{1,8}$/.test(file.name);
  if (!generic) return file;
  const ext = (file.type.split("/")[1] || "png").split(";")[0];
  const ts = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  return new File([file], `clipboard-${ts}.${ext}`, { type: file.type });
}
document.addEventListener("paste", async (e) => {
  const items = e.clipboardData && e.clipboardData.items;
  if (!items) return;
  const files = [];
  for (const it of items) {
    if (it.kind === "file") {
      const f = it.getAsFile();
      if (f) files.push(clipboardFile(f));
    }
  }
  if (!files.length) return;  // нет файлов — это текст, не мешаем вставке
  e.preventDefault();
  await handleFiles(files);
});

// drag-drop на composer
const composerEl = $("composer");
composerEl.addEventListener("dragover", (e) => {
  e.preventDefault();
  composerEl.style.outline = "2px dashed var(--accent)";
});
composerEl.addEventListener("dragleave", () => {
  composerEl.style.outline = "";
});
composerEl.addEventListener("drop", (e) => {
  e.preventDefault();
  composerEl.style.outline = "";
  if (e.dataTransfer.files.length) handleFiles(Array.from(e.dataTransfer.files));
});

// --- отправка + SSE-стрим ---
async function send() {
  const message = inputEl.value.trim();
  if ((!message && !pendingAttachments.length) || busy) return;
  busy = true;
  // кнопка отправки превращается в ■ (стоп): клик — остановка генерации/действий
  sendBtn.classList.add("stop");
  sendBtn.textContent = "■";
  sendBtn.title = "Остановить";
  abortCtrl = new AbortController();
  inputEl.value = "";
  if (message) addBubble("user", message);  // пустой текст + вложение — без пустого пузыря
  // вложения рендерим сразу в чате: картинки — карточкой, документы — чипом
  for (const att of pendingAttachments) {
    for (const p of (att.parts || [])) {
      if (p.type === "image_path")
        addImageCard((p.path || "").split("/").pop(), p.path, "📎 вложение");
      else if (p.type === "text")
        addDocPart(p.text, (p.text || "").split("\n")[0].slice(0, 50));
    }
  }
  let thinkEl = null, thinkBody = null, answerEl = null;
  let modelLabel = "";
  const payload = {
    message, history,
    attachments: pendingAttachments.map(a => ({ name: a.name, kind: a.kind, parts: a.parts })),
    // всегда шлём значение селектора: auto-route умеет только ПОНЗИТЬ лёгкую задачу
    // до 2B на сервере; null заставлял сервер подставлять default_model из
    // config.json и перетирать выбор пользователя (баг 27.12: запросы уезжали
    // на oQ4e-mtp, хотя в селекторе была выбрана MLX-4bit)
    model: $("model").value,
    reasoning: $("reasoning").value,
    temperature: parseFloat($("temperature").value),
    max_tokens: parseInt($("max-tokens").value),
    top_p: parseFloat($("top-p").value),
    session: currentSession,
    tools: agentMode,
  };
  try {
    const resp = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: abortCtrl.signal,
    });
    if (!resp.ok || !resp.body) {
      let msg = "HTTP " + resp.status;
      try { msg = (await resp.json()).error || msg; } catch {}
      addError(msg);
      return;
    }
    // сервер сообщение принял — чипы вложений убираем СЕЙЧАС, а не по окончании
    // стрима (баг 27.12: во время долгого агентского прогона превью висело
    // рядом с полем ввода). При сетевой ошибке (catch ниже) чипы останутся.
    pendingAttachments = [];
    renderAttachments();
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, idx); buf = buf.slice(idx + 2);
        let ev = "message", data = "";
        for (const line of raw.split("\n")) {
          if (line.startsWith("event: ")) ev = line.slice(7);
          else if (line.startsWith("data: ")) data += line.slice(6);
        }
        if (!data) continue;
        let d; try { d = JSON.parse(data); } catch { continue; }
        if (ev === "start") {
          modelLabel = (d.model || "").replace("-MLX-4bit", "");
          if (d.auto) modelLabel += " (auto: " + d.auto + ")";
          if (d.tools) modelLabel += " 🛠";
          startLive(modelLabel);  // панель оживает: токены/сек текут построчно
        } else if (ev === "reasoning") {
          if (!thinkEl) { thinkEl = addThinking(); thinkBody = thinkEl.querySelector(".body"); }
          thinkBody.textContent += d.text;
          chatEl.scrollTop = chatEl.scrollHeight;
        } else if (ev === "token") {
          liveTokens++;
          if (!answerEl) {
            if (thinkEl) { thinkEl.open = false; thinkEl.querySelector("summary").textContent = "размышление"; }
            answerEl = addBubble("assistant", "");
            answerEl.classList.add("streaming");
          }
          answerEl.textContent += d.text;
          chatEl.scrollTop = chatEl.scrollHeight;
        } else if (ev === "tool_call" || ev === "tool_result") {
          // тулзы в чате не показываем (запрос пользователя 27.12): ход работы
          // виден по live-статистике (токены/время), опасные вызовы — модалка
          // подтверждения. addToolCard/fillToolResult останутся в коде — можно
          // вернуть рендер одной строкой.
        } else if (ev === "approval") {
          openApprovalModal(d.id, d.name, d.arguments);
        } else if (ev === "image") {
          // скриншот агента (пользовательские вложения рисуются локально при отправке)
          addImageCard(d.name, d.path, "🖼 скриншот агента");
        } else if (ev === "compaction") {
          // rolling context (PLAN §3.1): старые ходы заменены саммари 2B
          addNotice("📦 Контекст сжат: ~" + d.before + " → ~" + d.after +
                    " токенов (порог " + d.threshold + ") — старые ходы → саммари");
        } else if (ev === "done") {
          if (answerEl) answerEl.classList.remove("streaming");
          else if (d.finish_reason === "length")
            addError("модель упёрлась в лимит токенов внутри размышления — " +
                     "ответ пуст. Понизьте уровень reasoning или увеличьте max_tokens");
          if (d.messages) history = d.messages;
          refreshSessions();  // список чатов: новый/обновлённый, заголовок, счётчик
          stopLive();
          showStats(statsParts(d.metrics || {}, d.elapsed_s, modelLabel));
          persistStats(modelLabel, d.metrics || {}, d.elapsed_s);
        } else if (ev === "error") {
          addError(d.message);
        }
      }
    }
    if (answerEl) answerEl.classList.remove("streaming");
  } catch (e) {
    if (e.name === "AbortError") {
      addError("⏹ остановлено пользователем");
      // частичная статистика прерванного — панель остаётся информативной
      stopLive();
      const sec = ((Date.now() - liveT0) / 1000).toFixed(1);
      const parts = [];
      if (modelLabel) parts.push("модель: " + modelLabel);
      parts.push(liveTokens + " " + plural(liveTokens, "токен", "токена", "токенов"));
      parts.push("⏹ " + sec + " с");
      showStats(parts, true);
      persistStats(modelLabel, {}, sec);
    } else {
      addError("соединение прервано: " + e);
    }
  } finally {
    stopLive();
    busy = false;
    abortCtrl = null;
    sendBtn.classList.remove("stop");
    sendBtn.textContent = "➤";
    sendBtn.title = "Отправить";
    sendBtn.disabled = false;
    inputEl.focus();
    chatEl.scrollTop = chatEl.scrollHeight;
    // вложения очищаются сразу после приёмa сообщения сервером (см. выше)
  }
}

// кнопка ■: обрываем стрим на клиенте + ставим флаг отмены на сервере
function stopAction() {
  if (abortCtrl) abortCtrl.abort();
  fetch("/api/cancel", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session: currentSession }),
  }).catch(() => {});
}

// --- model manager (HF через oMLX admin API) ---
let hfTimer = null;
let localTimer = null;
let localSig = "";

let currentDirs = [];

function hfOpen(tab) {
  $("hf-modal").classList.remove("hidden");
  hfSwitchTab(tab || "local");  // tab: local | hf
  clearInterval(hfTimer);
  hfTimer = setInterval(hfTasks, 3000);
  // автообновление локальной вкладки, пока модалка открыта (27.12: список
  // устаревал — модель грузилась/выгружалась, а список менялся только по ↻).
  // Перерисовываем только при реальном изменении loaded/is_loading.
  clearInterval(localTimer);
  localTimer = setInterval(() => {
    if ($("pane-local").classList.contains("hidden")) return;
    fetch("/api/server/status").then((x) => x.json()).then((st) => {
      const sig = (st.models || []).map((m) =>
        m.id + (m.loaded ? "1" : m.is_loading ? "l" : "0")).join(",");
      if (sig !== localSig) { localSig = sig; hfLocal(); refreshServerStatus(); }
    }).catch(() => {});
  }, 2500);
}

function hfSwitchTab(which) {
  const local = which === "local";
  $("tab-btn-local").classList.toggle("active", local);
  $("tab-btn-hf").classList.toggle("active", !local);
  $("pane-local").classList.toggle("hidden", !local);
  $("pane-hf").classList.toggle("hidden", local);
  if (local) { hfLocal(); refreshDirs(); }
  else { hfTasks(); if (!$("hf-results").children.length) hfSearch(); }
}

// --- каталоги моделей на компьютере (oMLX model_dirs, runtime-обновление) ---
async function refreshDirs() {
  const box = $("model-dirs");
  if (!box) return;
  box.innerHTML = "<div class='hint'>…</div>";
  try {
    const d = await fetch("/api/model-dirs").then((x) => x.json());
    if (d.error) { box.innerHTML = "<div class='error'>" + d.error + "</div>"; return; }
    currentDirs = (d.model_dirs || [])
      .map((x) => (typeof x === "string" ? x : (x.path || x.dir || "")))
      .filter(Boolean);
    if (!currentDirs.length) { box.innerHTML = "<div class='hint'>каталогов нет</div>"; return; }
    box.innerHTML = "";
    for (const dir of currentDirs) {
      const chip = document.createElement("span");
      chip.className = "dir-chip";
      const span = document.createElement("span");
      span.textContent = dir;
      chip.appendChild(span);
      if (currentDirs.length > 1) {
        const del = document.createElement("button");
        del.className = "del";
        del.textContent = "✕";
        del.title = "Убрать каталог из oMLX";
        del.onclick = () => dirRemove(dir);
        chip.appendChild(del);
      }
      box.appendChild(chip);
    }
  } catch (e) {
    box.innerHTML = "<div class='error'>" + e + "</div>";
  }
}

async function dirAdd() {
  const inp = $("new-dir");
  const dir = inp.value.trim();
  if (!dir) return;
  const btn = $("dir-add");
  btn.disabled = true;
  try {
    const r = await fetch("/api/model-dirs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_dirs: [...currentDirs, dir] }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) alert(d.error || d.detail || ("HTTP " + r.status));
    else { inp.value = ""; refreshDirs(); hfLocal(); }
  } finally { btn.disabled = false; }
}

async function dirRemove(dir) {
  if (!confirm("Убрать каталог " + dir + " из oMLX?")) return;
  const r = await fetch("/api/model-dirs", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_dirs: currentDirs.filter((x) => x !== dir) }),
  });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) alert(d.error || d.detail || ("HTTP " + r.status));
  refreshDirs(); hfLocal();
}

async function hfLocal() {
  const box = $("hf-local");
  if (!box) return;
  box.innerHTML = "<div class='hint'>…</div>";
  try {
    const [md, st] = await Promise.all([
      fetch("/api/models").then((x) => x.json()),
      fetch("/api/server/status").then((x) => x.json()),
    ]);
    const loadedMap = {}, loadingMap = {};
    for (const m of st.models || []) {
      loadedMap[m.id] = m.loaded;
      loadingMap[m.id] = !!m.is_loading;
    }
    const models = md.models || [];
    if (!models.length) { box.innerHTML = "<div class='hint'>моделей нет</div>"; return; }
    box.innerHTML = "";
    for (const m of models) {
      const isLoaded = !!loadedMap[m.id];
      const isLoading = !isLoaded && !!loadingMap[m.id];
      const row = document.createElement("div");
      row.className = "hf-row";
      const name = document.createElement("span");
      name.className = "hf-id";
      name.textContent = m.id + (isLoaded ? " ● в памяти" : isLoading ? " ⏳ загружается…" : "");
      row.appendChild(name);
      row.appendChild(document.createElement("span"));
      const btn = document.createElement("button");
      if (isLoaded) {
        btn.textContent = "⏏ Выгрузить";
        btn.onclick = () => modelAction(m.id, "unload", btn);
      } else if (isLoading) {
        btn.textContent = "⏳ …";
        btn.disabled = true;
      } else {
        btn.textContent = "⬆ Загрузить";
        btn.onclick = () => modelAction(m.id, "load", btn);
      }
      row.appendChild(btn);
      box.appendChild(row);
    }
  } catch (e) {
    box.innerHTML = "<div class='error'>" + e + "</div>";
  }
}

async function modelAction(id, action, btn) {
  btn.disabled = true;
  btn.textContent = action === "load" ? "… грузится" : "…";
  try {
    const r = await fetch(`/api/models/${encodeURIComponent(id)}/${action}`, { method: "POST" });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) alert(d.error || d.detail || ("HTTP " + r.status));
  } finally {
    hfLocal();
    refreshServerStatus();
  }
}

// Загрузка модели прямо из чата (запрос 27.12, «как в Unsloth»): выбор модели
// в селекторе запускает её загрузку в oMLX с прогрессом в ленте. Дубликаты
// отсекаются loadingModels; программная смена sel.value (loadSession/восстановление
// выбора) события change не генерирует — случайных загрузок при открытии чата нет.
async function loadModelFromChat(id) {
  if (!id || loadedModels[id] || loadingModels.has(id)) return;
  loadingModels.add(id);
  refreshModels();  // опция получит маркер ⏳
  const notice = addNotice("⏳ Загрузка модели " + id + "… (35B ~15–40 с, 2B ~5–10 с)");
  try {
    const r = await fetch(`/api/models/${encodeURIComponent(id)}/load`, { method: "POST" });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.error || d.detail || ("HTTP " + r.status));
    loadedModels[id] = true;
    notice.textContent = "✓ " + id + " загружена — можно отправлять запросы";
  } catch (e) {
    notice.textContent = "⚠ " + id + ": не удалось загрузить — " + e.message;
  } finally {
    loadingModels.delete(id);
    refreshServerStatus();
    refreshModels();
  }
}

function hfClose() {
  $("hf-modal").classList.add("hidden");
  clearInterval(hfTimer);
  clearInterval(localTimer);
}

async function hfSearch() {
  const box = $("hf-results");
  box.innerHTML = "<div class='hint'>ищу на Hugging Face…</div>";
  const q = encodeURIComponent($("hf-q").value.trim());
  const mlx = $("hf-mlx").checked;
  try {
    const r = await fetch(`/api/hf/search?q=${q}&limit=20&mlx_only=${mlx}`);
    const d = await r.json();
    if (!r.ok) { box.innerHTML = "<div class='error'>" + (d.error || r.status) + "</div>"; return; }
    const items = d.models || d.trending || d.results || (Array.isArray(d) ? d : []);
    box.innerHTML = "";
    if (d.source === "recommended" && items.length) {
      box.innerHTML = "<div class='hint'>пустой запрос → показаны тренды MLX</div>";
    }
    if (!items.length) {
      box.innerHTML += "<div class='hint'>ничего не найдено</div>";
      return;
    }
    for (const it of items) {
      const id = it.repo_id || it.id || it.modelId || it.model_id || JSON.stringify(it).slice(0, 60);
      const size = it.size || it.total_size || it.size_on_disk || 0;
      const row = document.createElement("div");
      row.className = "hf-row";
      const sizeTxt = size ? " · " + (size / 1e9).toFixed(1) + " GB" : "";
      row.innerHTML = "<span class='hf-id'></span><span class='hint'></span>";
      row.querySelector(".hf-id").textContent = id;
      row.querySelector(".hint").textContent = sizeTxt;
      const btn = document.createElement("button");
      btn.textContent = "↓ Скачать";
      btn.onclick = () => hfDownload(id, btn);
      row.appendChild(btn);
      box.appendChild(row);
    }
  } catch (e) {
    box.innerHTML = "<div class='error'>ошибка: " + e + "</div>";
  }
}

async function hfDownload(repoId, btn) {
  if (btn) { btn.disabled = true; btn.textContent = "…"; }
  try {
    const r = await fetch("/api/hf/download", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo_id: repoId }),
    });
    const d = await r.json();
    if (!r.ok) { alert(d.error || ("HTTP " + r.status)); }
    hfTasks();
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "↓ Скачать"; }
  }
}

async function hfTasks() {
  const box = $("hf-tasks");
  try {
    const r = await fetch("/api/hf/tasks");
    const d = await r.json();
    if (!r.ok) { box.innerHTML = "<div class='hint'>" + (d.error || r.status) + "</div>"; return; }
    const tasks = d.tasks || (Array.isArray(d) ? d : []);
    if (!tasks.length) { box.innerHTML = "<div class='hint'>загрузок нет</div>"; return; }
    box.innerHTML = "";
    for (const t of tasks) {
      const row = document.createElement("div");
      row.className = "hf-row";
      const id = t.repo_id || t.id || t.model_id || "?";
      const prog = t.progress != null ? " · " + Math.round(t.progress) + "%" : "";
      row.innerHTML = "<span class='hf-id'></span><span class='hint'></span>";
      row.querySelector(".hf-id").textContent = id;
      row.querySelector(".hint").textContent = (t.status || "") + prog;
      box.appendChild(row);
    }
  } catch { /* модалка закрыта — не мешаем */ }
}

// --- wire-up ---
$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  if (busy) stopAction(); else send();
});
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
$("model").addEventListener("change", fillReasoning);
$("model").addEventListener("change", () => loadModelFromChat($("model").value));
$("new-chat").addEventListener("click", newChat);
for (const id of ["temperature", "max-tokens", "top-p"]) {
  $(id).addEventListener("input", scheduleSaveParams);
}
$("auto-route").addEventListener("change", () => { applyAutoRouteUI(); scheduleSaveParams(); });
$("srv-start").addEventListener("click", () => srvAction("start"));
$("srv-stop").addEventListener("click", () => srvAction("stop"));
$("nav-doctor").addEventListener("click", () => navToggle("doctor"));
$("nav-models").addEventListener("click", () => navToggle("models"));
$("hf-close").addEventListener("click", hfClose);
$("hf-search-btn").addEventListener("click", hfSearch);
$("hf-q").addEventListener("keydown", (e) => { if (e.key === "Enter") hfSearch(); });
$("hf-refresh").addEventListener("click", hfTasks);
$("hf-local-refresh").addEventListener("click", hfLocal);
$("hf-modal").addEventListener("click", (e) => { if (e.target === $("hf-modal")) hfClose(); });
$("tab-btn-local").addEventListener("click", () => hfSwitchTab("local"));
$("tab-btn-hf").addEventListener("click", () => hfSwitchTab("hf"));
$("dirs-refresh").addEventListener("click", refreshDirs);
$("dir-add").addEventListener("click", dirAdd);
$("new-dir").addEventListener("keydown", (e) => { if (e.key === "Enter") dirAdd(); });

// тумблер агентского режима (🛠 в композере)
$("agent-toggle").onclick = () => {
  agentMode = !agentMode;
  localStorage.setItem("pony-agent", agentMode ? "1" : "0");
  $("agent-toggle").classList.toggle("on", agentMode);
};
$("agent-toggle").classList.toggle("on", agentMode);

// кнопки модалки подтверждения
$("approval-once").onclick = () => decideApproval("once");
$("approval-always").onclick = () => decideApproval("always");
$("approval-deny").onclick = () => decideApproval("deny");

loadParams();
refreshStatus();
initSessions();
refreshServerStatus();
setInterval(() => { refreshStatus(); refreshServerStatus(); }, 15000);

// --- eval UI (FINDINGS §11: за прогон строго одна модель) ---
let evalTimer = null;
let evalCats = {};
let evalHistTs = null;   // какой прогон уже отрисован в истории

function evalShort(m) { return (m || "").replace("Qwen4-35B-A3B-", ""); }

async function evalOpen() {
  $("eval-modal").classList.remove("hidden");
  await Promise.all([evalFillModels(), evalFillCats(), evalHistory()]);
  evalPoll();
  clearInterval(evalTimer);
  evalTimer = setInterval(evalPoll, 2000);
}
function evalClose() {
  $("eval-modal").classList.add("hidden");
  clearInterval(evalTimer);
}

async function evalFillModels() {
  const sel = $("eval-model");
  sel.textContent = "";
  let st = {};
  try { st = await fetch("/api/server/status").then((x) => x.json()); } catch {}
  for (const m of st.models || []) {
    const o = document.createElement("option");
    o.value = m.id;
    o.textContent = m.id + (m.loaded ? "  ●" : m.is_loading ? "  ⏳" : "");
    if (m.loaded) o.selected = true;
    sel.appendChild(o);
  }
}

async function evalFillCats() {
  let d = {};
  try { d = await fetch("/api/eval/tasks").then((x) => x.json()); } catch {}
  evalCats = d.cats || {};
  const box = $("eval-cats");
  box.textContent = "";
  const row = document.createElement("div");
  row.className = "eval-cats-row";
  for (const [cat, n] of Object.entries(evalCats)) {
    const lab = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox"; cb.checked = true; cb.dataset.cat = cat;
    lab.appendChild(cb);
    lab.appendChild(document.createTextNode(cat + " (" + n + ")"));
    row.appendChild(lab);
  }
  box.appendChild(row);
}

function evalSetRunning(on) {
  $("eval-start").classList.toggle("hidden", on);
  $("eval-cancel").classList.toggle("hidden", !on);
}

async function evalStart() {
  const model = $("eval-model").value || null;
  const all = Object.keys(evalCats);
  const cats = [...document.querySelectorAll("#eval-cats input:checked")].map((c) => c.dataset.cat);
  const r = await fetch("/api/eval/start", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, cats: cats.length && cats.length < all.length ? cats : null }) });
  const d = await r.json();
  if (!r.ok) { alert(d.error || "ошибка запуска eval"); return; }
  evalSetRunning(true);
  evalPoll();
}

async function evalCancel() { await fetch("/api/eval/cancel", { method: "POST" }); }

async function evalPoll() {
  let s;
  try { s = await fetch("/api/eval/status").then((x) => x.json()); } catch { return; }
  evalSetRunning(!!s.running);
  if (s.total) {
    $("eval-progress").classList.remove("hidden");
    $("eval-bar-fill").style.width = Math.round(100 * s.done / s.total) + "%";
    const mm = s.elapsed ? Math.floor(s.elapsed / 60) + "м " + Math.round(s.elapsed % 60) + "с" : "";
    $("eval-progress-text").textContent = s.running
      ? s.done + "/" + s.total + " · OK " + s.passed + (s.current ? " · " + s.current : "") + (mm ? " · " + mm : "")
      : s.done + "/" + s.total + " · OK " + s.passed +
        (s.error ? " · ошибка: " + s.error : s.saved ? " · сохранено: " + s.saved : "");
  }
  if (s.results && s.results.length) evalRenderResults(s);
  if (!s.running && s.saved && s.saved !== evalHistTs) evalHistory();
}

function evalRenderResults(s) {
  const box = $("eval-results");
  box.textContent = "";
  const byCat = {};
  for (const r of s.results) {
    byCat[r.cat] = byCat[r.cat] || { ok: 0, n: 0 };
    byCat[r.cat].n++; if (r.passed) byCat[r.cat].ok++;
  }
  const tbl = document.createElement("table");
  tbl.className = "eval-table";
  tbl.innerHTML = "<tr><th>категория</th><th>результат</th></tr>";
  for (const [cat, v] of Object.entries(byCat)) {
    const tr = document.createElement("tr");
    const cls = v.ok === v.n ? "ok" : v.ok === 0 ? "fail" : "";
    tr.innerHTML = "<td>" + cat + "</td><td class=\"" + cls + "\">" + v.ok + "/" + v.n + "</td>";
    tbl.appendChild(tr);
  }
  const tot = document.createElement("tr");
  tot.innerHTML = "<td><b>ИТОГО</b></td><td><b>" + s.passed + "/" + s.results.length + "</b></td>";
  tbl.appendChild(tot);
  box.appendChild(tbl);
  const fails = s.results.filter((r) => !r.passed);
  if (fails.length) {
    const f = document.createElement("div");
    f.className = "note";
    f.textContent = "провалы: " + fails.map((r) => r.id).join(", ");
    box.appendChild(f);
  }
}

async function evalHistory() {
  const box = $("eval-history");
  box.textContent = "";
  let rows = [];
  try { rows = await fetch("/api/eval/history").then((x) => x.json()); } catch {}
  evalHistTs = rows.length ? rows[0].ts : null;
  if (!rows.length) {
    const e = document.createElement("div");
    e.className = "hint";
    e.textContent = "прогонов ещё не было";
    box.appendChild(e);
    return;
  }
  for (const r of rows) {
    const row = document.createElement("div");
    row.className = "eval-hist-row";
    const m = document.createElement("span");
    m.className = "m";
    m.textContent = evalShort(r.model);
    const s = document.createElement("span");
    s.className = "s";
    s.textContent = r.ts.slice(0, 4) + "." + r.ts.slice(4, 6) + "." + r.ts.slice(6, 8) + " " +
      r.ts.slice(9, 11) + ":" + r.ts.slice(11, 13) + " · " + r.passed + "/" + r.total +
      (r.avg_tps ? " · " + r.avg_tps + " t/s" : "") + (r.partial ? " · частично" : "");
    row.appendChild(m); row.appendChild(s);
    box.appendChild(row);
  }
}

$("nav-eval").addEventListener("click", evalOpen);
$("eval-close").addEventListener("click", evalClose);
$("eval-start").addEventListener("click", evalStart);
$("eval-cancel").addEventListener("click", evalCancel);
$("eval-hist-refresh").addEventListener("click", evalHistory);
