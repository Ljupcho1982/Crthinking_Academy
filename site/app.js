{
const M = (window.ACADEMY || []).slice().sort((a, b) => a.n - b.n);
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const strip = s => String(s).replace(/<[^>]+>/g, "");
const shuffle = a => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const MOD_PASS = q => Math.ceil(q * 0.8);
const FINAL_PER = 4, FINAL_PASS = 48;
const LEVELS = ["Основи", "Јадро", "Специјализација", "Систем и истражување"];
const TABS = [["les","Лекции"],["code","Код"],["ex","Вежби"],["proj","Проект"],["src","Извори"],["exam","Испит"]];
const KEY = "crt-academy-v1";
const IN_CLAUDE = !!self.claude;
// GitHub репо со папката notebooks/ (на пр. "korisnik/crt-akademija"). Празно: Colab и Kaggle се отвораат со прикачување на симнатата тетратка.
const NB_REPO = "Ljupcho1982/Crthinking_Academy", NB_DIR = "site/notebooks";
const HW = {1:"cpu",2:"cpu",3:"gpu",4:"gpu",5:"cpu",6:"gpu",7:"cpu",8:"gpu",9:"gpu",10:"gpu",11:"cpu",12:"cpu",13:"2gpu",14:"gpu",15:"cpu"};
const HWT = {cpu: "Работи и без GPU.", gpu: "Вклучи GPU: во Colab T4, во Kaggle T4 x2 или P100.", "2gpu": "Бара 2 GPU: Kaggle со T4 x2. Во Colab смени во --nproc_per_node 1."};

// ---------- состојба на напредокот ----------
let P = {v: 1, les: {}, ex: {}, proj: {}, pc: {}, exam: {}, final: null, hpw: 8, start: "04.01.2027", name: ""};
try { const s = JSON.parse(localStorage.getItem(KEY) || "null"); if (s && s.v === 1) P = {...P, ...s}; } catch (e) {}
let dbDoc = null, dbReady = false, writing = false, pending = false, saveT = 0;

function saveLocal() { try { localStorage.setItem(KEY, JSON.stringify(P)); } catch (e) {} }
function save() {
  saveLocal();
  if (!dbDoc || !dbReady) return;
  clearTimeout(saveT);
  saveT = setTimeout(flush, 700);
}
async function flush() {
  if (writing) { pending = true; return; }
  writing = true;
  try { await dbDoc.set(JSON.parse(JSON.stringify(P))); setChip("Зачувано во твојата сметка", "ok"); }
  catch (e) { setChip("Само на овој уред", ""); }
  writing = false;
  if (pending) { pending = false; flush(); }
}
function setChip(t, cls) { const c = $("saveChip"); c.textContent = t; c.className = "chip" + (cls ? " " + cls : ""); }

function merge(a, b) { // ги спојува двата записа, го задржува подоброто
  const o = {...a};
  for (const k of ["les", "ex", "proj", "pc"]) o[k] = {...(a[k] || {}), ...(b[k] || {})};
  o.exam = {...(a.exam || {})};
  for (const [k, v] of Object.entries(b.exam || {})) o.exam[k] = Math.max(v, o.exam[k] ?? -1);
  const fa = a.final, fb = b.final;
  o.final = !fa ? fb || null : !fb ? fa : (fb.best > fa.best ? fb : fa);
  for (const k of ["hpw", "start", "name"]) if (b[k] !== undefined && b[k] !== "") o[k] = b[k];
  o.v = 1;
  return o;
}

(async () => {
  try {
    const [db, user] = await Promise.all([self.claude?.use?.("db"), self.claude?.use?.("user")]);
    if (!db || !user) return;
    const id = await user.id();
    if (!id) return;
    dbDoc = db.doc("data/users/" + id + "/progress");
    const timer = setTimeout(() => setChip("Само на овој уред", ""), 10000);
    const snap = await dbDoc.get();
    clearTimeout(timer);
    if (snap.exists) P = merge(P, snap.data());
    dbReady = true;
    saveLocal();
    setChip("Зачувано во твојата сметка", "ok");
    route();
  } catch (e) { setChip("Само на овој уред", ""); }
})();

// ---------- пресметки ----------
const modState = m => {
  const best = P.exam[m.n], passed = best !== undefined && best >= MOD_PASS(m.q.length);
  const les = m.lessons.filter((_, i) => P.les[m.n + "-" + i]).length;
  const ex = m.ex.filter((_, i) => P.ex[m.n + "-" + i]).length;
  const proj = !!P.proj[m.n];
  const parts = m.lessons.length + m.ex.length + 2;
  const done = les + ex + (proj ? 1 : 0) + (passed ? 1 : 0);
  return {best, passed, les, ex, proj, frac: done / parts, complete: passed && proj};
};
const totalHours = M.reduce((s, m) => s + m.hours, 0);

function parseDate(s) {
  const m = /^(\d{1,2})\.(\d{1,2})\.(\d{4})$/.exec(String(s).trim());
  if (!m) return null;
  const d = new Date(+m[3], +m[2] - 1, +m[1]);
  return isNaN(d) ? null : d;
}
const MON = ["јан","фев","мар","апр","мај","јун","јул","авг","сеп","окт","ное","дек"];
const fmt = d => `${d.getDate()} ${MON[d.getMonth()]}`;
const fmtL = d => `${d.getDate()} ${MON[d.getMonth()]} ${d.getFullYear()}`;
function schedule() {
  const hpw = +P.hpw || 8, start = parseDate(P.start) || new Date(2027, 0, 4);
  let cum = 0;
  const weeks = totalHours / hpw;
  return {hpw, start, weeks, rows: M.map(m => {
    const a = cum / hpw, b = (cum + m.hours) / hpw; cum += m.hours;
    const d0 = new Date(start); d0.setDate(d0.getDate() + Math.floor(a * 7));
    const d1 = new Date(start); d1.setDate(d1.getDate() + Math.ceil(b * 7) - 1);
    return {m, a, b, d0, d1};
  })};
}

// ---------- почетна ----------
function renderHome() {
  const st = M.map(modState);
  const doneN = st.filter(s => s.complete).length;
  const progress = st.reduce((s, x) => s + x.frac, 0) / M.length;
  $("ticks").innerHTML = M.map((m, i) => `<i class="major ${st[i].complete ? "pass" : st[i].frac > 0 ? "on" : ""}"></i>` + (i < M.length - 1 ? "<i></i><i></i>" : "")).join("");
  $("ptr").style.left = `${progress * 100}%`;
  $("readout").textContent = `${Math.round(progress * 100)}% од академијата · ${doneN} од ${M.length} модули завршени`;
  const qn = M.reduce((s, m) => s + m.q.length, 0);
  $("facts").innerHTML = [[M.length, "модули во 4 нивоа"], [totalHours, "часа работа, околу"], [M.length, "проекти за портфолио"], [qn, "испитни прашања"]]
    .map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join("");

  const nxt = M.find((m, i) => !st[i].complete) || M[M.length - 1];
  const ns = modState(nxt);
  const sc = schedule().rows.find(r => r.m === nxt);
  $("next").innerHTML = `<span class="k">${doneN === M.length ? "Сите модули се завршени" : progress > 0 ? "Продолжи каде што застана" : "Почни тука"}</span>
    <b>Модул ${nxt.n}: ${esc(nxt.title)}</b><p>${esc(nxt.goal)}</p>
    <p class="k">${ns.les} од ${nxt.lessons.length} лекции · ${ns.ex} од ${nxt.ex.length} вежби · ${ns.passed ? "испитот положен" : "испитот не е положен"} · по распоред ${fmt(sc.d0)} до ${fmt(sc.d1)}</p>
    <button class="btn" data-go="${nxt.n}">Отвори го модулот</button>`;

  $("levels").innerHTML = LEVELS.map(L => {
    const ms = M.filter(m => m.lvl === L);
    const h = ms.reduce((s, m) => s + m.hours, 0);
    return `<p class="sect">${esc(L)} · модули ${ms[0].n} до ${ms[ms.length - 1].n} · околу ${h} часа</p><ul class="grp">` + ms.map(m => {
      const s = modState(m);
      const chip = s.complete ? `<span class="chip ok">Завршен</span>` : s.passed ? `<span class="chip acc">Испит положен</span>` : s.best !== undefined ? `<span class="chip">Испит ${s.best}/${m.q.length}</span>` : `<span class="chip">${m.hours} ч</span>`;
      return `<li><button class="row${s.complete ? " done" : ""}" data-go="${m.n}"><span class="num">${m.n}</span><span><span class="nm">${esc(m.title)}</span><span class="sub">${esc(m.proj.t)}</span><span class="mini"><i style="width:${s.frac * 100}%"></i></span></span><span class="end">${chip} <span class="chev" aria-hidden="true">›</span></span></button></li>`;
    }).join("") + `</ul>`;
  }).join("");

  const f = P.final;
  $("finalBest").textContent = f ? `Најдобро досега: ${f.best} од 60${f.best >= FINAL_PASS ? ", положено " + f.date : ""}.` : "Уште не е полаган.";
  renderPlan();
}

function renderPlan() {
  $("hpw").value = String(P.hpw);
  if (document.activeElement !== $("startD")) $("startD").value = P.start;
  const s = schedule();
  const end = s.rows[s.rows.length - 1].d1;
  $("planSum").textContent = `Со ${s.hpw} часа неделно: околу ${Math.ceil(s.weeks)} недели, од ${fmtL(s.start)} до ${fmtL(end)}.`;
  const today = new Date();
  $("plan").innerHTML = s.rows.map(r => {
    const st = modState(r.m);
    const cls = st.complete ? "ok" : (today >= r.d0 && today <= r.d1 ? "now" : "");
    return `<div class="prow"><span>${r.m.n}. ${esc(r.m.title)}</span><span class="lane" title="${fmt(r.d0)} до ${fmt(r.d1)}"><i class="${cls}" style="left:${r.a / s.weeks * 100}%;width:${Math.max(1.5, (r.b - r.a) / s.weeks * 100)}%"></i></span></div>`;
  }).join("") + `<div class="prow"><span></span><span class="scalelab"><span>${fmt(s.start)}</span><span>${fmt(end)}</span></span></div>`;
}


// ---------- од планот ----------
const PL = window.PLAN || null;
const phaseIdx = n => PL ? PL.sections.findIndex(s => s.t.startsWith("Фаза " + n + ":")) : -1;
const guideIdx = n => PL ? PL.guides.findIndex(g => g.t.startsWith("Проект " + n + ":")) : -1;
const modPhases = mn => PL ? Object.entries(PL.map.phase).filter(([, ms]) => ms.includes(mn)).map(([f]) => +f) : [];
const modProj = mn => PL ? Object.entries(PL.map.proj).filter(([, m]) => m === mn).map(([p]) => +p) : [];
const primary = f => PL.map.phase[f][0];
function withChecks(html) {
  return html.replace(/data-pc="([^"]+)"/g, (m, id) => `data-pc="${id}"${P.pc[id] ? " checked" : ""}`);
}
let planTab = "plan", planScroll = null;
function renderPlan2() {
  if (!PL) { $("planBody").textContent = "Планот не се вчита. Освежи ја страницата."; return; }
  $("topT").textContent = "Од планот";
  const modBtn = n => { const m = M.find(x => x.n === n); return `<button data-go="${n}">Модул ${n}: ${esc(m.title)}</button>`; };
  $("mapTable").innerHTML = `<tr><th>Од планот</th><th>Кога во планот</th><th>Во академијата</th></tr>` +
    Object.keys(PL.map.phase).map(f => {
      const sec = PL.sections[phaseIdx(f)], wk = (sec.t.match(/\(([^)]+)\)/) || [, ""])[1];
      const pj = PL.guides[guideIdx(f)];
      return `<tr class="maprow"><td><button data-plan="faza-${f}">${esc(sec.t.replace(/ \([^)]+\)$/, ""))}</button><br><button data-plan="proekt-${f}">${esc(pj.t)}</button></td><td>${esc(wk)}</td><td>${PL.map.phase[f].map(modBtn).join("<br>")}<br><span class="small">проектот: модул ${PL.map.proj[f]}</span></td></tr>`;
    }).join("") +
    `<tr class="maprow"><td><button data-plan="pregled">Преглед и „Каде ќе тренираш“</button></td><td>целиот план</td><td>${modBtn(13)}<br><span class="small">и распоредот на почетната</span></td></tr>` +
    `<tr class="maprow"><td><button data-plan="portfolio">Портфолио: вештини и проекти</button></td><td>недели 13–14</td><td>${modBtn(15)}</td></tr>`;
  $("ptab-plan").setAttribute("aria-selected", planTab === "plan");
  $("ptab-guides").setAttribute("aria-selected", planTab === "guides");
  const where = mods => `<div class="jump">${mods.map(n => `<button data-go="${n}">Во академијата: модул ${n}</button>`).join("")}</div>`;
  if (planTab === "plan") {
    $("planBody").innerHTML = PL.sections.map(sec => {
      const f = (sec.t.match(/^Фаза (\d+):/) || [])[1];
      const id = f !== undefined ? "faza-" + f : sec.t.startsWith("Преглед") ? "pregled" : sec.t.startsWith("Портфолио") ? "portfolio" : "";
      const mods = f !== undefined ? PL.map.phase[f] : sec.t.startsWith("Портфолио") ? [15] : [];
      return `<div class="psec" id="${id}"><h2>${esc(sec.t)}</h2>${mods.length ? where(mods) : ""}${withChecks(sec.h)}</div>`;
    }).join("") + `<p class="small">${esc(PL.title)} · ${esc(PL.date)}. Текстот е пренесен без промени.</p>`;
  } else {
    $("planBody").innerHTML = PL.guides.map((g, i) => {
      const p = (g.t.match(/^Проект (\d+):/) || [])[1];
      return `<div class="psec" id="${p !== undefined ? "proekt-" + p : "vodichi"}"><h2>${esc(g.t)}</h2>${p !== undefined ? where([PL.map.proj[p]]) : ""}${g.h}</div>`;
    }).join("");
  }
  if (planScroll) { const el = document.getElementById(planScroll); planScroll = null; if (el) setTimeout(() => el.scrollIntoView({block: "start"}), 0); }
}
function openPlan(anchor) {
  planTab = /^proekt-|^vodichi$/.test(anchor || "") ? "guides" : "plan";
  planScroll = anchor || null;
  go("plan", undefined, anchor || "od-planot");
}

// ---------- модул ----------
let S = {view: "home", mod: 1, tab: "les", quiz: null, scroll: 0};
const codeCache = {};

function renderMod() {
  const m = M.find(x => x.n === S.mod) || M[0];
  $("topT").textContent = `Модул ${m.n}: ${m.title}`;
  $("mLvl").textContent = `${m.lvl} · модул ${m.n} од ${M.length} · околу ${m.hours} часа`;
  $("mTitle").textContent = m.title;
  $("mGoal").textContent = m.goal;
  $("mWas").textContent = "Од планот: " + m.was;
  const fs = modPhases(m.n), ps = modProj(m.n);
  $("mJump").innerHTML = PL ? fs.map(f => `<button data-plan="faza-${f}">Фаза ${f} од планот</button>`).join("") + ps.map(p => `<button data-plan="proekt-${p}">Водич: проект ${p}</button>`).join("") + (m.n === 15 ? `<button data-plan="portfolio">Портфолио: вештини и проекти</button>` : "") + (m.n === 13 ? `<button data-plan="pregled">Каде ќе тренираш</button>` : "") : "";
  $("seg").innerHTML = TABS.map(([k, t]) => `<button role="tab" id="tab-${k}" aria-selected="${S.tab === k}" data-tab="${k}">${t}</button>`).join("");
  $("prevMod").disabled = m.n === M[0].n;
  $("nextMod").disabled = m.n === M[M.length - 1].n;
  const b = $("mBody");
  const s = modState(m);
  if (S.tab === "les") {
    b.innerHTML = m.lessons.map((l, i) => `<div class="lesson"><h3>${i + 1}. ${esc(l.t)}</h3>${l.h}
      <label class="chk"><input type="checkbox" data-les="${m.n}-${i}" ${P.les[m.n + "-" + i] ? "checked" : ""}><span>Прочитано и разбрано</span></label></div>`).join("") +
      fs.filter(f => primary(f) === m.n).map(f => { const sec = PL.sections[phaseIdx(f)]; return `<details class="old"><summary>Од планот, целосно: ${esc(sec.t)}</summary><div class="planbody">${withChecks(sec.h)}</div></details>`; }).join("") +
      (m.n === 15 && PL ? `<details class="old"><summary>Од планот, целосно: ${esc(PL.sections[PL.sections.length - 1].t)}</summary><div class="planbody">${withChecks(PL.sections[PL.sections.length - 1].h)}</div></details>` : "") +
      (m.n === 13 && PL ? `<details class="old"><summary>Од планот, целосно: Преглед и „Каде ќе тренираш“</summary><div class="planbody">${withChecks(PL.sections[0].h)}</div></details>` : "") +
      (m.vid.length ? `<div class="lesson"><h3>Видеа</h3><ul class="src">${m.vid.map(v => `<li><a href="${esc(v[1])}" target="_blank" rel="noopener">${esc(v[0])}</a></li>`).join("")}</ul></div>` : "");
  } else if (S.tab === "code") {
    const nb = m.code.file.replace(/\.py$/, ".ipynb"), gh = NB_REPO ? `https://github.com/${NB_REPO}/blob/main/${NB_DIR}/${nb}` : "";
    b.innerHTML = `<div class="runbox"><h3>Пушти го</h3><p class="small">${HWT[HW[m.n]]} ${NB_REPO ? "Тетратката се отвора директно од GitHub. Ако не се отвори, симни ја и прикачи ја: во Colab <b>File → Upload notebook</b>, во Kaggle <b>File → Import Notebook</b>." : "Прво симни ја тетратката, па во Colab избери <b>File → Upload notebook</b>, а во Kaggle <b>File → Import Notebook</b>."}</p>
      <div class="tools"><a class="btn" target="_blank" rel="noopener" href="${NB_REPO ? "https://colab.research.google.com/github/" + NB_REPO + "/blob/main/" + NB_DIR + "/" + nb : "https://colab.research.google.com/"}">Отвори во Colab</a><a class="btn sec" target="_blank" rel="noopener" href="${NB_REPO ? "https://www.kaggle.com/kernels/welcome?src=" + gh : "https://www.kaggle.com/code"}">Отвори во Kaggle</a><button class="btn sec" id="dlNb" hidden>Симни .ipynb</button><button class="btn sec" id="toRun">Свој GPU</button></div></div>
      <h3>${esc(m.code.t)}</h3><p class="small">Фајл <code>${esc(m.code.file)}</code>. Упатството за пуштање е на врвот на фајлот. Тетратката го содржи истиот код и командите.</p>
      <div class="tools"><button class="btn sec" id="copyCode">Копирај</button><button class="btn sec" id="dlCode" hidden>Симни .py</button><span class="small" id="codeNote" aria-live="polite"></span></div>
      <pre><code id="codeBox">Се вчитува...</code></pre>`;
    loadCode(m.code.file);
  } else if (S.tab === "ex") {
    b.innerHTML = `<h3>Вежби</h3><p class="small">Од основно до експертско. Последната вежба е на ниво на прашање за интервју во лабораторија.</p>` +
      m.ex.map(([lv, t], i) => `<label class="chk"><input type="checkbox" data-ex="${m.n}-${i}" ${P.ex[m.n + "-" + i] ? "checked" : ""}><span><span class="lvl">${esc(lv)}</span>${t}</span></label>`).join("");
  } else if (S.tab === "proj") {
    b.innerHTML = `<h3>${esc(m.proj.t)}</h3><p>${esc(m.proj.goal)}</p><ol class="steps">${m.proj.steps.map(x => `<li>${esc(x)}</li>`).join("")}</ol>
      <p><b>Предаваш.</b> ${esc(m.proj.deliver)}</p><p><b>Провери се.</b> ${esc(m.proj.check)}</p>
      <label class="chk"><input type="checkbox" data-proj="${m.n}" ${P.proj[m.n] ? "checked" : ""}><span>Проектот е завршен и е на GitHub</span></label>` +
      ps.map(p => { const g = PL.guides[guideIdx(p)]; return `<details class="old" open><summary>Водич од планот, целосно: ${esc(g.t)}</summary><div class="planbody">${g.h}</div></details>`; }).join("");
  } else if (S.tab === "src") {
    b.innerHTML = `<h3>Извори</h3><p class="small">Сите бесплатни. Проверени на 29 декември 2026.</p><ul class="src">${m.read.map(r => `<li><a href="${esc(r[1])}" target="_blank" rel="noopener">${esc(r[0])}</a><span class="d">${esc(r[2])}</span></li>`).join("")}</ul>`;
  } else {
    const need = MOD_PASS(m.q.length);
    b.innerHTML = `<h3>Испит за модул ${m.n}</h3><p>${m.q.length} прашања со објаснување по секој одговор. За да го положиш ти требаат ${need} точни. Модулот е завршен кога испитот е положен и проектот е означен.</p>
      <p class="small">${s.best === undefined ? "Уште не е полаган." : `Најдобро досега: ${s.best} од ${m.q.length}${s.passed ? ", положено." : "."}`}</p>
      <button class="btn acc" id="startExam">${s.best === undefined ? "Почни го испитот" : "Полагај повторно"}</button>`;
  }
}

async function loadCode(file) {
  const box = $("codeBox");
  try {
    if (!codeCache[file]) {
      const r = await fetch("code/" + file);
      if (!r.ok) throw new Error(r.status);
      codeCache[file] = await r.text();
    }
    if ($("codeBox") === box) box.textContent = codeCache[file];
  } catch (e) { box.textContent = "Кодот не се вчита. Освежи ја страницата."; }
  if (await canSave()) { for (const id of ["dlCode", "dlNb"]) if ($(id)) $(id).hidden = false; }
}

let dlNs;
async function saveFile(filename, blob) {
  const d = await downloads();
  if (d) return d.save({filename, data: blob});
  if (IN_CLAUDE) throw new Error("unavailable");
  const u = URL.createObjectURL(blob), a = document.createElement("a");
  a.href = u; a.download = filename; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(u), 4000);
}
const canSave = async () => !!(await downloads()) || !IN_CLAUDE;
const downloads = async () => { if (dlNs === undefined) { try { dlNs = await self.claude?.use?.("downloads") || null; } catch (e) { dlNs = null; } } return dlNs; };

// ---------- квиз (модул и завршен) ----------
function startQuiz(kind) {
  let items;
  if (kind === "final") {
    items = M.flatMap(m => shuffle(m.q.map((_, i) => ({m: m.n, i}))).slice(0, FINAL_PER));
  } else {
    const m = M.find(x => x.n === S.mod);
    items = shuffle(m.q.map((_, i) => ({m: m.n, i})));
  }
  S.quiz = {kind, items: items.map(it => ({...it, o: shuffle([0, 1, 2, 3])})), ans: items.map(() => -1), i: 0, date: "", id: ""};
  go(kind === "final" ? "final-quiz" : "quiz");
}
const Q = it => M.find(m => m.n === it.m).q[it.i];
const optText = (q, o) => o === 0 ? q[1] : q[2][o - 1];

function renderQuiz() {
  const z = S.quiz, it = z.items[z.i], q = Q(it), a = z.ans[z.i];
  const practice = z.kind !== "final", lock = practice && a > -1;
  const m = M.find(x => x.n === it.m);
  $("topT").textContent = z.kind === "final" ? "Завршен испит" : `Испит · модул ${m.n}`;
  $("qPhase").textContent = `Модул ${m.n}: ${m.title}`;
  $("qText").innerHTML = q[0];
  $("opts").innerHTML = it.o.map((o, j) => {
    let cls = "opt", tag = "", mark = "";
    if (lock) { if (o === 0) { cls += " ok"; tag = `<span class="tag">Точен одговор</span>`; mark = "✓"; } else if (o === a) { cls += " bad"; tag = `<span class="tag">Твој одговор</span>`; mark = "✗"; } }
    return `<button type="button" class="${cls}" role="radio" aria-checked="${a === o}" ${lock ? "disabled" : ""} tabindex="${(a === o || (a < 0 && j === 0)) ? 0 : -1}" data-o="${o}"><span class="dot" aria-hidden="true">${mark}</span><span>${optText(q, o)}${tag}</span></button>`;
  }).join("");
  const fb = $("fb");
  if (lock) { const ok = a === 0; fb.hidden = false; fb.className = "fb " + (ok ? "ok" : "bad"); fb.innerHTML = `<b>${ok ? "Точно." : "Неточно."}</b><p>${q[3]}</p>`; }
  else { fb.hidden = true; fb.innerHTML = ""; }
  $("qHint").textContent = "";
  $("qCount").textContent = `Прашање ${z.i + 1} од ${z.items.length} · одговорени ${z.ans.filter(x => x > -1).length}`;
  const last = z.i === z.items.length - 1;
  $("qNext").textContent = last ? (practice ? "Види резултат" : "Заврши") : "Следно";
  $("qNext").disabled = practice && !lock;
}

function finishQuiz() {
  const z = S.quiz;
  const sc = z.items.reduce((s, it, i) => s + (z.ans[i] === 0 ? 1 : 0), 0);
  z.score = sc;
  const d = new Date();
  z.date = `${String(d.getDate()).padStart(2, "0")}.${String(d.getMonth() + 1).padStart(2, "0")}.${d.getFullYear()}`;
  if (z.kind === "final") {
    z.id = "CRT-ACAD-" + Math.random().toString(36).slice(2, 8).toUpperCase();
    if (!P.final || sc > P.final.best) P.final = {best: sc, date: z.date, id: z.id};
  } else {
    const n = z.items[0].m;
    if (P.exam[n] === undefined || sc > P.exam[n]) P.exam[n] = sc;
  }
  save();
  go(z.kind === "final" ? "final-result" : "result");
}

let certBlob = null;
function renderRes() {
  const z = S.quiz, n = z.items.length, sc = z.score;
  const fin = z.kind === "final", need = fin ? FINAL_PASS : MOD_PASS(n), pass = sc >= need, pct = Math.round(sc / n * 100);
  const m = M.find(x => x.n === z.items[0].m);
  $("topT").textContent = fin ? "Резултат од завршниот испит" : `Резултат · модул ${m.n}`;
  $("rPhase").textContent = fin ? `Завршен испит · ${z.date}` : `Модул ${m.n}: ${m.title}`;
  $("rScore").textContent = `${sc}/${n}`;
  $("rBadge").textContent = (pass ? "Положено" : "Не е положено") + ` · ${pct}%`;
  $("rBadge").className = "badge " + (pass ? "pass" : "fail");
  $("rMsg").textContent = fin
    ? (pass ? "Ја совлада академијата. Сертификатот е подолу." : `Ти требаат ${need} точни. Повтори ги модулите означени со портокалово и пробај повторно.`)
    : (pass ? (P.proj[m.n] ? "Модулот е завршен." : "Испитот е положен. Модулот е завршен кога ќе го означиш и проектот.") : `Ти требаат ${need} точни. Повтори ги лекциите и пробај повторно.`);
  if (fin) {
    $("rBars").innerHTML = M.map(mm => {
      const its = z.items.map((it, i) => [it, i]).filter(([it]) => it.m === mm.n);
      const c = its.filter(([, i]) => z.ans[i] === 0).length, t = its.length;
      return `<div class="bar"><span>${mm.n}. ${esc(mm.title)}</span><span class="track"><i class="${c / t < .75 ? "low" : ""}" style="width:${c / t * 100}%"></i></span><span class="n">${c}/${t}</span></div>`;
    }).join("");
  } else $("rBars").innerHTML = "";
  const wrong = z.items.map((it, i) => [it, i]).filter(([, i]) => z.ans[i] !== 0);
  $("review").innerHTML = fin ? (wrong.length ? `<h2>Грешки за повторување</h2>` + wrong.map(([it, i]) => { const q = Q(it); return `<details><summary>Модул ${it.m}: ${esc(strip(q[0]))}</summary><ul class="rv"><li class="you">Твој одговор: ${z.ans[i] < 0 ? "без одговор" : optText(q, z.ans[i])}</li><li class="right">Точно: ${q[1]}</li></ul><p class="small" style="margin-top:6px">${q[3]}</p></details>`; }).join("") : `<p class="small">Нема грешки.</p>`) : "";
  $("certBox").hidden = !(fin && pass);
  certBlob = null;
  if (fin && pass) {
    (document.fonts ? document.fonts.ready : Promise.resolve()).then(() => { drawCert(sc, n, pct); $("cert").toBlob(b => { certBlob = b; }, "image/png"); });
    canSave().then(ok => { $("dl").hidden = !ok; if (ok) $("dlNote").textContent = "Сертификатот се симнува како PNG слика."; });
  }
}

function drawCert(sc, n, pct) {
  const c = $("cert"), x = c.getContext?.("2d"); if (!x) return;
  const W = c.width, H = c.height, F = "-apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif";
  x.fillStyle = "#e9eaec"; x.fillRect(0, 0, W, H);
  x.fillStyle = "#ffffff"; x.fillRect(60, 60, W - 120, H - 120);
  x.strokeStyle = "#111"; x.lineWidth = 3; x.strokeRect(60, 60, W - 120, H - 120);
  const y0 = H - 250, xa = 160, xb = W - 160;
  x.lineWidth = 3; x.beginPath(); x.moveTo(xa, y0); x.lineTo(xb, y0); x.stroke();
  for (let i = 0; i < n; i++) { const tx = xa + (xb - xa) * i / (n - 1); x.fillStyle = i < sc ? "#111" : "#c9ccd1"; const h = i % 4 === 0 ? 26 : 14; x.fillRect(tx - 1.5, y0 - h, 3, h); }
  const px = xa + (xb - xa) * (sc - 1) / (n - 1);
  x.fillStyle = "#ff4f00"; x.beginPath(); x.moveTo(px - 14, y0 - 70); x.lineTo(px + 14, y0 - 70); x.lineTo(px, y0 - 46); x.closePath(); x.fill(); x.fillRect(px - 2, y0 - 46, 4, 46);
  x.textAlign = "left"; x.fillStyle = "#111"; x.font = `600 34px ${F}`; x.fillText("CRThinking AI академија", 160, 190);
  x.fillStyle = "#555a61"; x.font = `400 26px ${F}`; x.fillText("Потврда за самопроверка на знаење", 160, 236);
  x.font = `400 28px ${F}`; x.fillText("Се потврдува дека", 160, 350);
  const name = P.name || "";
  x.fillStyle = "#111"; let fs = 84; x.font = `600 ${fs}px ${F}`; while (x.measureText(name).width > W - 320 && fs > 40) { fs -= 4; x.font = `600 ${fs}px ${F}`; }
  x.fillText(name, 160, 450);
  x.font = `400 32px ${F}`;
  x.fillText("го положи завршниот испит на академијата за големи јазични модели", 160, 530);
  x.fillText(`со резултат ${sc} од ${n} точни одговори (${pct}%).`, 160, 580);
  x.fillStyle = "#555a61"; x.font = `400 23px ${F}`;
  x.fillText("15 модули: Python, математика, PyTorch, тренинг, токенизација, трансформери, отворени модели,", 160, 650);
  x.fillText("post-training, LoRA и варијанти, квантизација и QLoRA, податоци, евалуација, дистрибуиран тренинг,", 160, 684);
  x.fillText("инференција и research engineering.", 160, 718);
  x.fillStyle = "#111"; x.font = `600 26px ${F}`; x.fillText("Датум: " + S.quiz.date, 160, H - 150);
  x.textAlign = "right"; x.fillText("Број: " + S.quiz.id, W - 160, H - 150);
  x.fillStyle = "#555a61"; x.font = `400 20px ${F}`; x.textAlign = "center";
  x.fillText("Самопроверка од личен план за учење. Не е акредитиран сертификат.", W / 2, H - 98);
}

// ---------- навигација ----------
const VIEWS = {home: "vHome", plan: "vPlan", run: "vRun", mod: "vMod", quiz: "vQuiz", "final-quiz": "vQuiz", result: "vRes", "final-result": "vRes", final: "vFinal"};
function show(v) {
  S.view = v;
  for (const [k, id] of Object.entries(VIEWS)) $(id).hidden = VIEWS[v] !== id;
  $("top").hidden = v === "home";
  if (v === "home") renderHome();
  else if (v === "mod") renderMod();
  else if (v === "plan") renderPlan2();
  else if (v === "run") $("topT").textContent = "Пушти го кодот";
  else if (v === "quiz" || v === "final-quiz") renderQuiz();
  else if (v === "result" || v === "final-result") renderRes();
  else if (v === "final") { $("topT").textContent = "Завршен испит"; $("name").value = P.name || ""; }
  snap();
}
let skipHash = false;
function go(v, mod, hash) {
  if (mod !== undefined) S.mod = mod;
  const h = hash || (v === "mod" ? "modul-" + S.mod : v === "final" ? "zavrshen-ispit" : v === "run" ? "pusti" : v === "home" ? "" : null);
  if (h !== null && location.hash.slice(1) !== h) { skipHash = true; location.hash = h; }
  show(v);
  if (!(v === "plan" && hash && hash !== "od-planot")) window.scrollTo({top: 0});
}
function route() {
  const h = location.hash.slice(1);
  const mm = /^modul-(\d+)$/.exec(h);
  if (S.quiz && ["quiz", "final-quiz", "result", "final-result"].includes(S.view)) { show(S.view); return; }
  if (mm && M.some(m => m.n === +mm[1])) { S.mod = +mm[1]; show("mod"); }
  else if (h === "zavrshen-ispit") show("final");
  else if (h === "pusti") show("run");
  else if (/^(od-planot|faza-\d|proekt-\d|vodichi|pregled|portfolio)$/.test(h)) { planTab = /^proekt-|^vodichi$/.test(h) ? "guides" : "plan"; planScroll = h === "od-planot" ? null : h; show("plan"); }
  else show("home");
}
addEventListener("hashchange", () => { if (skipHash) { skipHash = false; return; } S.quiz = null; route(); });

document.addEventListener("click", e => {
  const g = e.target.closest("[data-go]");
  if (g) { S.tab = "les"; go("mod", +g.dataset.go); return; }
  const pl = e.target.closest("[data-plan]");
  if (pl) { e.preventDefault(); openPlan(pl.dataset.plan); return; }
  const a = e.target.closest('a[href^="#"]');
  if (a && a.getAttribute("href") === "#vodichi") { e.preventDefault(); openPlan("vodichi"); return; }
  const pt = e.target.closest("[data-ptab]");
  if (pt) { planTab = pt.dataset.ptab; renderPlan2(); $("ptab-" + planTab).focus(); window.scrollTo({top: 0}); return; }
  const t = e.target.closest("[data-tab]");
  if (t) { S.tab = t.dataset.tab; renderMod(); snap(); $("tab-" + S.tab)?.focus(); return; }
  const o = e.target.closest(".opt");
  if (o && !o.disabled) { S.quiz.ans[S.quiz.i] = +o.dataset.o; renderQuiz(); if (S.quiz.kind !== "final") $("qNext").focus(); else $("opts").querySelector("[aria-checked=true]")?.focus(); snap(); return; }
  if (e.target.id === "startExam") startQuiz("mod");
  if (e.target.id === "copyCode") {
    const txt = codeCache[M.find(m => m.n === S.mod).code.file];
    if (!txt) return;
    navigator.clipboard.writeText(txt).then(() => { $("codeNote").textContent = "Копирано."; }, () => { $("codeNote").textContent = "Копирањето не е дозволено овде. Означи го кодот рачно."; });
  }
  if (e.target.id === "toRun") { go("run"); return; }
  if (e.target.id === "toRunHome") { go("run"); return; }
  if (e.target.id === "exportP") { saveFile("crt-akademija-napredok.json", new Blob([JSON.stringify(P, null, 1)], {type: "application/json"})).then(() => { $("ioNote").textContent = "Напредокот е симнат."; }, () => { $("ioNote").textContent = "Симнувањето не е достапно овде."; }); return; }
  if (e.target.id === "importP") { $("importF").click(); return; }
  if (e.target.id === "dlNb") {
    const m = M.find(x => x.n === S.mod), nb = m.code.file.replace(/\.py$/, ".ipynb");
    fetch("notebooks/" + nb).then(r => { if (!r.ok) throw 0; return r.blob(); }).then(bl => saveFile(nb, new Blob([bl], {type: "application/x-ipynb+json"})))
      .then(() => { $("codeNote").textContent = "Тетратката е симната."; }, () => { $("codeNote").textContent = "Симнувањето е откажано или не е достапно овде."; });
  }
  if (e.target.id === "dlCode") {
    const m = M.find(x => x.n === S.mod);
    saveFile(m.code.file, new Blob([codeCache[m.code.file] || ""], {type: "text/x-python"}))
      .then(() => { $("codeNote").textContent = "Фајлот е симнат."; }, () => { $("codeNote").textContent = "Симнувањето е откажано или не е достапно овде."; });
  }
});
document.addEventListener("change", e => {
  const el = e.target;
  if (el.dataset.les) { P.les[el.dataset.les] = el.checked; save(); }
  else if (el.dataset.ex) { P.ex[el.dataset.ex] = el.checked; save(); }
  else if (el.dataset.pc) { P.pc[el.dataset.pc] = el.checked; save(); }
  else if (el.dataset.proj) { P.proj[el.dataset.proj] = el.checked; save(); }
  else if (el.id === "hpw") { P.hpw = +el.value; save(); renderPlan(); }
});
$("importF").addEventListener("change", e => {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  (f.text ? f.text() : new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsText(f); })).then(t => { const o = JSON.parse(t); if (!o || o.v !== 1) throw 0; P = merge(P, o); save(); route(); $("ioNote").textContent = "Напредокот е споен со овој уред."; })
    .catch(() => { $("ioNote").textContent = "Фајлот не е напредок од академијата."; }).finally(() => { e.target.value = ""; });
});
$("startD").addEventListener("input", e => { if (parseDate(e.target.value)) { P.start = e.target.value.trim(); save(); renderPlan(); } });
$("opts").addEventListener("keydown", e => {
  const bs = [...$("opts").children]; const j = bs.indexOf(document.activeElement); if (j < 0) return;
  if (["ArrowDown", "ArrowRight", "ArrowUp", "ArrowLeft"].includes(e.key)) { e.preventDefault(); const d = /Down|Right/.test(e.key) ? 1 : -1; bs[(j + d + bs.length) % bs.length].focus(); }
});
$("seg").addEventListener("keydown", e => {
  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const k = TABS.findIndex(t => t[0] === S.tab), d = e.key === "ArrowRight" ? 1 : -1;
  S.tab = TABS[(k + d + TABS.length) % TABS.length][0]; renderMod(); $("tab-" + S.tab).focus(); snap();
});
$("qNext").onclick = () => {
  const z = S.quiz;
  if (z.ans[z.i] < 0) { $("qHint").textContent = "Избери одговор."; return; }
  if (z.i < z.items.length - 1) { z.i++; renderQuiz(); window.scrollTo({top: 0}); snap(); return; }
  finishQuiz();
};
$("backBtn").onclick = () => {
  if (S.view === "quiz" || S.view === "result") { S.quiz = null; S.tab = "exam"; go("mod"); }
  else { S.quiz = null; go("home"); }
};
$("prevMod").onclick = () => { S.tab = "les"; go("mod", S.mod - 1); };
$("nextMod").onclick = () => { S.tab = "les"; go("mod", S.mod + 1); };
$("toFinal").onclick = () => go("final");
$("toPlan").onclick = () => openPlan(null);
$("goFinal").onclick = () => {
  const n = $("name").value.trim();
  if (n.length < 2) { $("nameHint").textContent = "Внеси го името што треба да стои на сертификатот."; $("name").focus(); return; }
  P.name = n; save(); startQuiz("final");
};
$("name").addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); $("goFinal").click(); } });
$("rAgain").onclick = () => startQuiz(S.quiz.kind === "final" ? "final" : "mod");
$("rDone").onclick = () => { const fin = S.quiz.kind === "final"; S.quiz = null; if (fin) go("home"); else { S.tab = "exam"; go("mod"); } };
$("dl").onclick = () => {
  Promise.resolve().then(() => {
    if (!certBlob) { $("dlNote").textContent = "Сликата уште се подготвува, пробај пак за момент."; return; }
    return saveFile("CRThinking-AI-akademija-" + S.quiz.date.replace(/\./g, "-") + ".png", certBlob)
      .then(() => { $("dlNote").textContent = "Сертификатот е симнат."; }, err => { $("dlNote").textContent = err?.code === "declined" ? "Симнувањето е откажано." : "Симнувањето не успеа овде. Отвори ја страницата на claude.ai во прелистувач."; });
  });
};

// ---------- задржување при нова верзија ----------
const hot = self.claude?.hot;
function snap() { hot?.snapshot?.(() => ({S: {...S}, name: $("name").value})); }
function start(d) {
  if (d && d.S) { S = {...S, ...d.S}; if (d.name) $("name").value = d.name; }
  if (!M.length) { document.body.insertAdjacentHTML("afterbegin", `<p class="band">Содржината не се вчита. Освежи ја страницата.</p>`); return; }
  route();
}
hot?.ready ? hot.ready(start) : start(hot?.data ?? {});
}
