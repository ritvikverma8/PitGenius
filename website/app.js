/* PitGenius static site: hash routing, rendering from window.SITE_DATA (built by build_data.py). */
(function () {
  "use strict";

  const DATA = window.SITE_DATA;
  const app = document.getElementById("app");
  const SVGNS = "http://www.w3.org/2000/svg";
  const COMPOUND = { S: "Soft", M: "Medium", H: "Hard" };

  if (!DATA) {
    app.innerHTML = '<p class="note">No data found. Run <code>python website/build_data.py</code> from the project folder, then reload.</p>';
    return;
  }

  /* ---------- helpers ---------- */
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n, d = 2) => (n === null || n === undefined || Number.isNaN(n) ? "–" : Number(n).toFixed(d));
  const pct = (n, d = 0) => (n === null || n === undefined ? "–" : (n * 100).toFixed(d) + "%");
  const row = (table, key, col = "index") => (DATA.summary[table] || []).find((r) => r[col] === key) || {};
  const dateLabel = (iso) =>
    iso ? new Date(iso + "T12:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : "";
  const seasons = [...new Set(DATA.races.map((r) => r.year))];

  const IC = {
    back: "M16 10H4M9 5l-5 5 5 5",
    prev: "M12.5 4.5L7 10l5.5 5.5",
    next: "M7.5 4.5L13 10l-5.5 5.5",
    play: "M6 4.2l10 5.8-10 5.8z",
    pause: "M7 4.5v11M13 4.5v11",
    chart: "M3 3.5v13h13.5M6 13l3.2-4.2 3 2.2L16 5.5",
    arrow: "M4 10h12M11 5l5 5-5 5",
  };
  const icon = (k) => `<svg class="ic" viewBox="0 0 20 20" aria-hidden="true"><path d="${IC[k]}"/></svg>`;
  const TRANSPORT = { play: '<path d="M6.5 4.5v11l9-5.5z"/>', pause: '<rect x="5.5" y="4.5" width="3" height="11"/><rect x="11.5" y="4.5" width="3" height="11"/>' };
  const tIcon = (k) => `<svg class="ic fill" viewBox="0 0 20 20" aria-hidden="true">${TRANSPORT[k]}</svg>`;
  const ib = (k, label, href) => href
    ? `<a class="ib" href="${href}" title="${esc(label)}" aria-label="${esc(label)}">${icon(k)}</a>`
    : `<a class="ib" aria-disabled="true" aria-label="${esc(label)}">${icon(k)}</a>`;
  const head = (title, meta = "", tools = "") =>
    `<div class="sheet-head"><h1>${title}</h1>${tools ? `<div class="tools">${tools}</div>` : ""}${meta ? `<span class="meta">${meta}</span>` : ""}</div>`;
  const keyLine = (dash, color) => `<svg viewBox="0 0 18 10" aria-hidden="true"><line x1="0" x2="18" y1="5" y2="5" stroke="${color}" stroke-width="2" ${dash ? 'stroke-dasharray="4 3"' : ""}/></svg>`;
  const keyMark = (inner) => `<svg viewBox="0 0 18 10" aria-hidden="true">${inner}</svg>`;

  /* measures table: [label, value, baseline, note, noteClass] */
  const measures = (rows, cols = ["Measure", "PitGenius", "Baseline", "Note"]) => `<div class="table-wrap"><table class="measures">
    <thead><tr><th>${cols[0]}</th><th class="r">${cols[1]}</th><th class="r">${cols[2]}</th><th>${cols[3]}</th></tr></thead>
    <tbody>${rows.map(([l, v, b, n, c]) => `<tr><td>${l}</td><td class="fig">${v}</td><td class="base">${b ?? ""}</td><td class="wrap ${c || "muted"}">${n || ""}</td></tr>`).join("")}</tbody></table></div>`;

  function svg(tag, attrs = {}, children = []) {
    const el = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    for (const c of [].concat(children)) if (c) el.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    return el;
  }

  /* tooltip shared by all charts */
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.setAttribute("role", "tooltip");
  document.body.appendChild(tip);
  function showTip(html, ev) {
    tip.innerHTML = html;
    tip.classList.add("show");
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > window.innerWidth - 8) x = ev.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = ev.clientY - h - pad;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  const hideTip = () => tip.classList.remove("show");

  const versus = (model, base, lowerIsBetter = true) => {
    const better = lowerIsBetter ? model < base : model > base;
    return [`${better ? "Better" : "Worse"} than the grid`, better ? "good" : "bad"];
  };

  /* clickable table rows: the first link in the row is the target */
  function linkRows(root) {
    root.querySelectorAll("tr.link").forEach((tr) => tr.addEventListener("click", (ev) => {
      if (ev.target.closest("a")) return;
      const a = tr.querySelector("a[href]");
      if (a) location.hash = a.getAttribute("href");
    }));
  }

  /* ---------- season chart: per-race MAE, model vs grid ---------- */
  function seasonChart(races) {
    const W = 1100, H = 320, L = 40, R = 8, T = 12, B = 40;
    const maxY = Math.ceil(Math.max(...races.map((r) => Math.max(r.metrics.mae_model, r.metrics.mae_grid))));
    const step = (W - L - R) / races.length;
    const x = (i) => L + (i + 0.5) * step;
    const y = (v) => T + (1 - v / maxY) * (H - T - B);
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Prediction error per race, model versus starting grid" });

    races.forEach((r, i) => {
      const g = svg("g", { class: "pt", tabindex: 0, "aria-label": `${r.year} ${r.circuit}: model ${fmt(r.metrics.mae_model)}, grid ${fmt(r.metrics.mae_grid)}` }, [
        svg("rect", { class: "hit", x: x(i) - step / 2, y: T, width: step, height: H - T - B, fill: "transparent" }),
      ]);
      const html = `<b>${esc(r.year)} ${esc(r.circuit)}</b><br>Model ${fmt(r.metrics.mae_model)} · Grid ${fmt(r.metrics.mae_grid)}`;
      g.addEventListener("mousemove", (ev) => showTip(html, ev));
      g.addEventListener("mouseleave", hideTip);
      g.addEventListener("click", () => { hideTip(); location.hash = `#/race/${r.id}`; });
      g.addEventListener("keydown", (ev) => { if (ev.key === "Enter") location.hash = `#/race/${r.id}`; });
      root.appendChild(g);
    });
    for (let v = 0; v <= maxY; v++) {
      root.appendChild(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: v === 0 ? "axis-line" : "gridline", "pointer-events": "none" }));
      root.appendChild(svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, String(v)));
    }
    seasons.forEach((yr) => {
      const idx = races.map((r, i) => (r.year === yr ? i : -1)).filter((i) => i >= 0);
      const x0 = x(idx[0]) - step / 2, x1 = x(idx[idx.length - 1]) + step / 2;
      root.appendChild(svg("text", { x: x0 + 4, y: H - 12, "font-weight": "700", fill: "var(--ink)" }, `${yr} · ${idx.length} races`));
      if (idx[0] > 0) root.appendChild(svg("line", { x1: x0, x2: x0, y1: T, y2: H - B + 12, stroke: "var(--ink)", "pointer-events": "none" }));
    });
    const line = (key, color, dash, w) =>
      svg("polyline", {
        points: races.map((r, i) => `${x(i)},${y(r.metrics[key])}`).join(" "), "pointer-events": "none",
        fill: "none", stroke: color, "stroke-width": w, "stroke-linejoin": "round", ...(dash ? { "stroke-dasharray": dash } : {}),
      });
    root.appendChild(line("mae_grid", "var(--grid)", "5 4", 1.5));
    root.appendChild(line("mae_model", "var(--model)", null, 2));
    races.forEach((r, i) => root.appendChild(svg("circle", { cx: x(i), cy: y(r.metrics.mae_model), r: 2.5, fill: "var(--model)", "pointer-events": "none" })));
    return root;
  }

  /* ---------- race tables ---------- */
  function raceRow(r) {
    const m = r.metrics, better = m.mae_model < m.mae_grid;
    const cond = [r.any_rain && "Rain", r.red_flag && "Red flag"].filter(Boolean).join(", ");
    return `<tr class="link"><td class="num">${esc(dateLabel(r.date))}</td>
      <td><a href="#/race/${esc(r.id)}">${esc(r.circuit)}</a></td><td class="team hide-sm">${esc(r.country)}</td>
      <td class="r b">${fmt(m.mae_model)}</td><td class="r">${fmt(m.mae_grid)}</td>
      <td class="${better ? "good" : "bad"}">${better ? "Beat the grid" : "Grid was closer"}</td>
      <td class="muted hide-sm">${cond}</td></tr>`;
  }
  const raceTables = () =>
    seasons
      .map((yr) => `<section class="section"><div class="section-head"><h2>${yr}</h2>
        <span class="muted">average places off</span></div>
        <div class="table-wrap"><table><thead><tr><th>Date</th><th>Race</th><th class="hide-sm">Country</th><th class="r">PitGenius</th>
        <th class="r">Grid</th><th>Verdict</th><th class="hide-sm">Conditions</th></tr></thead>
        <tbody>${DATA.races.filter((r) => r.year === yr).map(raceRow).join("")}</tbody></table></div></section>`)
      .join("");

  /* ---------- views ---------- */
  function viewSeason() {
    const o = DATA.overall;
    const stops = row("strategy_backtest", "stop count matches top-10 mode");
    const gain = 1 - o.mae_model / o.mae_grid;
    app.innerHTML = `
      ${head("Formula 1 race predictions, made before the lights go out", `${o.races} races · ${seasons[0]}–${seasons[seasons.length - 1]}`)}
      <p class="lead">After qualifying, PitGenius predicts each driver's finishing position, their chance of retiring and the
        fastest pit strategy. Every prediction uses only races that came before it.</p>
      ${nextLine()}
      <section class="section">${measures([
        ["Average places off", fmt(o.mae_model), fmt(o.mae_grid), `${pct(gain)} closer than the starting grid`, "good"],
        ["Races where PitGenius beat the grid", `${o.races_better} / ${o.races}`, "–", `${pct(o.races_better / o.races)} of races`],
        ["Results inside the predicted range", pct(o.range_coverage), "80%", "The aim is 80%, so the range is a little wide"],
        ["Right number of pit stops", pct(stops.simulator), pct(stops["historical baseline"]), "Baseline: the usual strategy at the track"],
      ], ["Measure", "PitGenius", "Baseline", "Note"])}</section>

      <section class="section chart">
        <div class="section-head"><h2>Prediction error by race</h2>
          <div class="key"><span>${keyLine(false, "var(--model)")}PitGenius</span><span>${keyLine(true, "var(--grid)")}Finish where you start (grid)</span></div></div>
        <p class="muted small" style="margin-bottom:8px">Average places off per finisher. Lower is better.</p>
        <div id="season-chart"></div>
      </section>
      ${raceTables()}`;
    document.getElementById("season-chart").appendChild(seasonChart(DATA.races));
    linkRows(app);
  }

  function viewRaces() {
    app.innerHTML = `${head("All races", `${DATA.races.length} races`)}
      <p class="lead">“Beat the grid” means the prediction was closer to the result than the starting order.</p>${raceTables()}`;
    linkRows(app);
  }

  /* range chart for one driver: band = 80% range, dot = prediction, diamond = actual */
  function rangeChart(d, field) {
    const W = 190, H = 22, pad = 7;
    const x = (p) => pad + ((p - 1) / (field - 1)) * (W - 2 * pad);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
      "aria-label": `Predicted ${fmt(d.pred_finish, 1)}, range ${d.range[0]} to ${d.range[1]}${d.actual_finish ? `, finished ${d.actual_finish}` : ""}` });
    s.appendChild(svg("line", { x1: pad, x2: W - pad, y1: H / 2, y2: H / 2, stroke: "var(--rule)", "stroke-width": 1 }));
    s.appendChild(svg("rect", { x: x(d.range[0]) - 4, y: H / 2 - 5, width: x(d.range[1]) - x(d.range[0]) + 8, height: 10, fill: "var(--model-soft)" }));
    s.appendChild(svg("circle", { cx: x(Math.min(Math.max(d.pred_finish, 1), field)), cy: H / 2, r: 4, fill: "var(--model)" }));
    if (d.actual_finish && !d.dnf) {
      const inside = d.actual_finish >= d.range[0] && d.actual_finish <= d.range[1];
      const ax = x(d.actual_finish), c = inside ? "var(--good)" : "var(--bad)";
      s.appendChild(svg("path", { d: `M${ax} ${H / 2 - 6}l6 6l-6 6l-6 -6z`, fill: "none", stroke: c, "stroke-width": 2 }));
    }
    return s;
  }

  function strategySection(r) {
    const st = r.strategy;
    if (!st) {
      return `<section class="section"><div class="section-head"><h2>Pit strategy</h2></div>
        <p class="note">No strategy for this race. The simulator models dry races without red flags and with
        complete lap data; ${r.any_rain ? "this race had rain" : r.red_flag ? "this race was red-flagged" : "this race's lap data is incomplete"}.</p></section>`;
    }
    const seq = st.recommended.split("-");
    const plan = seq.map((c) => `<span class="tyre ${c}" title="${COMPOUND[c]}">${c}</span>`).join(icon("next"));
    const stops = st.stops.map((l) => `lap ${l}`).join(" and ");
    const oneVsTwo = st.best_1stop_vs_2stop_s;
    const fasterTxt = oneVsTwo < 0 ? `1 stop beats 2 stops by ${fmt(-oneVsTwo, 1)} s` : `2 stops beat 1 stop by ${fmt(oneVsTwo, 1)} s`;
    return `<section class="section">
      <div class="section-head"><h2>Pit strategy</h2><span class="muted">same for every car, assuming clean air</span></div>
      <div class="strategy">
        <div>
          <div class="plan">${plan}</div>
          <p class="muted" style="margin-top:8px">${seq.map((c) => COMPOUND[c]).join(", then ")}. Stop at the end of ${stops}.</p>
          <div id="lap-strip" class="chart" style="margin-top:14px"></div>
          <div class="key" style="margin-top:6px">
            <span>${keyMark('<rect x="1" y="1" width="16" height="8" fill="var(--model-soft)" stroke="var(--model)" stroke-dasharray="3 2"/>')}Pit window (within 3 s of the best)</span>
            <span>${keyMark('<line x1="9" x2="9" y1="0" y2="10" stroke="var(--ink)" stroke-width="2"/>')}Recommended stop</span></div>
        </div>
        <dl class="facts">
          <dt>Pit window</dt><dd>laps ${st.pit_window[0]}–${st.pit_window[1]}</dd>
          <dt>One stop or two</dt><dd>${fasterTxt}</dd>
          <dt>Scenarios where one stop wins</dt><dd>${pct(st.share_scen_1stop)}</dd>
          <dt>Expected safety cars / VSCs</dt><dd>${fmt(st.sc_rate, 1)} / ${fmt(st.vsc_rate, 1)}</dd>
          <dt>Time lost in the pits</dt><dd>${fmt(st.pit_loss.GREEN, 1)} s</dd>
          <dt>Time lost under SC / VSC</dt><dd>${fmt(st.pit_loss.SC, 1)} / ${fmt(st.pit_loss.VSC, 1)} s</dd>
        </dl>
      </div></section>`;
  }

  function lapStrip(st) {
    const W = 560, H = 64, L = 1, R = 1, n = st.race_laps;
    const x = (lap) => L + ((lap - 0.5) / n) * (W - L - R);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Stints and pit window across ${n} laps` });
    const bounds = [0, ...st.stops, n], seq = st.recommended.split("-");
    const fill = { S: "var(--soft)", M: "var(--medium)", H: "var(--paper)" };
    s.appendChild(svg("rect", { x: x(st.pit_window[0]) - 3, y: 4, width: x(st.pit_window[1]) - x(st.pit_window[0]) + 6, height: 30,
      fill: "var(--model-soft)", stroke: "var(--model)", "stroke-dasharray": "3 3" }));
    seq.forEach((c, i) => {
      const a = bounds[i] + 1, b = bounds[i + 1];
      s.appendChild(svg("rect", { x: x(a) - (W - L - R) / n / 2, y: 13, width: ((b - a + 1) / n) * (W - L - R), height: 12, fill: fill[c],
        stroke: c === "H" ? "var(--ink)" : "none" }));
    });
    st.stops.forEach((l) => {
      s.appendChild(svg("line", { x1: x(l + 0.5), x2: x(l + 0.5), y1: 6, y2: 32, stroke: "var(--ink)", "stroke-width": 2 }));
      s.appendChild(svg("text", { x: x(l + 0.5), y: 47, "text-anchor": "middle", "font-weight": "700", fill: "var(--ink)" }, `lap ${l}`));
    });
    s.appendChild(svg("text", { x: L, y: 60 }, "lap 1"));
    s.appendChild(svg("text", { x: W - R, y: 60, "text-anchor": "end" }, `lap ${n}`));
    return s;
  }

  const rangeKey = (withResult) => `<div class="key" style="margin-bottom:8px">
    <span>${keyMark('<rect x="1" y="1" width="16" height="8" fill="var(--model-soft)"/>')}80% range</span>
    <span>${keyMark('<circle cx="9" cy="5" r="4" fill="var(--model)"/>')}Prediction</span>
    ${withResult ? `<span>${keyMark('<path d="M9 0l5 5-5 5-5-5z" fill="none" stroke="var(--good)" stroke-width="2"/>')}Result in range</span>
    <span>${keyMark('<path d="M9 0l5 5-5 5-5-5z" fill="none" stroke="var(--bad)" stroke-width="2"/>')}Result outside range</span>` : ""}</div>`;

  const dnfCell = (d) => `<td class="r"><span class="bar"><i style="width:${Math.min(100, (d.p_dnf || 0) * 250)}%"></i></span><span class="num">${d.p_dnf === null ? "–" : pct(d.p_dnf)}</span></td>`;

  function viewRace(id) {
    const i = DATA.races.findIndex((r) => r.id === id);
    if (i < 0) return viewNotFound();
    const r = DATA.races[i], m = r.metrics;
    const prev = DATA.races[i - 1], next = DATA.races[i + 1];
    const meanDnf = r.drivers.reduce((a, d) => a + (d.p_dnf || 0), 0) / r.drivers.length;
    const cond = [r.any_rain && "rain", r.red_flag && "red flag", `${r.n_sc} safety car${r.n_sc === 1 ? "" : "s"}`, `${r.n_vsc} VSC${r.n_vsc === 1 ? "" : "s"}`].filter(Boolean).join(", ");
    const hasReplay = (DATA.replays || []).some((x) => x.id === r.id);
    const tools = [
      ib("back", "All races", "#/races"),
      ib("prev", prev ? `Previous: ${prev.circuit}` : "Previous", prev && `#/race/${prev.id}`),
      ib("next", next ? `Next: ${next.circuit}` : "Next", next && `#/race/${next.id}`),
      hasReplay ? `<span class="tool-sep" aria-hidden="true"></span>${ib("play", "Lap-by-lap replay", `#/replay/${esc(r.id)}`)}` : "",
    ].join("");
    const [v1, c1] = versus(m.mae_model, m.mae_grid), [v2, c2] = versus(m.spearman_model, m.spearman_grid, false);

    app.innerHTML = `
      ${head(`${esc(r.year)} ${esc(r.circuit)}`, `${esc(dateLabel(r.date))} · ${esc(r.country)} · ${esc(r.race_laps)} laps`, tools)}
      <p class="lead">${esc(cond.charAt(0).toUpperCase() + cond.slice(1))}.</p>
      <section class="section">${measures([
        ["Average places off", fmt(m.mae_model), fmt(m.mae_grid), v1, c1],
        ["Order match (Spearman)", fmt(m.spearman_model), fmt(m.spearman_grid), v2, c2],
        ["Finishers inside the predicted range", pct(m.range_coverage), "80%", `Target 80%; ${m.finishers} finishers`],
        ["Retirements", m.retirements, fmt(meanDnf * r.drivers.length, 1), "Baseline: expected retirements"],
      ], ["Measure", "PitGenius", "Baseline", "Note"])}</section>
      ${strategySection(r)}
      <section class="section">
        <div class="section-head"><h2>Driver predictions</h2></div>
        ${rangeKey(true)}
        <div class="table-wrap"><table>
          <thead><tr><th class="c" aria-sort="ascending"><button data-sort="pred">Pred.</button></th><th>Driver</th><th class="hide-sm">Team</th>
            <th class="c"><button data-sort="grid">Grid</button></th>
            <th>Position 1 → ${r.drivers.length}</th><th class="r">P(DNF)</th><th class="c"><button data-sort="actual">Result</button></th><th class="r hide-sm">Error</th></tr></thead>
          <tbody id="driver-rows"></tbody></table></div>
      </section>`;

    if (r.strategy) document.getElementById("lap-strip").appendChild(lapStrip(r.strategy));
    const tbody = document.getElementById("driver-rows");
    const render = (key) => {
      const sortVal = { pred: (d) => d.pred_rank, grid: (d) => d.grid, actual: (d) => (d.actual_finish && !d.dnf ? d.actual_finish : 100 + d.pred_rank) }[key];
      tbody.innerHTML = "";
      [...r.drivers].sort((a, b) => sortVal(a) - sortVal(b)).forEach((d) => {
        const err = d.actual_finish && !d.dnf ? d.pred_finish - d.actual_finish : null;
        const tr = document.createElement("tr");
        tr.innerHTML = `<td class="c b">${d.pred_rank}</td>
          <td class="drv">${esc(d.driver)}</td><td class="team hide-sm">${esc(d.team)}</td>
          <td class="c">${d.grid}</td><td class="range-cell"></td>${dnfCell(d)}
          <td class="c b">${d.dnf ? '<span class="dnf">DNF</span>' : d.actual_finish ? d.actual_finish : "–"}</td>
          <td class="r hide-sm">${err === null ? "" : `<span class="${Math.abs(err) <= 2 ? "good" : "bad"}">${err > 0 ? "+" : ""}${fmt(err, 1)}</span>`}</td>`;
        tr.querySelector(".range-cell").appendChild(rangeChart(d, r.drivers.length));
        tbody.appendChild(tr);
      });
    };
    render("pred");
    app.querySelectorAll("[data-sort]").forEach((b) =>
      b.addEventListener("click", () => {
        app.querySelectorAll("th[aria-sort]").forEach((th) => th.removeAttribute("aria-sort"));
        b.closest("th").setAttribute("aria-sort", "ascending");
        render(b.dataset.sort);
      }));
  }

  function viewMethod() {
    const S = DATA.summary;
    const m0 = row("model0_finish", "Ridge | base", "model"), g0 = row("model0_finish", "Grid (baseline)", "model");
    const pace = row("model0_pace", "Ridge"), paceB = row("model0_pace", "Quali gap (baseline)");
    const dnf = row("model0_dnf", "Logistic, recency-weighted (production)", "model");
    const lap = row("model1_laptime", "Model 1 XGBoost"), lapB = row("model1_laptime", "Constant lap per driver");
    const deg = row("t3_degradation", "Polynomial d=2", "model"), degB = row("t3_degradation", "Per-compound slope (baseline)", "model");
    const ot = row("overtaking", "Gradient boosting", "model"), otB = row("overtaking", "Gap-bin rate (baseline)", "model");
    const hmm = row("safety_car_hmm", "HMM, Viterbi", "method"), hmmB = row("safety_car_hmm", "Threshold rule (baseline)", "method");
    const rep = row("replay", "Multi-car simulator", "engine"), repB = row("replay", "Grid order (all classified finishers)", "engine");
    const stops = row("strategy_backtest", "stop count matches top-10 mode"), first = row("strategy_backtest", "first-stop lap error (laps)");

    const models = [
      ["Finishing position", "Predicts each driver's change from grid to finish, with an 80% range.", "Ridge regression",
        `MAE ${fmt(m0.MAE)} pos`, `grid: ${fmt(g0.MAE)}`, "works", "good"],
      ["Race pace", "Each driver's speed relative to the field, used by the lap-time model.", "Ridge regression",
        `MAE ${fmt(pace["MAE (% of lap)"])}%`, `quali gap: ${fmt(paceB["MAE (% of lap)"])}%`, "works", "good"],
      ["Retirement risk", "Probability that a driver does not finish (DNF).", "Logistic regression, recency-weighted",
        `Brier skill +${pct(dnf["Brier skill"], 1)}`, `AUC ${fmt(dnf.AUC)}`, "weak but calibrated", "bad"],
      ["Lap time", "Predicts every lap from tyre age, compound, fuel and temperature.", "XGBoost (gradient boosting)",
        `MAE ${fmt(lap["MAE (s)"])} s`, `constant lap: ${fmt(lapB["MAE (s)"])} s`, "works", "good"],
      ["Tyre degradation", "Separates tyre wear from fuel burn, per compound.", "Three-stage fixed-effects polynomial (degree 2)",
        `${fmt(deg["MAE (s)"], 3)} s`, `naive slope: ${fmt(degB["MAE (s)"], 3)} s`, "works", "good"],
      ["Pit strategy", "Tests every 1- and 2-stop plan over 400 safety-car scenarios, plus a learned starting-tyre cost.", "Monte Carlo simulation",
        `stop count ${pct(stops.simulator)}`, `historical: ${pct(stops["historical baseline"])}; first stop ±${fmt(first.simulator, 1)} laps`, "mixed", "bad"],
      ["Race replay", "Re-runs real races, every car together with traffic and overtaking, using the real strategies and safety cars.", "Multi-car simulator + overtaking model",
        `order match ${fmt(rep["Spearman vs finish"])}`, `grid: ${fmt(repB["Spearman vs finish"])}`, "beats the grid (given the strategies)", "good"],
      ["Overtaking", "Chance a car passes the one ahead on the next lap.", "Gradient boosting",
        `PR-AUC ${fmt(ot["PR-AUC"], 3)}`, `gap only: ${fmt(otB["PR-AUC"], 3)} · ROC AUC ${fmt(ot["ROC AUC"], 3)}`, "works", "good"],
      ["Safety-car detection", "Finds safety-car and VSC laps from lap times alone.", "Hidden Markov model",
        `macro F1 ${fmt(hmm["macro F1"])}`, `threshold rule: ${fmt(hmmB["macro F1"])}`, "works", "good"],
      ["Circuit groups", "Do similar circuits behave alike?", "PCA, K-means, Gaussian mixture, hierarchical",
        "no gain", "over the global average", "no value", "muted"],
    ];

    app.innerHTML = `
      ${head("How PitGenius works", `${models.length} models`)}
      <p class="lead">Ten models, all tested the same way: predict a race from earlier races only, then check the result
        against a simple baseline.</p>
      <section class="section"><div class="section-head"><h2>Data and testing</h2></div>
      <div class="lead" style="margin-top:0;display:flex;flex-direction:column;gap:12px">
        <p><b>Data.</b> ${DATA.overall.all_races} races (${DATA.overall.first_year}–${DATA.overall.last_year}) from the public OpenF1 API: grid, qualifying,
        practice, every lap, pit stop and safety car. Results are tested on the ${S.test_races} races from the 2025 Australian Grand Prix onward.</p>
        <p><b>Walk-forward testing.</b> Each race is predicted with models rebuilt from earlier races only, so nothing from the
        future leaks in. Uncertainty comes from resampling whole races (bootstrap).</p>
        <p><b>Honest limits.</b> The strategy tool simulates one car in clean air. A second simulator adds traffic and overtaking
        to check the race order: given the real strategies it orders finishers better than the grid, but before the race it adds
        nothing to the finishing-position model, which stays the main prediction. There is no known best strategy, so
        recommendations are compared with what teams actually did. The simulator also learns a cost for the starting tyre from
        earlier races; without it, it started most races on Hards, while teams nearly always start on Mediums.</p>
      </div></section>
      <section class="section"><div class="section-head"><h2>The models and how they scored</h2></div>
      <div class="table-wrap"><table><thead><tr><th>Model</th><th>What it does</th><th class="hide-sm">Algorithm</th><th class="r">Result</th><th>Baseline</th><th>Verdict</th></tr></thead>
        <tbody>${models.map(([t, w, a, res, base, v, c]) => `<tr><td class="b">${t}</td><td class="wrap muted" style="min-width:220px">${w}</td>
          <td class="wrap hide-sm" style="min-width:160px">${a}</td><td class="r b">${res}</td><td class="wrap muted" style="min-width:120px">${base}</td>
          <td class="wrap b ${c}">${v}</td></tr>`).join("")}</tbody></table></div></section>`;
  }

  /* ---------- next race (prediction made before the race) ---------- */
  function nextLine() {
    const u = DATA.upcoming;
    if (!u) return "";
    const top = [...u.drivers].sort((a, b) => a.pred_rank - b.pred_rank).slice(0, 3).map((d) => esc(d.driver)).join(", ");
    return `<a class="next-line" href="#/next"><b>Next race</b><span>${esc(u.year)} ${esc(u.circuit)}</span>
      <span class="muted">predicted podium ${top} · strategy ${esc(u.strategy ? u.strategy.recommended : "–")}</span>${icon("arrow")}</a>`;
  }

  function viewNext() {
    const r = DATA.upcoming;
    if (!r) {
      app.innerHTML = `${head("No upcoming prediction", "", ib("back", "Season", "#/"))}<p class="lead">
        Predictions appear here after qualifying (<code>python -m pitgenius auto</code>, or <code>pull-upcoming</code> then <code>predict</code>).</p>`;
      return;
    }
    const drivers = [...r.drivers].sort((a, b) => a.pred_rank - b.pred_rank);
    const risk = [...r.drivers].filter((d) => d.p_dnf !== null).sort((a, b) => b.p_dnf - a.p_dnf)[0];
    const expDnf = r.drivers.reduce((a, d) => a + (d.p_dnf || 0), 0);
    const a = r.assumptions || {};
    const made = new Date(r.made_at * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    app.innerHTML = `
      ${head(`${esc(r.year)} ${esc(r.circuit)}`, `${esc(r.race_laps)} laps · predicted ${esc(made)} · models ${esc(r.model_version || "–")}`, ib("back", "Season", "#/"))}
      <p class="lead">Before the race some inputs are estimates: lap count = ${esc(a.race_laps_source || "last race at the circuit")},
        track temperature ${esc(fmt(a.track_temp_c, 1))} °C (${esc(a.track_temp_source || "estimate")}), and a dry race is assumed.</p>
      <section class="section">${measures([
        ["Predicted winner", esc(drivers[0].driver), "", `from grid P${drivers[0].grid} · range P${drivers[0].range[0]}–P${drivers[0].range[1]}`],
        ["Predicted podium", drivers.slice(0, 3).map((d) => esc(d.driver)).join(", "), "", "by predicted finishing position"],
        ["Expected retirements", fmt(expDnf, 1), "", `highest risk: ${risk ? `${esc(risk.driver)} (${pct(risk.p_dnf)})` : "–"}`],
        ["Recommended strategy", esc(r.strategy ? r.strategy.recommended : "–"), "", r.strategy ? `pit window laps ${r.strategy.pit_window[0]}–${r.strategy.pit_window[1]}` : ""],
      ], ["Prediction", "Value", "", "Note"])}</section>
      ${strategySection(r)}
      <section class="section">
        <div class="section-head"><h2>Driver predictions</h2></div>
        ${rangeKey(false)}
        <div class="table-wrap"><table>
          <thead><tr><th class="c">Pred.</th><th>Driver</th><th class="hide-sm">Team</th><th class="c">Grid</th>
            <th>Position 1 → ${r.drivers.length}</th><th class="r">P(DNF)</th></tr></thead>
          <tbody id="driver-rows"></tbody></table></div>
      </section>`;
    if (r.strategy) document.getElementById("lap-strip").appendChild(lapStrip(r.strategy));
    const tbody = document.getElementById("driver-rows");
    drivers.forEach((d) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td class="c b">${d.pred_rank}</td>
        <td class="drv">${esc(d.driver)}</td><td class="team hide-sm">${esc(d.team)}</td>
        <td class="c">${d.grid}</td><td class="range-cell"></td>${dnfCell(d)}`;
      tr.querySelector(".range-cell").appendChild(rangeChart(d, r.drivers.length));
      tbody.appendChild(tr);
    });
  }

  /* ---------- replays (live view of a replayed race) ---------- */
  let replayTimer = null;
  const stopReplay = () => { if (replayTimer) cancelAnimationFrame(replayTimer); replayTimer = null; };
  const STATUS_LABEL = { GREEN: "Green", SC: "Safety car", VSC: "Virtual SC", RED: "Red flag" };
  const tyreMark = (c, age) => (c ? `<span class="tyre ${esc(c)}" title="${esc(COMPOUND[c] || c)}">${esc(c)}</span>${age === null || age === undefined ? "" : `<span class="num muted"> ${age}</span>`}` : "–");

  function viewReplays() {
    const list = DATA.replays || [];
    app.innerHTML = `${head("Race replays", `${list.length} replay${list.length === 1 ? "" : "s"}`)}
      ${list.length ? `<section class="section"><div class="table-wrap"><table><thead><tr><th>Date</th><th>Race</th><th class="r">Laps</th><th>Engine calls for</th><th></th></tr></thead>
        <tbody>${list.map((x) => `<tr class="link"><td>${esc(dateLabel(x.date))}</td><td><a href="#/replay/${esc(x.id)}">${esc(x.year)} ${esc(x.circuit)}</a></td>
          <td class="r">${x.laps}</td><td class="drv">${x.drivers.length ? x.drivers.map(esc).join(", ") : "none"}</td>
          <td class="r" style="width:48px">${icon("play")}</td></tr>`).join("")}</tbody></table></div></section>`
      : `<p class="note" style="margin-top:16px">No replays yet. Export one from the project folder, then rebuild the site data:</p>
      <pre class="note">python -m pitgenius replay 2025_montreal --export
python website/build_data.py</pre>`}`;
    linkRows(app);
  }

  function loadReplay(id, done) {
    window.REPLAYS = window.REPLAYS || {};
    if (window.REPLAYS[id]) return done(window.REPLAYS[id]);
    const s = document.createElement("script");
    s.src = `data/replays/${encodeURIComponent(id)}.js`;
    s.onload = () => done(window.REPLAYS[id] || null);
    s.onerror = () => done(null);
    document.body.appendChild(s);
  }

  const statusMark = (st) => `<span class="status ${esc(st || "GREEN")}">${esc(STATUS_LABEL[st] || st || "–")}</span>`;

  const STATUS_FILL = { GREEN: "var(--green-lap)", SC: "var(--sc)", VSC: "var(--vsc)", RED: "var(--soft)" };
  function statusRow(rp, key, lapNow) {
    const W = 1000, H = 18, n = rp.race_laps, w = W / n;
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img",
      "aria-label": `${key === "official" ? "Official" : "Estimated"} race status for each lap` });
    rp.status_history.forEach((h) => s.appendChild(svg("rect", { x: (h.lap - 1) * w, y: 0, width: Math.max(w - 1, 0.6), height: H,
      fill: STATUS_FILL[h[key]] || STATUS_FILL.GREEN, opacity: h.lap > lapNow ? 0.35 : 1 })));
    s.appendChild(svg("rect", { x: (lapNow - 1) * w - 1, y: 0, width: w + 2, height: H, fill: "none", stroke: "var(--ink)", "stroke-width": 2, "vector-effect": "non-scaling-stroke" }));
    return s;
  }
  const lapAxis = (n) => {
    const ticks = [1]; for (let l = 10; l < n - 3; l += 10) ticks.push(l); ticks.push(n);
    return ticks.map((l) => `<span style="left:${((l - 0.5) / n) * 100}%">${l}</span>`).join("");
  };

  function callChart(rp, drv, lapNow) {
    const W = 520, H = 210, L = 34, R = 10, T = 12, B = 28, n = rp.race_laps;
    const calls = drv.calls.filter((c) => c.box || c.stay);
    const vals = calls.flatMap((c) => [c.box && c.box.pos, c.stay && c.stay.pos]).filter((v) => v !== null && v !== undefined);
    const maxP = Math.max(3, Math.ceil(Math.max(...vals, 1)));
    const x = (lap) => L + ((lap - 1) / (n - 1)) * (W - L - R);
    const y = (p) => T + ((p - 1) / (maxP - 1)) * (H - T - B);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Expected finishing position if boxing now or staying out, by lap, for ${drv.d}` });
    for (let p = 1; p <= maxP; p += Math.max(1, Math.round(maxP / 6))) {
      s.appendChild(svg("line", { x1: L, x2: W - R, y1: y(p), y2: y(p), class: "gridline" }));
      s.appendChild(svg("text", { x: L - 6, y: y(p) + 4, "text-anchor": "end" }, `P${p}`));
    }
    drv.stops.forEach((st) => {
      s.appendChild(svg("line", { x1: x(st.lap + 0.5), x2: x(st.lap + 0.5), y1: T, y2: H - B, stroke: "var(--ink)", "stroke-width": 2 }));
    });
    const line = (key, color, dash) => {
      const pts = calls.filter((c) => c[key]).map((c) => `${x(c.lap)},${y(c[key].pos)}`);
      if (pts.length > 1) s.appendChild(svg("polyline", { points: pts.join(" "), fill: "none", stroke: color, "stroke-width": 2, "stroke-dasharray": dash || "" }));
    };
    line("stay", "var(--grid)");
    line("box", "var(--model)", "4 3");
    drv.stops.forEach((st) => s.appendChild(svg("text", { x: x(st.lap + 0.5) + 3, y: T + 10, fill: "var(--ink)", "font-weight": "700",
      "paint-order": "stroke", stroke: "var(--paper)", "stroke-width": 3 }, `team: ${st.c}`)));
    calls.filter((c) => c.call.startsWith("BOX")).forEach((c) => s.appendChild(svg("circle", { cx: x(c.lap), cy: H - B + 2, r: 3.5, fill: "var(--model)" })));
    s.appendChild(svg("line", { x1: x(lapNow), x2: x(lapNow), y1: T, y2: H - B, stroke: "var(--model)", "stroke-opacity": 0.25, "stroke-width": 6 }));
    s.appendChild(svg("text", { x: L, y: H - 6 }, "lap 1"));
    s.appendChild(svg("text", { x: W - R, y: H - 6, "text-anchor": "end" }, `lap ${n}`));
    return s;
  }

  function viewReplay(id, startLap) {
    const meta = (DATA.replays || []).find((x) => x.id === id);
    if (!meta) return viewNotFound();
    app.innerHTML = `${head(esc(meta.circuit), "loading replay")}`;
    loadReplay(id, (rp) => {
      if (!location.hash.replace(/^#\/?/, "").startsWith(`replay/${id}`)) return;      // navigated away meanwhile
      if (!rp) {
        app.innerHTML = `${head("Replay file missing", "", ib("back", "All replays", "#/replay"))}<p class="lead">Run <code>python website/build_data.py</code> again, then reload.</p>`;
        return;
      }
      renderReplay(rp, meta, startLap);
    });
  }

  function renderReplay(rp, meta, startLap) {
    const screens = rp.screens, N = screens.length;
    let idx = Math.max(0, screens.findIndex((s) => s.lap === startLap)), sel = rp.drivers.length ? rp.drivers[0].n : null, speed = 1;
    const tools = ib("back", "All replays", "#/replay") + (meta.has_prediction ? `<span class="tool-sep" aria-hidden="true"></span>${ib("chart", "Pre-race prediction", `#/race/${esc(rp.id)}`)}` : "");
    app.innerHTML = `
      ${head(`${esc(rp.year)} ${esc(rp.circuit)}`, `${esc(dateLabel(meta.date))} · ${esc(rp.race_laps)} laps`, tools)}
      <p class="lead">Uses only what was known at the end of each lap.</p>
      <div class="transport">
        <button class="play" id="rp-play" title="Play" aria-label="Play">${tIcon("play")}</button>
        <input type="range" id="rp-lap" min="0" max="${N - 1}" step="any" value="0" aria-label="Lap">
        <span class="lap-label num" id="rp-label"></span>
        <select id="rp-speed" aria-label="Playback speed">${[1, 2, 4].map((v) => `<option value="${v}">${v}× speed</option>`).join("")}</select>
      </div>
      <div class="status-grid">
        <span class="sg-name">Official</span><span class="sg-now" id="rp-off"></span><div class="sg-row" id="rp-row-off"></div>
        <span class="sg-name">Estimated<small>from lap times</small></span><span class="sg-now" id="rp-est"></span><div class="sg-row" id="rp-row-est"></div>
        <span></span><span class="sg-prob num" id="rp-prob"></span><div class="sg-axis num">${lapAxis(rp.race_laps)}</div>
      </div>
      <div class="sg-key">
        <span><i style="background:var(--green-lap)"></i>Green</span><span><i style="background:var(--vsc)"></i>Virtual SC</span>
        <span><i style="background:var(--sc)"></i>Safety car</span><span><i style="background:var(--soft)"></i>Red flag</span>
      </div>
      <div class="replay-grid">
        <section class="section"><div class="section-head"><h2>Running order</h2></div>
          <div class="table-wrap"><table class="tower"><thead><tr><th class="c">Pos</th><th>Driver</th><th class="r">Gap</th><th class="r">Interval</th>
            <th>Tyre</th><th class="c">Stops</th><th class="hide-sm">Used</th><th></th></tr></thead><tbody id="rp-tower"></tbody></table></div></section>
        <section class="section" id="rp-engine"></section>
      </div>`;

    const lapEl = document.getElementById("rp-lap"), playBtn = document.getElementById("rp-play");
    const render = (snap = true) => {
      const sc = screens[idx], lap = sc.lap;
      document.getElementById("rp-label").textContent = `Lap ${lap} / ${rp.race_laps}`;
      if (snap) lapEl.value = idx;
      const p = sc.probs;
      document.getElementById("rp-off").innerHTML = statusMark(sc.official);
      document.getElementById("rp-est").innerHTML = statusMark(sc.estimated);
      document.getElementById("rp-prob").textContent = p ? `SC ${pct(p.SC)} · VSC ${pct(p.VSC)}` : "";
      for (const [id, key] of [["rp-row-off", "official"], ["rp-row-est", "estimated"]]) {
        const el = document.getElementById(id); el.innerHTML = ""; el.appendChild(statusRow(rp, key, lap));
      }
      document.getElementById("rp-tower").innerHTML = sc.cars.map((c) => {
        const gap = c.out ? "" : c.gap === null ? (c.p === 1 ? "Leader" : "") : typeof c.gap === "string" ? c.gap : `+${fmt(c.gap, 1)}`;
        const flag = c.out ? '<span class="dnf">OUT</span>' : c.pit ? '<span class="pit">PIT</span>' : "";
        return `<tr class="${c.n === sel ? "sel" : ""} ${c.out ? "out" : ""}"><td class="c b">${c.p}</td>
          <td><span class="drv" title="${esc(c.team || "")}">${esc(c.d)}</span></td>
          <td class="r">${esc(gap)}</td><td class="r">${c.int === null || c.out ? "" : "+" + fmt(c.int, 1)}</td>
          <td>${c.out ? "" : tyreMark(c.c, c.age)}</td><td class="c">${c.stops}</td>
          <td class="hide-sm">${[...(c.used || "")].map((x) => `<span class="tyre ${esc(x)} mini">${esc(x)}</span>`).join("")}</td><td>${flag}</td></tr>`;
      }).join("");
      renderEngine(lap);
    };

    const renderEngine = (lap) => {
      const box = document.getElementById("rp-engine");
      if (!rp.drivers.length) {
        box.innerHTML = `<div class="section-head"><h2>Strategy engine</h2></div><p class="note">This replay was exported without engine calls.
          Export with <code>--drivers VER,NOR</code> (or <code>all</code>) to see them.</p>`;
        return;
      }
      const drv = rp.drivers.find((x) => x.n === sel);
      const call = [...drv.calls].reverse().find((c) => c.lap <= lap);
      const stopsSoFar = drv.stops.filter((s) => s.lap <= lap);
      const opt = (o) => (o ? `P${fmt(o.pos, 2)} <span class="muted">(${esc(o.plan)})</span>` : "–");
      box.innerHTML = `<div class="section-head"><h2>Strategy engine</h2>
          <select id="rp-drv" aria-label="Driver">${rp.drivers.map((x) => `<option value="${x.n}" ${x.n === sel ? "selected" : ""}>${esc(x.d)}</option>`).join("")}</select></div>
        ${call ? `<div class="call ${call.call.startsWith("BOX") ? "box" : ""}">${esc(call.call)}</div>
          <p class="muted">${call.mid ? `Call updated during lap ${call.lap + 1}, when the ${esc(STATUS_LABEL[call.status] || call.status)} was called` : `Decided at the end of lap ${call.lap}`} (P${call.position}, ${esc(COMPOUND[call.c] || call.c)} ${call.age} laps old${call.status !== "GREEN" && !call.mid ? ", " + esc(STATUS_LABEL[call.status] || call.status) : ""}).
          Plan: <b>${esc(call.plan)}</b>, expected finish P${fmt(call.pos, 2)}${call.pace !== null && call.pace !== undefined ? `; pace vs pre-race ${call.pace > 0 ? "+" : ""}${fmt(call.pace, 2)} s/lap` : ""}.
          ${call.window ? `Box window: laps ${call.window[0]}${call.window[1] > call.window[0] ? "–" + call.window[1] : ""} (any of these laps is within 0.1 places and 1 s of the best plan).` : ""}</p>
          <dl class="facts" style="margin-top:10px"><dt>Box this lap</dt><dd>${opt(call.box)}</dd><dt>Stay out</dt><dd>${opt(call.stay)}</dd></dl>
          <div class="table-wrap" style="margin-top:14px"><table><thead><tr><th>Options tried (best first)</th><th class="r">Exp. finish</th><th class="r">Gap to best rival</th></tr></thead>
            <tbody>${call.options.map((o) => `<tr><td>${esc(o.plan)}</td><td class="r">P${fmt(o.pos, 2)}</td><td class="r">${o.margin > 0 ? "+" : ""}${fmt(o.margin, 1)} s</td></tr>`).join("")}</tbody></table></div>`
        : `<p class="note">No call yet. Calls start at the end of lap 2, and none is made while the car is in the pit lane.</p>`}
        <div id="rp-callchart" class="chart" style="margin-top:16px"></div>
        <div class="key" style="margin-top:4px">
          <span>${keyLine(false, "var(--grid)")}Stay out</span>
          <span>${keyLine(true, "var(--model)")}Box this lap</span>
          <span>${keyMark('<circle cx="9" cy="5" r="3.5" fill="var(--model)"/>')}Engine says box</span>
          <span>${keyMark('<line x1="9" x2="9" y1="0" y2="10" stroke="var(--ink)" stroke-width="2"/>')}Team's real stop</span></div>
        <p class="muted small" style="margin-top:8px">Team stops so far: ${stopsSoFar.length ? stopsSoFar.map((s) => `end of lap ${s.lap} → ${esc(COMPOUND[s.c] || s.c)}`).join(", ") : "none"}.</p>`;
      document.getElementById("rp-callchart").appendChild(callChart(rp, drv, lap));
      document.getElementById("rp-drv").addEventListener("change", (ev) => { sel = Number(ev.target.value); render(); });
    };

    const setIdx = (i, snap = true) => { idx = Math.max(0, Math.min(N - 1, i)); render(snap); };
    const setBtn = (playing) => {
      playBtn.innerHTML = tIcon(playing ? "pause" : "play");
      playBtn.title = playing ? "Pause" : "Play";
      playBtn.setAttribute("aria-label", playBtn.title);
    };
    // the slider glides continuously; the lap data changes each time it crosses a whole lap
    const play = () => {
      stopReplay();
      setBtn(true);
      let pos = idx, last = null;
      const frame = (t) => {
        if (last !== null) pos += ((t - last) / 1000) * speed;
        last = t;
        if (pos >= N - 1) { stopReplay(); setIdx(N - 1); return pause(); }
        lapEl.value = pos;
        const i = Math.floor(pos);
        if (i !== idx) setIdx(i, false);
        replayTimer = requestAnimationFrame(frame);
      };
      replayTimer = requestAnimationFrame(frame);
    };
    const pause = () => { stopReplay(); setBtn(false); };
    playBtn.addEventListener("click", () => (replayTimer ? pause() : (idx >= N - 1 && setIdx(0), play())));
    lapEl.addEventListener("input", () => { if (replayTimer) pause(); setIdx(Math.round(Number(lapEl.value)), false); });
    lapEl.addEventListener("change", () => { lapEl.value = idx; });
    document.getElementById("rp-speed").addEventListener("change", (ev) => { speed = Number(ev.target.value); });
    lapEl.addEventListener("keydown", (ev) => { if (ev.key === " ") { ev.preventDefault(); playBtn.click(); } });
    render();
  }

  function viewNotFound() {
    app.innerHTML = `${head("Page not found", "", ib("back", "Season", "#/"))}`;
  }

  /* ---------- router ---------- */
  function route() {
    hideTip();
    stopReplay();
    const h = location.hash.replace(/^#\/?/, "");
    const [page, arg, arg2] = h.split("/");
    const nav = page === "race" ? "races" : page === "next" ? "season" : page || "season";   // "replay" -> Replay tab
    document.querySelectorAll("[data-nav]").forEach((a) => {
      a.classList.toggle("active", a.dataset.nav === nav);
      if (a.dataset.nav === nav) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    if (!page) viewSeason();
    else if (page === "races") viewRaces();
    else if (page === "race" && arg) viewRace(decodeURIComponent(arg));
    else if (page === "method") viewMethod();
    else if (page === "next") viewNext();
    else if (page === "replay" && arg) viewReplay(decodeURIComponent(arg), Number(arg2) || 1);
    else if (page === "replay") viewReplays();
    else viewNotFound();
    const titles = { season: "Season", races: "Races", method: "Method", replay: "Replays" };
    document.title = page === "next" ? "Next race · PitGenius" : (page === "race" || page === "replay") && arg ? `${page === "replay" ? "Replay: " : ""}${arg.replace(/_/g, " ").replace(/-/g, " ")} · PitGenius` : `${titles[nav] || "PitGenius"} · PitGenius`;
    window.scrollTo(0, 0);
  }
  window.addEventListener("hashchange", route);
  route();
})();
