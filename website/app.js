/* PitGenius static site: hash routing, rendering from window.SITE_DATA (built by build_data.py). */
(function () {
  "use strict";

  const DATA = window.SITE_DATA;
  const app = document.getElementById("app");
  const SVGNS = "http://www.w3.org/2000/svg";
  const COMPOUND = { S: "Soft", M: "Medium", H: "Hard" };

  if (!DATA) {
    app.innerHTML = '<div class="card">No data found. Run <code>python website/build_data.py</code> from the project folder, then reload.</div>';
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

  function deltaTag(model, base, lowerIsBetter = true) {
    const better = lowerIsBetter ? model < base : model > base;
    return `<span class="delta ${better ? "good" : "bad"}">${better ? "better" : "worse"} than grid</span>`;
  }

  /* ---------- season chart: per-race MAE, model vs grid ---------- */
  function seasonChart(races) {
    const W = 960, H = 300, L = 44, R = 16, T = 16, B = 46;
    const maxY = Math.ceil(Math.max(...races.map((r) => Math.max(r.metrics.mae_model, r.metrics.mae_grid))));
    const x = (i) => L + (i + 0.5) * ((W - L - R) / races.length);
    const y = (v) => T + (1 - v / maxY) * (H - T - B);
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Prediction error per race, model versus starting grid" });

    for (let v = 0; v <= maxY; v++) {
      root.appendChild(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: v === 0 ? "axis-line" : "gridline" }));
      root.appendChild(svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, String(v)));
    }
    root.appendChild(svg("text", { x: 12, y: T + (H - T - B) / 2, transform: `rotate(-90 12 ${T + (H - T - B) / 2})`, "text-anchor": "middle" }, "MAE, positions"));

    // season bands and labels
    seasons.forEach((yr) => {
      const idx = races.map((r, i) => (r.year === yr ? i : -1)).filter((i) => i >= 0);
      const x0 = x(idx[0]) - (W - L - R) / races.length / 2, x1 = x(idx[idx.length - 1]) + (W - L - R) / races.length / 2;
      root.appendChild(svg("text", { x: (x0 + x1) / 2, y: H - 14, "text-anchor": "middle", "font-weight": "600" }, `${yr} season · ${idx.length} races`));
      if (idx[0] > 0) root.appendChild(svg("line", { x1: x0, x2: x0, y1: T, y2: H - B + 8, class: "axis-line" }));
    });

    const line = (key, color, dash) =>
      svg("polyline", {
        points: races.map((r, i) => `${x(i)},${y(r.metrics[key])}`).join(" "),
        fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", ...(dash ? { "stroke-dasharray": dash } : {}),
      });
    root.appendChild(line("mae_grid", "var(--grid)", "5 4"));
    root.appendChild(line("mae_model", "var(--accent)"));

    races.forEach((r, i) => {
      const g = svg("g", { class: "pt", tabindex: 0, "aria-label": `${r.year} ${r.circuit}` }, [
        svg("rect", { x: x(i) - 9, y: T, width: 18, height: H - T - B, fill: "transparent" }),
        svg("circle", { cx: x(i), cy: y(r.metrics.mae_grid), r: 3, fill: "var(--grid)" }),
        svg("circle", { cx: x(i), cy: y(r.metrics.mae_model), r: 3.5, fill: "var(--accent)" }),
      ]);
      const html = `<b>${esc(r.year)} ${esc(r.circuit)}</b><br>Model ${fmt(r.metrics.mae_model)} · Grid ${fmt(r.metrics.mae_grid)}<br><span style="opacity:.75">Click for details</span>`;
      g.addEventListener("mousemove", (ev) => showTip(html, ev));
      g.addEventListener("mouseleave", hideTip);
      g.addEventListener("click", () => { hideTip(); location.hash = `#/race/${r.id}`; });
      g.addEventListener("keydown", (ev) => { if (ev.key === "Enter") location.hash = `#/race/${r.id}`; });
      root.appendChild(g);
    });
    return root;
  }

  /* ---------- race cards ---------- */
  function raceCard(r) {
    const m = r.metrics, better = m.mae_model < m.mae_grid;
    const tags = [
      `<span class="tag ${better ? "good" : "bad"}">${better ? "Beat the grid" : "Grid was closer"}</span>`,
      r.any_rain ? '<span class="tag">Rain</span>' : "",
      r.red_flag ? '<span class="tag">Red flag</span>' : "",
    ].join("");
    return `<a class="race-card" href="#/race/${esc(r.id)}">
      <div class="rc-top"><span class="rc-name">${esc(r.circuit)}</span><span class="rc-date">${esc(dateLabel(r.date))}</span></div>
      <div class="rc-scores"><span>Model <b>${fmt(m.mae_model)}</b></span><span>Grid <b>${fmt(m.mae_grid)}</b></span></div>
      <div class="tags">${tags}</div></a>`;
  }
  const raceGrid = () =>
    seasons
      .map((yr) => `<div class="season-block"><div class="section-head"><h2>${yr}</h2>
        <span class="muted small">average error per finisher, in positions</span></div>
        <div class="race-grid">${DATA.races.filter((r) => r.year === yr).map(raceCard).join("")}</div></div>`)
      .join("");

  /* ---------- views ---------- */
  function viewSeason() {
    const o = DATA.overall;
    const stops = row("strategy_backtest", "stop count matches top-10 mode");
    const gain = 1 - o.mae_model / o.mae_grid;
    app.innerHTML = `
      <div class="page-head">
        <span class="eyebrow">Backtest · ${o.races} races · 2025–2026</span>
        <h1>Formula 1 race predictions, made before the lights go out</h1>
        <p class="lead">After qualifying, PitGenius predicts where every driver will finish, how likely each one is to retire,
        and which pit strategy is fastest. Every prediction here was made using only races that came before it.</p>
      </div>
      ${nextBanner()}
      <div class="kpis">
        <div class="card kpi"><span class="kpi-label">Finishing-position error</span>
          <span class="kpi-value">${fmt(o.mae_model)}<span class="unit">pos</span></span>
          <span class="kpi-sub"><span class="delta good">${pct(gain)} lower</span> than the grid (${fmt(o.mae_grid)})</span></div>
        <div class="card kpi"><span class="kpi-label">Races where the model beat the grid</span>
          <span class="kpi-value">${o.races_better}<span class="unit">/ ${o.races}</span></span>
          <span class="kpi-sub">${pct(o.races_better / o.races)} of races</span></div>
        <div class="card kpi"><span class="kpi-label">Results inside the 80% range</span>
          <span class="kpi-value">${pct(o.range_coverage)}</span>
          <span class="kpi-sub">target 80%, so the range is slightly cautious</span></div>
        <div class="card kpi"><span class="kpi-label">Strategy: stop count right</span>
          <span class="kpi-value">${pct(stops.simulator)}</span>
          <span class="kpi-sub">vs ${pct(stops["historical baseline"])} for the usual strategy at the track</span></div>
      </div>

      <section class="section card chart">
        <div class="section-head"><h2>Prediction error, race by race</h2>
          <div class="legend"><span><i class="swatch" style="background:var(--accent)"></i>PitGenius</span>
          <span><i class="swatch" style="background:var(--grid)"></i>Finish where you start (grid)</span></div></div>
        <p class="muted small" style="margin-bottom:10px">Average number of places each finisher's prediction was off. Lower is better. Click a race for details.</p>
        <div id="season-chart"></div>
      </section>

      <section class="section">${raceGrid()}</section>`;
    document.getElementById("season-chart").appendChild(seasonChart(DATA.races));
  }

  function viewRaces() {
    app.innerHTML = `<div class="page-head"><span class="eyebrow">All races</span><h1>Every race in the backtest</h1>
      <p class="lead">Green means the model's predicted finishing order was closer to the real result than the starting grid.</p></div>${raceGrid()}`;
  }

  /* range chart for one driver: band = 80% range, dot = prediction, diamond = actual */
  function rangeChart(d, field) {
    const W = 190, H = 22, pad = 7;
    const x = (p) => pad + ((p - 1) / (field - 1)) * (W - 2 * pad);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
      "aria-label": `Predicted ${fmt(d.pred_finish, 1)}, range ${d.range[0]} to ${d.range[1]}${d.actual_finish ? `, finished ${d.actual_finish}` : ""}` });
    s.appendChild(svg("line", { x1: pad, x2: W - pad, y1: H / 2, y2: H / 2, stroke: "var(--border)", "stroke-width": 2, "stroke-linecap": "round" }));
    s.appendChild(svg("rect", { x: x(d.range[0]) - 4, y: H / 2 - 5, width: x(d.range[1]) - x(d.range[0]) + 8, height: 10, rx: 5, fill: "var(--accent-soft)" }));
    s.appendChild(svg("circle", { cx: x(Math.min(Math.max(d.pred_finish, 1), field)), cy: H / 2, r: 4.5, fill: "var(--accent)" }));
    if (d.actual_finish && !d.dnf) {
      const inside = d.actual_finish >= d.range[0] && d.actual_finish <= d.range[1];
      const ax = x(d.actual_finish), c = inside ? "var(--good)" : "var(--bad)";
      s.appendChild(svg("path", { d: `M${ax} ${H / 2 - 6}l6 6l-6 6l-6 -6z`, fill: "none", stroke: c, "stroke-width": 2 }));
    }
    return s;
  }

  function strategyCard(r) {
    const st = r.strategy;
    if (!st) {
      return `<section class="section card"><h2>Pit strategy</h2>
        <p class="note" style="margin-top:12px">No strategy for this race. The simulator models dry races without red flags and with
        complete lap data; ${r.any_rain ? "this race had rain" : r.red_flag ? "this race was red-flagged" : "this race's lap data is incomplete"}.</p></section>`;
    }
    const seq = st.recommended.split("-");
    const plan = seq.map((c) => `<span class="tyre ${c}" title="${COMPOUND[c]}">${c}</span>`).join('<span class="muted">→</span>');
    const stops = st.stops.map((l) => `lap ${l}`).join(" and ");
    const oneVsTwo = st.best_1stop_vs_2stop_s;
    const fasterTxt = oneVsTwo < 0 ? `1 stop beats 2 stops by ${fmt(-oneVsTwo, 1)} s` : `2 stops beat 1 stop by ${fmt(oneVsTwo, 1)} s`;
    return `<section class="section card">
      <div class="section-head"><h2>Pit strategy</h2><span class="muted small">same for every car: the simulator runs each car in clean air</span></div>
      <div class="strategy">
        <div>
          <div class="plan">${plan}</div>
          <p class="muted" style="margin-top:6px">${seq.map((c) => COMPOUND[c]).join(" to ")}, pit at the end of ${stops}.</p>
          <div id="lap-strip" class="chart" style="margin-top:14px"></div>
          <div class="legend" style="margin-top:6px">
            <span><i class="swatch band" style="background:var(--accent-soft);border:1px solid var(--accent)"></i>Pit window (within 3 s of best)</span>
            <span><i class="swatch" style="background:var(--text)"></i>Recommended stop</span></div>
        </div>
        <div class="facts">
          <div><div class="fact-label">Pit window</div><div class="fact-value">laps ${st.pit_window[0]}–${st.pit_window[1]}</div></div>
          <div><div class="fact-label">One stop or two</div><div class="fact-value">${fasterTxt}</div></div>
          <div><div class="fact-label">Scenarios where 1 stop is best</div><div class="fact-value">${pct(st.share_scen_1stop)}</div></div>
          <div><div class="fact-label">Expected SC / VSC per race</div><div class="fact-value">${fmt(st.sc_rate, 1)} / ${fmt(st.vsc_rate, 1)}</div></div>
          <div><div class="fact-label">Pit loss: green</div><div class="fact-value">${fmt(st.pit_loss.GREEN, 1)} s</div></div>
          <div><div class="fact-label">Pit loss: SC / VSC</div><div class="fact-value">${fmt(st.pit_loss.SC, 1)} / ${fmt(st.pit_loss.VSC, 1)} s</div></div>
        </div>
      </div></section>`;
  }

  function lapStrip(st) {
    const W = 560, H = 64, L = 8, R = 8, n = st.race_laps;
    const x = (lap) => L + ((lap - 0.5) / n) * (W - L - R);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Stints and pit window across ${n} laps` });
    const bounds = [0, ...st.stops, n], seq = st.recommended.split("-");
    const colors = { S: "var(--soft)", M: "var(--medium)", H: "var(--hard)" };
    s.appendChild(svg("rect", { x: x(st.pit_window[0]) - 3, y: 4, width: x(st.pit_window[1]) - x(st.pit_window[0]) + 6, height: 30, rx: 5,
      fill: "var(--accent-soft)", stroke: "var(--accent)", "stroke-dasharray": "3 3" }));
    seq.forEach((c, i) => {
      const a = bounds[i] + 1, b = bounds[i + 1];
      s.appendChild(svg("rect", { x: x(a) - (W - L - R) / n / 2, y: 13, width: ((b - a + 1) / n) * (W - L - R), height: 12, rx: 3, fill: colors[c] }));
    });
    st.stops.forEach((l) => {
      s.appendChild(svg("line", { x1: x(l + 0.5), x2: x(l + 0.5), y1: 6, y2: 32, stroke: "var(--text)", "stroke-width": 2 }));
      s.appendChild(svg("text", { x: x(l + 0.5), y: 47, "text-anchor": "middle", "font-weight": "700", fill: "var(--text)" }, `lap ${l}`));
    });
    s.appendChild(svg("text", { x: L, y: 60 }, "lap 1"));
    s.appendChild(svg("text", { x: W - R, y: 60, "text-anchor": "end" }, `lap ${n}`));
    return s;
  }

  function viewRace(id) {
    const i = DATA.races.findIndex((r) => r.id === id);
    if (i < 0) return viewNotFound();
    const r = DATA.races[i], m = r.metrics;
    const prev = DATA.races[i - 1], next = DATA.races[i + 1];
    const meanDnf = r.drivers.reduce((a, d) => a + (d.p_dnf || 0), 0) / r.drivers.length;
    const tags = [r.any_rain && "Rain", r.red_flag && "Red flag", `${r.n_sc} safety car${r.n_sc === 1 ? "" : "s"}`, `${r.n_vsc} VSC${r.n_vsc === 1 ? "" : "s"}`]
      .filter(Boolean).map((t) => `<span class="tag">${esc(t)}</span>`).join("");

    app.innerHTML = `
      <div class="race-nav">
        <a class="btn" href="#/races">← All races</a>
        <div class="btn-group">
          ${(DATA.replays || []).some((x) => x.id === r.id) ? `<a class="btn" href="#/replay/${esc(r.id)}">Lap-by-lap replay</a>` : ""}
          <a class="btn" ${prev ? `href="#/race/${prev.id}"` : 'aria-disabled="true"'}>← ${prev ? esc(prev.circuit) : "Previous"}</a>
          <a class="btn" ${next ? `href="#/race/${next.id}"` : 'aria-disabled="true"'}>${next ? esc(next.circuit) : "Next"} →</a>
        </div>
      </div>
      <div class="page-head">
        <span class="eyebrow">${esc(r.year)} season · ${esc(dateLabel(r.date))}</span>
        <h1>${esc(r.circuit)}</h1>
        <p class="muted">${esc(r.country)} · ${esc(r.race_laps)} laps</p>
        <div class="tags">${tags}</div>
      </div>
      <div class="kpis">
        <div class="card kpi"><span class="kpi-label">Finishing-position error</span>
          <span class="kpi-value">${fmt(m.mae_model)}<span class="unit">pos</span></span>
          <span class="kpi-sub">grid: ${fmt(m.mae_grid)} · ${deltaTag(m.mae_model, m.mae_grid)}</span></div>
        <div class="card kpi"><span class="kpi-label">Finishing-order match (Spearman)</span>
          <span class="kpi-value">${fmt(m.spearman_model)}</span>
          <span class="kpi-sub">grid: ${fmt(m.spearman_grid)} · ${deltaTag(m.spearman_model, m.spearman_grid, false)}</span></div>
        <div class="card kpi"><span class="kpi-label">Finishers inside their 80% range</span>
          <span class="kpi-value">${pct(m.range_coverage)}</span>
          <span class="kpi-sub">${m.finishers} classified finishers</span></div>
        <div class="card kpi"><span class="kpi-label">Retirements</span>
          <span class="kpi-value">${m.retirements}</span>
          <span class="kpi-sub">expected about ${fmt(meanDnf * r.drivers.length, 1)} (sum of P(DNF))</span></div>
      </div>
      ${strategyCard(r)}
      <section class="section card">
        <div class="section-head"><h2>Driver predictions</h2>
          <div class="btn-group" role="group" aria-label="Sort drivers">
            <button class="btn active" data-sort="pred">Predicted</button>
            <button class="btn" data-sort="grid">Grid</button>
            <button class="btn" data-sort="actual">Result</button></div></div>
        <div class="legend" style="margin-bottom:8px">
          <span><i class="swatch band" style="background:var(--accent-soft)"></i>80% range</span>
          <span><i class="swatch dot" style="background:var(--accent)"></i>Prediction</span>
          <span><i class="swatch dot" style="border:2px solid var(--good);background:none;transform:rotate(45deg);border-radius:1px"></i>Result in range</span>
          <span><i class="swatch dot" style="border:2px solid var(--bad);background:none;transform:rotate(45deg);border-radius:1px"></i>Result outside range</span></div>
        <div class="table-wrap"><table>
          <thead><tr><th class="c">Pred.</th><th>Driver</th><th class="hide-sm">Team</th><th class="c">Grid</th>
            <th>Position 1 → ${r.drivers.length}</th><th class="r">P(DNF)</th><th class="c">Result</th><th class="r hide-sm">Error</th></tr></thead>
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
        tr.innerHTML = `<td class="c"><span class="pos-badge">${d.pred_rank}</span></td>
          <td class="drv">${esc(d.driver)}</td><td class="team hide-sm">${esc(d.team)}</td>
          <td class="c num">${d.grid}</td><td class="range-cell"></td>
          <td class="r"><span class="dnf-bar"><span class="track"><span class="fill" style="width:${Math.min(100, (d.p_dnf || 0) * 250)}%"></span></span>
            <span class="num small">${d.p_dnf === null ? "–" : pct(d.p_dnf)}</span></span></td>
          <td class="c">${d.dnf ? '<span class="result-dnf">DNF</span>' : d.actual_finish ? `<span class="pos-badge">${d.actual_finish}</span>` : "–"}</td>
          <td class="r hide-sm">${err === null ? "" : `<span class="err ${Math.abs(err) <= 2 ? "good" : "bad"}">${err > 0 ? "+" : ""}${fmt(err, 1)}</span>`}</td>`;
        tr.querySelector(".range-cell").appendChild(rangeChart(d, r.drivers.length));
        tbody.appendChild(tr);
      });
    };
    render("pred");
    app.querySelectorAll("[data-sort]").forEach((b) =>
      b.addEventListener("click", () => {
        app.querySelectorAll("[data-sort]").forEach((x) => x.classList.toggle("active", x === b));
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

    const card = (title, what, algo, result, base, verdict, cls) => `<div class="card model-card">
      <h3>${title}</h3><p class="muted small">${what}</p><p class="small" style="margin-top:6px"><b>Algorithm:</b> ${algo}</p>
      <div class="result"><b>${result}</b><span class="muted small">${base}</span><span class="verdict ${cls}">${verdict}</span></div></div>`;

    app.innerHTML = `
      <div class="page-head"><span class="eyebrow">Method</span><h1>How PitGenius works</h1>
        <p class="lead">Ten models, each tested the same way: predict a race using only earlier races, then compare with what happened
        and with a simple baseline.</p></div>
      <div class="prose">
        <p><strong>Data.</strong> ${DATA.overall.all_races} races from ${DATA.overall.first_year} to ${DATA.overall.last_year} from the public OpenF1 API: grid, qualifying, practice, every lap,
        every pit stop and every safety car. The test window is the ${S.test_races} races from the 2025 Australian Grand Prix on.</p>
        <p><strong>Walk-forward testing.</strong> To predict a race, every model and every feature is rebuilt from earlier races only,
        so nothing from the future leaks in. Uncertainty is measured by resampling whole races (bootstrap).</p>
        <p><strong>Honest limits.</strong> The strategy recommendation runs one car in clean air; a separate multi-car simulator
        (traffic and overtaking) checks the race order. Given the real strategies it orders finishers better than the grid, but as a
        pre-race forecast it adds nothing to the finishing-position model, which stays the headline prediction. There is no ground-truth optimal strategy:
        recommendations are compared with what teams actually did. Because it cannot see the start or traffic, it also adds a
        learned cost for the starting tyre (from which tyres the top 10 started on in earlier races): without it, it started
        most races on Hards, while teams almost always start on Mediums.</p>
      </div>
      <section class="section"><div class="section-head"><h2>The models and how they scored</h2></div>
      <div class="model-grid">
        ${card("Finishing position", "Predicts each driver's change from grid to finish, with an 80% range.", "Ridge regression",
          `MAE ${fmt(m0.MAE)} pos`, `grid: ${fmt(g0.MAE)}`, "works", "good")}
        ${card("Race pace", "Each driver's speed relative to the field, used by the lap-time model.", "Ridge regression",
          `MAE ${fmt(pace["MAE (% of lap)"])}%`, `quali gap: ${fmt(paceB["MAE (% of lap)"])}%`, "works", "good")}
        ${card("Retirement risk", "Probability that a driver does not finish (DNF).", "Logistic regression, recency-weighted",
          `Brier skill +${pct(dnf["Brier skill"], 1)}`, `AUC ${fmt(dnf.AUC)}`, "weak but calibrated", "mixed")}
        ${card("Lap time", "Predicts every lap from tyre age, compound, fuel and temperature.", "XGBoost (gradient boosting)",
          `MAE ${fmt(lap["MAE (s)"])} s`, `constant lap: ${fmt(lapB["MAE (s)"])} s`, "works", "good")}
        ${card("Tyre degradation", "Separates tyre wear from fuel burn, per compound.", "Three-stage fixed-effects polynomial (degree 2)",
          `${fmt(deg["MAE (s)"], 3)} s`, `naive slope: ${fmt(degB["MAE (s)"], 3)} s`, "works", "good")}
        ${card("Pit strategy", "Tests every 1- and 2-stop plan over 400 safety-car scenarios, plus a learned starting-tyre cost.", "Monte Carlo simulation",
          `stop count ${pct(stops.simulator)}`, `historical: ${pct(stops["historical baseline"])}; first stop ±${fmt(first.simulator, 1)} laps`, "mixed", "mixed")}
        ${card("Race replay", "Re-runs real races, every car together with traffic and overtaking, using the real strategies and safety cars.", "Multi-car simulator + overtaking model",
          `order match ${fmt(rep["Spearman vs finish"])}`, `grid: ${fmt(repB["Spearman vs finish"])}`, "beats the grid (given the strategies)", "good")}
        ${card("Overtaking", "Chance a car passes the one ahead on the next lap.", "Gradient boosting",
          `PR-AUC ${fmt(ot["PR-AUC"], 3)}`, `gap only: ${fmt(otB["PR-AUC"], 3)} · ROC AUC ${fmt(ot["ROC AUC"], 3)}`, "works", "good")}
        ${card("Safety-car detection", "Finds safety-car and VSC laps from lap times alone.", "Hidden Markov model",
          `macro F1 ${fmt(hmm["macro F1"])}`, `threshold rule: ${fmt(hmmB["macro F1"])}`, "works", "good")}
        ${card("Circuit groups", "Do similar circuits behave alike?", "PCA, K-means, Gaussian mixture, hierarchical",
          "no gain", "over the global average", "no value", "none")}
      </div></section>`;
  }

  /* ---------- next race (prediction made before the race) ---------- */
  function nextBanner() {
    const u = DATA.upcoming;
    if (!u) return "";
    const top = [...u.drivers].sort((a, b) => a.pred_rank - b.pred_rank).slice(0, 3).map((d) => esc(d.driver)).join(", ");
    return `<a class="card next-banner" href="#/next">
      <span class="eyebrow">Next race · prediction</span>
      <span class="nb-title">${esc(u.year)} ${esc(u.circuit)}</span>
      <span class="muted">Predicted podium: <b>${top}</b> · strategy ${esc(u.strategy ? u.strategy.recommended : "–")} →</span></a>`;
  }

  function viewNext() {
    const r = DATA.upcoming;
    if (!r) {
      app.innerHTML = `<div class="card"><h2>No upcoming prediction</h2><p class="muted" style="margin-top:8px">
        Predictions appear here after qualifying (<code>python -m pitgenius auto</code>, or <code>pull-upcoming</code> then <code>predict</code>).
        <a href="#/">Back to the season overview</a></p></div>`;
      return;
    }
    const drivers = [...r.drivers].sort((a, b) => a.pred_rank - b.pred_rank);
    const risk = [...r.drivers].filter((d) => d.p_dnf !== null).sort((a, b) => b.p_dnf - a.p_dnf)[0];
    const expDnf = r.drivers.reduce((a, d) => a + (d.p_dnf || 0), 0);
    const a = r.assumptions || {};
    const made = new Date(r.made_at * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    app.innerHTML = `
      <div class="race-nav"><a class="btn" href="#/">← Season</a></div>
      <div class="page-head">
        <span class="eyebrow">Next race · predicted after qualifying</span>
        <h1>${esc(r.year)} ${esc(r.circuit)}</h1>
        <p class="muted">${esc(r.race_laps)} laps · prediction made ${esc(made)} · models ${esc(r.model_version || "–")}</p>
      </div>
      <div class="kpis">
        <div class="card kpi"><span class="kpi-label">Predicted winner</span>
          <span class="kpi-value">${esc(drivers[0].driver)}</span>
          <span class="kpi-sub">from grid P${drivers[0].grid} · range P${drivers[0].range[0]}–P${drivers[0].range[1]}</span></div>
        <div class="card kpi"><span class="kpi-label">Predicted podium</span>
          <span class="kpi-value" style="font-size:1.4rem">${drivers.slice(0, 3).map((d) => esc(d.driver)).join(" · ")}</span>
          <span class="kpi-sub">order by predicted finishing position</span></div>
        <div class="card kpi"><span class="kpi-label">Expected retirements</span>
          <span class="kpi-value">${fmt(expDnf, 1)}</span>
          <span class="kpi-sub">highest risk: ${risk ? `${esc(risk.driver)} (${pct(risk.p_dnf)})` : "–"}</span></div>
        <div class="card kpi"><span class="kpi-label">Recommended strategy</span>
          <span class="kpi-value">${esc(r.strategy ? r.strategy.recommended : "–")}</span>
          <span class="kpi-sub">${r.strategy ? `pit window laps ${r.strategy.pit_window[0]}–${r.strategy.pit_window[1]}` : ""}</span></div>
      </div>
      <p class="note" style="margin-top:14px">Before the race some inputs are estimates: lap count = ${esc(a.race_laps_source || "last race at the circuit")},
        track temperature ${esc(fmt(a.track_temp_c, 1))} °C (${esc(a.track_temp_source || "estimate")}), and a dry race is assumed.</p>
      ${strategyCard(r)}
      <section class="section card">
        <div class="section-head"><h2>Driver predictions</h2></div>
        <div class="legend" style="margin-bottom:8px">
          <span><i class="swatch band" style="background:var(--accent-soft)"></i>80% range</span>
          <span><i class="swatch dot" style="background:var(--accent)"></i>Prediction</span></div>
        <div class="table-wrap"><table>
          <thead><tr><th class="c">Pred.</th><th>Driver</th><th class="hide-sm">Team</th><th class="c">Grid</th>
            <th>Position 1 → ${r.drivers.length}</th><th class="r">P(DNF)</th></tr></thead>
          <tbody id="driver-rows"></tbody></table></div>
      </section>`;
    if (r.strategy) document.getElementById("lap-strip").appendChild(lapStrip(r.strategy));
    const tbody = document.getElementById("driver-rows");
    drivers.forEach((d) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td class="c"><span class="pos-badge">${d.pred_rank}</span></td>
        <td class="drv">${esc(d.driver)}</td><td class="team hide-sm">${esc(d.team)}</td>
        <td class="c num">${d.grid}</td><td class="range-cell"></td>
        <td class="r"><span class="dnf-bar"><span class="track"><span class="fill" style="width:${Math.min(100, (d.p_dnf || 0) * 250)}%"></span></span>
          <span class="num small">${d.p_dnf === null ? "–" : pct(d.p_dnf)}</span></span></td>`;
      tr.querySelector(".range-cell").appendChild(rangeChart(d, r.drivers.length));
      tbody.appendChild(tr);
    });
  }

  /* ---------- replays (live view of a replayed race) ---------- */
  let replayTimer = null;
  const stopReplay = () => { if (replayTimer) clearInterval(replayTimer); replayTimer = null; };
  const STATUS_LABEL = { GREEN: "Green", SC: "Safety car", VSC: "Virtual SC", RED: "Red flag" };
  const tyreBadge = (c, age) => (c ? `<span class="tyre ${esc(c)}" title="${esc(COMPOUND[c] || c)}">${esc(c)}</span>${age === null || age === undefined ? "" : `<span class="num small muted"> ${age}</span>` }` : "–");

  function viewReplays() {
    const list = DATA.replays || [];
    const cards = list.map((x) => `<a class="race-card" href="#/replay/${esc(x.id)}">
        <div class="rc-top"><span class="rc-name">${esc(x.circuit)}</span><span class="rc-date">${esc(dateLabel(x.date))}</span></div>
        <div class="rc-scores"><span><b>${x.laps}</b> laps</span><span>calls: <b>${x.drivers.length ? x.drivers.map(esc).join(", ") : "none"}</b></span></div></a>`).join("");
    app.innerHTML = `<div class="page-head"><span class="eyebrow">Live view · replays</span><h1>Race replays</h1>
      <p class="lead">Stored races played back lap by lap, with only what was known at each moment: the running order, tyres,
      race status (official, and estimated from lap times alone) and the strategy engine's pit call for selected drivers.</p></div>
      ${list.length ? `<div class="race-grid">${cards}</div>` : `<div class="card"><p class="muted">No replays yet. Export one from the project folder, then rebuild the site data:</p>
      <pre class="note" style="margin-top:10px">python -m pitgenius replay 2025_montreal --export
python website/build_data.py</pre></div>`}`;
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

  function statusBadge(st) {
    return `<span class="status-badge ${esc(st || "GREEN")}">${esc(STATUS_LABEL[st] || st || "–")}</span>`;
  }

  function statusStrip(rp, lapNow) {
    const W = 960, H = 46, L = 74, R = 8, n = rp.race_laps;
    const x = (lap) => L + ((lap - 1) / n) * (W - L - R), w = (W - L - R) / n;
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Race status by lap: official and estimated from lap times" });
    const col = { GREEN: "var(--surface-2)", SC: "var(--medium)", VSC: "color-mix(in srgb, var(--medium) 45%, transparent)", RED: "var(--bad)" };
    [["Official", "official", 4], ["Estimated", "estimated", 22]].forEach(([label, key, y]) => {
      s.appendChild(svg("text", { x: 0, y: y + 11 }, label));
      rp.status_history.forEach((h) => s.appendChild(svg("rect", { x: x(h.lap), y, width: Math.max(w - 0.6, 0.6), height: 14, fill: col[h[key]] || col.GREEN })));
    });
    s.appendChild(svg("line", { x1: x(lapNow) + w / 2, x2: x(lapNow) + w / 2, y1: 0, y2: 40, stroke: "var(--accent)", "stroke-width": 2 }));
    return s;
  }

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
      s.appendChild(svg("line", { x1: x(st.lap + 0.5), x2: x(st.lap + 0.5), y1: T, y2: H - B, stroke: "var(--text)", "stroke-width": 2 }));
      s.appendChild(svg("text", { x: x(st.lap + 0.5) + 3, y: T + 10, fill: "var(--text)", "font-weight": "700" }, `team: ${st.c}`));
    });
    const line = (key, color, dash) => {
      const pts = calls.filter((c) => c[key]).map((c) => `${x(c.lap)},${y(c[key].pos)}`);
      if (pts.length > 1) s.appendChild(svg("polyline", { points: pts.join(" "), fill: "none", stroke: color, "stroke-width": 2, "stroke-dasharray": dash || "" }));
    };
    line("stay", "var(--grid)");
    line("box", "var(--accent)", "4 3");
    calls.filter((c) => c.call.startsWith("BOX")).forEach((c) => s.appendChild(svg("circle", { cx: x(c.lap), cy: H - B + 2, r: 3.5, fill: "var(--accent)" })));
    s.appendChild(svg("line", { x1: x(lapNow), x2: x(lapNow), y1: T, y2: H - B, stroke: "var(--accent)", "stroke-opacity": 0.35, "stroke-width": 6 }));
    s.appendChild(svg("text", { x: L, y: H - 6 }, "lap 1"));
    s.appendChild(svg("text", { x: W - R, y: H - 6, "text-anchor": "end" }, `lap ${n}`));
    return s;
  }

  function viewReplay(id, startLap) {
    const meta = (DATA.replays || []).find((x) => x.id === id);
    if (!meta) return viewNotFound();
    app.innerHTML = `<div class="card"><p class="muted">Loading replay…</p></div>`;
    loadReplay(id, (rp) => {
      if (!location.hash.replace(/^#\/?/, "").startsWith(`replay/${id}`)) return;      // navigated away meanwhile
      if (!rp) {
        app.innerHTML = `<div class="card"><h2>Replay file missing</h2><p class="muted" style="margin-top:8px">Run <code>python website/build_data.py</code> again, then reload.</p></div>`;
        return;
      }
      renderReplay(rp, meta, startLap);
    });
  }

  function renderReplay(rp, meta, startLap) {
    const screens = rp.screens, N = screens.length;
    let idx = Math.max(0, screens.findIndex((s) => s.lap === startLap)), sel = rp.drivers.length ? rp.drivers[0].n : null, speed = 1;
    app.innerHTML = `
      <div class="race-nav">
        <a class="btn" href="#/replay">← All replays</a>
        ${meta.has_prediction ? `<a class="btn" href="#/race/${esc(rp.id)}">Pre-race prediction →</a>` : ""}
      </div>
      <div class="page-head">
        <span class="eyebrow">Replay · ${esc(rp.year)} season · ${esc(dateLabel(meta.date))}</span>
        <h1>${esc(rp.circuit)}</h1>
        <p class="muted">${esc(rp.race_laps)} laps. Everything below uses only what was known at the end of the lap shown.</p>
      </div>
      <section class="card replay-controls">
        <button class="btn" id="rp-play" aria-label="Play">▶ Play</button>
        <input type="range" id="rp-lap" min="0" max="${N - 1}" value="0" aria-label="Lap">
        <span class="lap-label num" id="rp-label"></span>
        <div class="btn-group" role="group" aria-label="Playback speed">
          ${[1, 2, 4].map((v) => `<button class="btn ${v === 1 ? "active" : ""}" data-speed="${v}">${v} lap${v > 1 ? "s" : ""}/s</button>`).join("")}</div>
        <div class="status-now" id="rp-status"></div>
        <div id="rp-strip" class="chart" style="flex-basis:100%"></div>
      </section>
      <div class="replay-grid section">
        <section class="card"><div class="section-head"><h2>Running order</h2><span class="muted small">gap to leader · interval</span></div>
          <div class="table-wrap"><table class="tower"><thead><tr><th class="c">Pos</th><th>Driver</th><th class="r">Gap</th><th class="r">Int.</th>
            <th>Tyre</th><th class="c">Stops</th><th class="hide-sm">Used</th><th></th></tr></thead><tbody id="rp-tower"></tbody></table></div></section>
        <section class="card" id="rp-engine"></section>
      </div>`;

    const lapEl = document.getElementById("rp-lap"), playBtn = document.getElementById("rp-play");
    const render = () => {
      const sc = screens[idx], lap = sc.lap;
      document.getElementById("rp-label").textContent = `Lap ${lap} / ${rp.race_laps}`;
      lapEl.value = idx;
      const p = sc.probs;
      document.getElementById("rp-status").innerHTML = `<span class="fact-label">Official</span> ${statusBadge(sc.official)}
        <span class="fact-label">From lap times</span> ${statusBadge(sc.estimated)}
        ${p ? `<span class="prob-bar" title="Green ${pct(p.GREEN)} · VSC ${pct(p.VSC)} · SC ${pct(p.SC)}">
          <i style="width:${(p.GREEN || 0) * 100}%;background:var(--good)"></i><i style="width:${(p.VSC || 0) * 100}%;background:color-mix(in srgb, var(--medium) 55%, transparent)"></i><i style="width:${(p.SC || 0) * 100}%;background:var(--medium)"></i></span>` : ""}`;
      const strip = document.getElementById("rp-strip");
      strip.innerHTML = "";
      strip.appendChild(statusStrip(rp, lap));
      document.getElementById("rp-tower").innerHTML = sc.cars.map((c) => {
        const gap = c.out ? "" : c.gap === null ? (c.p === 1 ? "Leader" : "") : typeof c.gap === "string" ? c.gap : `+${fmt(c.gap, 1)}`;
        const flag = c.out ? '<span class="result-dnf">OUT</span>' : c.pit ? '<span class="tag">PIT</span>' : "";
        return `<tr class="${c.n === sel ? "sel" : ""} ${c.out ? "out" : ""}"><td class="c"><span class="pos-badge">${c.p}</span></td>
          <td><span class="drv" title="${esc(c.team || "")}">${esc(c.d)}</span></td>
          <td class="r num">${esc(gap)}</td><td class="r num">${c.int === null || c.out ? "" : "+" + fmt(c.int, 1)}</td>
          <td>${c.out ? "" : tyreBadge(c.c, c.age)}</td><td class="c num">${c.stops}</td>
          <td class="hide-sm">${[...(c.used || "")].map((x) => `<span class="tyre ${esc(x)} mini">${esc(x)}</span>`).join("")}</td><td>${flag}</td></tr>`;
      }).join("");
      renderEngine(lap);
    };

    const renderEngine = (lap) => {
      const box = document.getElementById("rp-engine");
      if (!rp.drivers.length) {
        box.innerHTML = `<h2>Strategy engine</h2><p class="note" style="margin-top:12px">This replay was exported without engine calls.
          Export with <code>--drivers VER,NOR</code> (or <code>all</code>) to see them.</p>`;
        return;
      }
      const drv = rp.drivers.find((x) => x.n === sel);
      const call = [...drv.calls].reverse().find((c) => c.lap <= lap);
      const stopsSoFar = drv.stops.filter((s) => s.lap <= lap);
      const opt = (o) => (o ? `P${fmt(o.pos, 2)} <span class="muted small">(${esc(o.plan)})</span>` : "–");
      box.innerHTML = `<div class="section-head"><h2>Strategy engine</h2>
          <div class="btn-group" role="group" aria-label="Driver">${rp.drivers.map((x) => `<button class="btn ${x.n === sel ? "active" : ""}" data-drv="${x.n}">${esc(x.d)}</button>`).join("")}</div></div>
        ${call ? `<div class="call-big ${call.call.startsWith("BOX") ? "box" : ""}">${esc(call.call)}</div>
          <p class="muted small">${call.mid ? `Call updated during lap ${call.lap + 1}, when the ${esc(STATUS_LABEL[call.status] || call.status)} was called` : `Call made at the end of lap ${call.lap}`} (P${call.position}, ${esc(COMPOUND[call.c] || call.c)} ${call.age} laps old${call.status !== "GREEN" && !call.mid ? ", " + esc(STATUS_LABEL[call.status] || call.status) : ""}).
          Plan: <b>${esc(call.plan)}</b>, expected finish P${fmt(call.pos, 2)}${call.pace !== null && call.pace !== undefined ? `; pace vs pre-race ${call.pace > 0 ? "+" : ""}${fmt(call.pace, 2)} s/lap` : ""}.
          ${call.window ? `Box window: laps ${call.window[0]}${call.window[1] > call.window[0] ? "–" + call.window[1] : ""} (stopping on any of them is within 0.1 places and 1 s of the best plan).` : ""}</p>
          <div class="facts" style="margin-top:12px">
            <div><div class="fact-label">Box this lap</div><div class="fact-value">${opt(call.box)}</div></div>
            <div><div class="fact-label">Stay out</div><div class="fact-value">${opt(call.stay)}</div></div></div>
          <div class="table-wrap" style="margin-top:12px"><table><thead><tr><th>Options tried (best first)</th><th class="r">Exp. finish</th><th class="r">Margin</th></tr></thead>
            <tbody>${call.options.map((o) => `<tr><td>${esc(o.plan)}</td><td class="r num">P${fmt(o.pos, 2)}</td><td class="r num">${o.margin > 0 ? "+" : ""}${fmt(o.margin, 1)} s</td></tr>`).join("")}</tbody></table></div>`
        : `<p class="note" style="margin-top:12px">No call yet: calls start at the end of lap 2 (and none is made while the car is in the pit lane).</p>`}
        <div id="rp-callchart" class="chart" style="margin-top:14px"></div>
        <div class="legend" style="margin-top:4px">
          <span><i class="swatch" style="background:var(--grid)"></i>Stay out</span>
          <span><i class="swatch" style="background:var(--accent)"></i>Box this lap</span>
          <span><i class="swatch dot" style="background:var(--accent)"></i>Engine says box</span>
          <span><i class="swatch" style="background:var(--text)"></i>Team's real stop</span></div>
        <p class="muted small" style="margin-top:8px">Team stops so far: ${stopsSoFar.length ? stopsSoFar.map((s) => `end of lap ${s.lap} → ${esc(COMPOUND[s.c] || s.c)}`).join(", ") : "none"}.
          Margin = expected time to the best other car (negative = ahead).</p>`;
      document.getElementById("rp-callchart").appendChild(callChart(rp, drv, lap));
      box.querySelectorAll("[data-drv]").forEach((b) => b.addEventListener("click", () => { sel = Number(b.dataset.drv); render(); }));
    };

    const setIdx = (i) => { idx = Math.max(0, Math.min(N - 1, i)); render(); };
    const play = () => {
      stopReplay();
      playBtn.textContent = "❚❚ Pause"; playBtn.setAttribute("aria-label", "Pause");
      replayTimer = setInterval(() => { if (idx >= N - 1) return pause(); setIdx(idx + 1); }, 1000 / speed);
    };
    const pause = () => { stopReplay(); playBtn.textContent = "▶ Play"; playBtn.setAttribute("aria-label", "Play"); };
    playBtn.addEventListener("click", () => (replayTimer ? pause() : (idx >= N - 1 && setIdx(0), play())));
    lapEl.addEventListener("input", () => setIdx(Number(lapEl.value)));
    app.querySelectorAll("[data-speed]").forEach((b) => b.addEventListener("click", () => {
      speed = Number(b.dataset.speed);
      app.querySelectorAll("[data-speed]").forEach((o) => o.classList.toggle("active", o === b));
      if (replayTimer) play();
    }));
    lapEl.addEventListener("keydown", (ev) => { if (ev.key === " ") { ev.preventDefault(); playBtn.click(); } });
    render();
  }

  function viewNotFound() {
    app.innerHTML = `<div class="card"><h2>Page not found</h2><p class="muted" style="margin-top:8px"><a href="#/">Back to the season overview</a></p></div>`;
  }

  /* ---------- router ---------- */
  function route() {
    hideTip();
    stopReplay();
    const h = location.hash.replace(/^#\/?/, "");
    const [page, arg, arg2] = h.split("/");
    const nav = page === "race" ? "races" : page === "next" ? "season" : page || "season";   // "replay" -> Replay tab
    document.querySelectorAll("[data-nav]").forEach((a) => a.classList.toggle("active", a.dataset.nav === nav));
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
