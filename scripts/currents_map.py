"""
currents_map.py - The real-time map page (realtime_map/index.html): gliders that are out now,
with model current forecasts (depth slider, day slider), observed HF radar currents, the
gliders' own depth-averaged currents and satellite SST and chlorophyll.

The page reads ../currents/currents.json, written each day by fetch_currents.py. It is a static
template; build_site.py writes it with write_map().
"""
from pathlib import Path

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Real-time gliders and currents</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root { --surface:#fcfcfb; --surface-2:#f3f2ef; --border:#e2e0db; --ink:#0b0b0b; --ink-2:#52514e; --muted:#7a7873; --accent:#2a78d6; }
  * { box-sizing:border-box; }
  html,body { margin:0; height:100%; font:13px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:var(--surface); }
  #app { display:grid; grid-template-columns:300px 1fr; height:100%; }
  aside { border-right:1px solid var(--border); overflow:auto; padding:12px 14px; }
  #map { min-width:0; }
  h2 { font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--ink-2); margin:14px 0 6px; font-weight:600; }
  h2:first-child { margin-top:0; }
  .muted { color:var(--muted); font-size:12px; }
  label.line { display:flex; align-items:center; gap:8px; margin:4px 0; }
  input[type=range] { width:100%; }
  .val { font-weight:600; }
  .gl { display:block; width:100%; text-align:left; padding:5px 8px; margin:3px 0; border:1px solid var(--border);
        border-radius:6px; background:var(--surface); cursor:pointer; font:inherit; color:inherit; }
  .gl:hover { border-color:var(--accent); }
  .gl small { display:block; color:var(--muted); }
  .legend { background:var(--surface); padding:6px 9px; border:1px solid var(--border); border-radius:6px; font-size:12px; line-height:1.5; }
  .ramp { display:flex; height:8px; width:150px; border-radius:2px; overflow:hidden; margin:3px 0 1px; }
  .ramp span { flex:1; }
  .ticks { display:flex; justify-content:space-between; width:150px; color:var(--ink-2); font-size:11px; }
  .note { background:#fff4e5; border:1px solid #f3d3a6; border-radius:6px; padding:6px 8px; margin:6px 0; font-size:12px; }
  .pop td { padding:0 8px 0 0; vertical-align:top; } .pop td:first-child { color:#666; white-space:nowrap; }
</style>
</head>
<body><div id="app">
<aside>
  <h2>Gliders out now</h2>
  <div id="gliders" class="muted">Loading…</div>

  <h2>Model current (forecast)</h2>
  <label class="line"><input type="checkbox" id="mOn" checked> Show</label>
  <div id="modelPick" style="display:none">
    <label class="line"><input type="radio" name="mdl" value="model" checked> Copernicus (global, 5 days)</label>
    <label class="line"><input type="radio" name="mdl" value="wcofs"> NOAA WCOFS (West Coast, 3 days)</label>
  </div>
  <div>Day: <span class="val" id="dayLabel"></span></div>
  <input type="range" id="day" min="0" max="0" value="0">
  <div>Mean from the surface to <span class="val" id="depthLabel"></span></div>
  <input type="range" id="depth" min="0" max="100" value="100" step="5">
  <div class="muted" id="depthNote"></div>

  <h2>Observed current</h2>
  <label class="line"><input type="checkbox" id="hOn" checked> HF radar, mean of the last 24 h</label>
  <div class="muted" id="hfrNote"></div>
  <label class="line"><input type="checkbox" id="dOn" checked> Glider-measured, depth-averaged over each dive (last 7 days)</label>
  <div class="muted" id="dacNote"></div>

  <h2>Satellite, surface</h2>
  <label class="line"><input type="radio" name="sat" value="" checked> Off</label>
  <label class="line"><input type="radio" name="sat" value="sst"> Sea surface temperature (satellite)</label>
  <label class="line"><input type="radio" name="sat" value="sstw"> Sea surface temperature (WCOFS model, with forecast)</label>
  <label class="line"><input type="radio" name="sat" value="ssta"> SST anomaly (Coral Reef Watch, satellite)</label>
  <label class="line"><input type="radio" name="sat" value="chl"> Chlorophyll (GlobColour)</label>
  <label class="line" id="iceOpt" style="display:none"><input type="radio" name="sat" value="ice"> Sea ice concentration (NOAA/NSIDC, passive microwave)</label>
  <div>Day: <select id="satDay"></select></div>
  <div class="muted" id="satNote"></div>

  <h2>Track</h2>
  <label class="line"><input type="checkbox" id="tOn" checked> Glider tracks</label>

  <h2>Other gliders</h2>
  <label class="line"><input type="checkbox" id="sOn"> SIO Spray gliders (CUGN), Line 90 inshore of 119.5°W</label>
  <div class="muted" id="sprayNote"></div>

  <h2>Sources</h2>
  <div class="muted" id="sources"></div>
  <div id="notes"></div>
</aside>
<div id="map"></div>
</div>
<script>
(async function () {
  // Speed colour ramp (one hue, light -> dark = slow -> fast), 0..MAXS m/s
  const RAMP = ['#cfe1f6', '#a8c9ef', '#7fb0e7', '#5598e7', '#3987e5', '#2a78d6', '#1c5cab', '#184f95', '#104281', '#0d366b'];
  const MAXS = 0.6;
  const colorFor = s => RAMP[Math.min(RAMP.length - 1, Math.floor(s / MAXS * RAMP.length))];
  const HFR_COLOR = '#d95926', DAC_COLOR = '#7a3db8';

  const map = L.map('map', { worldCopyJump: true }).setView([0, -120], 2);
  L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}',
    { maxZoom: 13, attribution: 'Tiles &copy; Esri, GEBCO, NOAA, NGS' }).addTo(map);
  L.control.scale({ imperial: false }).addTo(map);
  const arrowsModel = L.layerGroup().addTo(map), arrowsHfr = L.layerGroup().addTo(map), arrowsDac = L.layerGroup().addTo(map), tracks = L.layerGroup().addTo(map);
  const renderer = L.canvas({ padding: 0.3 });
  map.createPane('sat'); map.getPane('sat').style.zIndex = 350;      // under arrows and tracks
  const satLayer = L.layerGroup().addTo(map);

  let C;
  try { C = await fetch('../currents/currents.json', { cache: 'no-cache' }).then(r => { if (!r.ok) throw 0; return r.json(); }); }
  catch (e) { C = { gliders: [], notes: ['Current data are not available yet (they are made by the site build).'] }; }
  const G = C.gliders || [];
  const fmtT = s => new Date(s * 1000).toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const compass = (u, v) => { const d = (Math.atan2(u, v) * 180 / Math.PI + 360) % 360;
    return ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'][Math.round(d / 22.5) % 16]; };
  const fmtCur = uv => !uv || uv[0] == null ? '—' : `${Math.hypot(uv[0], uv[1]).toFixed(0)} cm/s toward ${compass(uv[0], uv[1])}`;

  (C.notes || []).forEach(n => { const d = document.createElement('div'); d.className = 'note'; d.textContent = n; document.getElementById('notes').appendChild(d); });
  if (!G.length) {
    document.getElementById('gliders').textContent = 'No glider is sending real-time data at the moment.';
    map.setView([0, -120], 2);
  }

  // ---- day and depth controls
  // Two model sources: Copernicus (g.model, default, everywhere) and NOAA WCOFS (g.wcofs, West Coast).
  const KEYS = { model: 'Copernicus', wcofs: 'WCOFS' };
  let KEY = 'model';
  const models = G.filter(g => g.model || g.wcofs);
  const anyM = k => G.find(g => g[k]);
  const allDays = [...new Set(G.flatMap(g => ['model', 'wcofs'].flatMap(k => g[k] ? g[k].days.map(d => d.date) : [])))].sort();
  const dates = allDays;
  const today = anyM('model') ? anyM('model').model.today
              : anyM('wcofs') ? anyM('wcofs').wcofs.today : new Date().toISOString().slice(0, 10);
  const dayOf = (m, i) => m.days.find(d => d.date === dates[i]);
  if (anyM('wcofs')) document.getElementById('modelPick').style.display = '';
  document.querySelectorAll('input[name=mdl]').forEach(r => r.onchange = () => { KEY = r.value; drawModel(); });
  const dayEl = document.getElementById('day'), depthEl = document.getElementById('depth');
  dayEl.max = Math.max(0, dates.length - 1);
  dayEl.value = Math.max(0, dates.indexOf(today));
  const maxDepth = Math.max(100, ...G.flatMap(g => ['model', 'wcofs'].filter(k => g[k]).map(k => g[k].maxDepth)));
  depthEl.max = maxDepth; depthEl.value = Math.min(100, maxDepth);
  const dayText = i => {
    if (!dates.length) return 'no model data';
    const d = dates[i], n = Math.round((Date.parse(d) - Date.parse(today)) / 864e5);
    const wd = new Date(d + 'T12:00:00Z').toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric', timeZone: 'UTC' });
    return `${wd} (${n < 0 ? 'analysis, yesterday' : n === 0 ? 'today' : '+' + n + ' day' + (n > 1 ? 's' : '') + ', forecast'})`;
  };
  const depthText = D => D <= 0 ? 'the surface (top model level only)' : `${D} m`;

  // ---- depth mean on the model grid: thickness-weighted over levels down to D
  function weights(m, D) {
    if (D <= 0) return m.levels.map((_, k) => (k === 0 ? 1 : 0));
    return m.levels.map((_, k) => Math.max(0, Math.min(m.edges[k + 1], D) - Math.min(m.edges[k], D)));
  }
  function meanCol(us, vs, w, D) {           // us, vs: per-level values (cm/s, may be null)
    let su = 0, sv = 0, sw = 0;
    for (let k = 0; k < w.length; k++) if (w[k] > 0 && us[k] != null && vs[k] != null) { su += w[k] * us[k]; sv += w[k] * vs[k]; sw += w[k]; }
    const need = D <= 0 ? 1 : 0.5 * w.reduce((a, b) => a + b, 0);
    return sw >= need && sw > 0 ? [su / sw, sv / sw] : null;
  }

  // ---- arrows
  function arrow(group, lat, lon, u, v, spacing, color) {   // u, v in cm/s; spacing in degrees latitude
    const s = Math.hypot(u, v) / 100; if (!(s > 0.005)) return;
    const len = spacing * 0.9 * Math.min(1.6, s / 0.3);    // 0.3 m/s ~ one grid spacing
    const k = Math.cos(lat * Math.PI / 180);
    const dy = (v / 100 / s) * len, dx = (u / 100 / s) * len / Math.max(0.2, k);
    const tip = [lat + dy, lon + dx];
    const a = Math.atan2(dy, dx * k), h = len * 0.35;
    const left = [tip[0] - h * Math.sin(a - 0.45), tip[1] - h * Math.cos(a - 0.45) / Math.max(0.2, k)];
    const right = [tip[0] - h * Math.sin(a + 0.45), tip[1] - h * Math.cos(a + 0.45) / Math.max(0.2, k)];
    const c = color || colorFor(s);
    L.polyline([[lat, lon], tip], { color: c, weight: 1.6, opacity: 0.95, renderer, interactive: false }).addTo(group);
    L.polyline([left, tip, right], { color: c, weight: 1.6, opacity: 0.95, renderer, interactive: false }).addTo(group);
  }

  function drawModel() {
    arrowsModel.clearLayers();
    if (!document.getElementById('mOn').checked) return;
    const di = +dayEl.value, D = +depthEl.value, missing = [];
    G.forEach(g => {
      const m = g[KEY]; if (!m) { if (g[KEY === 'wcofs' ? 'model' : 'wcofs']) missing.push(`${g.name}: outside ${KEYS[KEY]}`); return; }
      const day = dayOf(m, di); if (!day) { missing.push(`${g.name}: no ${KEYS[KEY]} data for this day`); return; }
      const gr = m.grid;
      const Dg = Math.min(D, m.maxDepth), w = weights(m, Dg);
      for (let r = 0; r < gr.ny; r++) for (let q = 0; q < gr.nx; q++) {
        const c = r * gr.nx + q;
        const uv = meanCol(day.u.map(lv => lv[c]), day.v.map(lv => lv[c]), w, Dg);
        if (uv) arrow(arrowsModel, gr.lat0 + r * gr.dlat, gr.lon0 + q * gr.dlon, uv[0], uv[1], Math.abs(gr.dlat));
      }
    });
    document.getElementById('dayLabel').textContent = dayText(di);
    document.getElementById('depthLabel').textContent = depthText(D);
    const capped = G.filter(g => g[KEY] && D > g[KEY].maxDepth).map(g => `${g.name} (${g[KEY].maxDepth} m)`);
    document.getElementById('depthNote').textContent = [capped.length ? `Shown to each glider's dive depth: ${capped.join(', ')}.` : '',
      missing.length ? missing.join('; ') + '.' : ''].filter(Boolean).join(' ');
  }

  function drawHfr() {
    arrowsHfr.clearLayers();
    const on = document.getElementById('hOn').checked, notes = [];
    G.filter(g => g.hfr).forEach(g => {
      notes.push(`${g.name}: ${g.hfr.start} to ${g.hfr.end}`);
      if (!on) return;
      const gr = g.hfr.grid;
      for (let r = 0; r < gr.ny; r++) for (let q = 0; q < gr.nx; q++) {
        const c = r * gr.nx + q;
        if (gr.u[c] != null && gr.v[c] != null) arrow(arrowsHfr, gr.lat0 + r * gr.dlat, gr.lon0 + q * gr.dlon, gr.u[c], gr.v[c], Math.abs(gr.dlat), HFR_COLOR);
      }
    });
    const failed = (C.notes || []).filter(n => /HF radar failed/.test(n)).map(n => n.split(':')[0]);
    if (failed.length) notes.push(`${failed.join(', ')}: could not be downloaded for this build`);
    document.getElementById('hfrNote').textContent = notes.length ? notes.join(' · ') :
      'None near the gliders that are out (HF radar covers the US West Coast only).';
  }

  // Glider-measured depth-averaged current: one arrow per dive segment, at the segment's position
  function drawDac() {
    arrowsDac.clearLayers();
    const on = document.getElementById('dOn').checked, notes = [];
    G.forEach(g => {
      const d = g.dac; if (!d) return;
      if (d.status !== 'ok') { notes.push(`${g.name}: not shown (${d.reason})`); return; }
      notes.push(`${g.name}: ${d.u.length} dives`);
      if (!on) return;
      d.u.forEach((u, i) => {
        arrow(arrowsDac, d.lat[i], d.lon[i], u, d.v[i], 0.08, DAC_COLOR);
        L.circleMarker([d.lat[i], d.lon[i]], { radius: 2.5, weight: 0, fillColor: DAC_COLOR, fillOpacity: 1, renderer })
          .bindTooltip(`${esc(g.name)}, ${fmtT(d.t[i])}<br>${fmtCur([u, d.v[i]])} (depth-averaged, glider)`)
          .addTo(arrowsDac);
      });
    });
    document.getElementById('dacNote').textContent = notes.length ? notes.join(' · ') : 'No glider is out.';
  }

  // ---- satellite SST / chlorophyll: one image per glider box and day
  const CMAPS = __CMAPS__;
  const SATV = { sst: { name: 'SST', unit: '°C', dig: 1 }, sstw: { name: 'WCOFS SST', unit: '°C', dig: 1 },
                 ssta: { name: 'SST anomaly', unit: '°C', dig: 1, sign: true },
                 chl: { name: 'Chlorophyll', unit: 'mg m⁻³', dig: 2 }, ice: { name: 'Sea ice', unit: '%', dig: 0 } };
  if (G.some(g => g.sat && g.sat.ice)) document.getElementById('iceOpt').style.display = '';
  const satDayEl = document.getElementById('satDay');
  let SAT = '';
  const satDates = v => [...new Set(G.flatMap(g => g.sat && g.sat[v] ? g.sat[v].days.map(d => d.date) : []))].sort();
  const fmtDate = d => new Date(d + 'T12:00:00Z').toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric', timeZone: 'UTC' });
  function fillSatDays() {
    const ds = satDates(SAT || 'sst').length ? satDates(SAT || 'sst') : satDates('chl');
    const keep = satDayEl.value;
    satDayEl.innerHTML = ds.map(d => `<option value="${d}">${fmtDate(d)}</option>`).join('');
    satDayEl.value = ds.includes(keep) ? keep : (ds[ds.length - 1] || '');
    satDayEl.disabled = !SAT || !ds.length;
  }
  const satDay = (g, v) => { const b = g.sat && g.sat[v]; if (!b) return null;
    return b.days.find(d => d.date === satDayEl.value) || null; };
  function drawSat() {
    satLayer.clearLayers();
    const notes = [];
    if (SAT) G.forEach(g => {
      const b = g.sat && g.sat[SAT];
      if (!b) { notes.push(`${g.name}: no ${SATV[SAT].name.toLowerCase()} data`); return; }
      const d = satDay(g, SAT);
      if (!d) { notes.push(`${g.name}: no image for this day`); return; }
      L.imageOverlay(d.img.startsWith('http') ? d.img : '../currents/' + d.img, b.bounds, { pane: 'sat', opacity: 1, interactive: false }).addTo(satLayer);
      if (b.note) notes.push(`${g.name}: ${b.note}`);
      if (d.observedFrac != null) notes.push(`${g.name}: ${(100 * d.observedFrac).toFixed(0)}% of the box observed that day`);
    });
    document.getElementById('satNote').textContent = SAT ? (notes.join(' · ') ||
      (SAT === 'chl' ? 'Opaque = a satellite saw it that day; faint = filled by interpolation (clouds).' : SAT === 'ice' ?
      'Passive microwave sees through cloud, so each day is complete; 25 km pixels, about one day behind. Open water (0 %) is left clear.' : SAT === 'sstw' ? 'Model daily mean of the top level (0 m), today and forecast days; same colour scale as the satellite SST.' :
      SAT === 'ssta' ? 'Night-only satellite SST minus the 1985–2012 average for that date: blue cooler, red warmer than usual. 5 km, gap-free.' : 'Gap-free analysis; clouds are filled from other days and sensors.')) : '';
    satLegend();
  }
  const satLeg = L.control({ position: 'bottomleft' });
  satLeg.onAdd = () => { const d = L.DomUtil.create('div', 'legend'); d.id = 'satLeg'; d.style.display = 'none'; return d; };
  satLeg.addTo(map);
  function satLegend() {
    const el = document.getElementById('satLeg');
    const gs = G.filter(g => SAT && g.sat && g.sat[SAT]);
    if (!gs.length) { el.style.display = 'none'; return; }
    const cm = SAT === 'chl' ? CMAPS.algae : SAT === 'ice' ? CMAPS.ice : SAT === 'ssta' ? CMAPS.balance : CMAPS.thermal, v = SATV[SAT];
    const sstSrc = (gs[0].sat.sst || {}).source || '', sstName = /^MUR/.test(sstSrc) ? 'MUR' : /Coral Reef/.test(sstSrc) ? 'Coral Reef Watch' : /OSTIA/.test(sstSrc) ? 'OSTIA' : '';
    el.style.display = '';
    el.innerHTML = `<b>${SAT === 'sst' ? `Satellite SST${sstName ? ` (${sstName})` : ''}` : SAT === 'sstw' ? 'WCOFS model SST' : SAT === 'ssta' ? 'SST anomaly (Coral Reef Watch, vs 1985–2012)' : SAT === 'ice' ? 'Sea ice concentration' : 'Satellite chlorophyll'}</b>${SAT === 'chl' ? ' (log scale)' : ''}` +
      `<div class="ramp">${cm.map(c => `<span style="background:${c}"></span>`).join('')}</div>` +
      (SAT === 'ice' ? `<div>0 → 100 %</div><div class="muted">open water (0 %) left clear</div>` : gs.map(g => { const r = g.sat[SAT].range; const f = x => (v.sign && x > 0 ? '+' : '') + x.toFixed(v.dig); return `<div>${esc(g.name)}: ${f(r[0])} → ${f(r[1])} ${v.unit}</div>`; }).join('')) +
      (SAT === 'chl' ? '<div class="muted">faint = interpolated under cloud</div>' : '');
  }

  // ---- gliders
  const list = document.getElementById('gliders');
  if (G.length) list.textContent = '';
  const bounds = L.latLngBounds([]);
  const TRACK_GAP_H = 24;
  G.forEach(g => {
    const tr = g.track, recent = Date.now() / 1000 - 7 * 86400;
    // a gap in the data (no positions for over TRACK_GAP_H hours) is left as a gap in the line
    const pieces = keep => { const out = []; let cur = [], last = null;
      tr.t.forEach((t, i) => { if (!keep(t)) return;
        if (last != null && t - last > TRACK_GAP_H * 3600 && cur.length) { out.push(cur); cur = []; }
        cur.push([tr.lat[i], tr.lon[i]]); last = t; });
      if (cur.length) out.push(cur); return out; };
    L.polyline(pieces(() => true), { color: '#7a7873', weight: 1.5, opacity: 0.7 }).addTo(tracks);
    L.polyline(pieces(t => t >= recent), { color: '#0b0b0b', weight: 2.5 }).addTo(tracks);
    const mk = L.circleMarker([g.lat, g.lon], { radius: 7, color: '#fff', weight: 2, fillColor: '#eb6834', fillOpacity: 1 }).addTo(map);
    mk.bindTooltip(g.name, { permanent: true, direction: 'right', offset: [8, 0] });
    mk.on('click', () => mk.bindPopup(popup(g)).openPopup());
    bounds.extend([g.lat, g.lon]);
    if (g.model) { const gr = g.model.grid; bounds.extend([gr.lat0, gr.lon0]); bounds.extend([gr.lat0 + gr.dlat * (gr.ny - 1), gr.lon0 + gr.dlon * (gr.nx - 1)]); }
    const b = document.createElement('button'); b.className = 'gl';
    const ageH = (Date.now() / 1000 - g.time) / 3600;
    b.innerHTML = `<b>${esc(g.name)}</b><small>Last fix ${fmtT(g.time)} (${ageH < 48 ? ageH.toFixed(0) + ' h' : (ageH / 24).toFixed(1) + ' days'} ago)` +
                  `${g.diveDepth ? ' · dives to ~' + g.diveDepth + ' m' : ''}</small>`;
    b.onclick = () => { map.setView([g.lat, g.lon], 9, { animate: false }); mk.bindPopup(popup(g)).openPopup(); };
    list.appendChild(b);
  });
  if (bounds.isValid()) map.fitBounds(bounds.pad(0.1));
  const wantG = new URLSearchParams(location.search).get('g');   // ?g=<deployment> zooms to that glider

  function popup(g) {
    let rows = `<tr><td>Last fix</td><td>${fmtT(g.time)}</td></tr><tr><td>Position</td><td>${g.lat.toFixed(4)}, ${g.lon.toFixed(4)}</td></tr>` +
               (g.diveDepth ? `<tr><td>Dive depth</td><td>~${g.diveDepth} m (recent dives)</td></tr>` : '');
    const di = +dayEl.value;
    if (g.model || g.wcofs) rows += `<tr><td colspan="2" style="padding-top:6px;color:inherit"><b>Model, ${esc(dayText(di))}</b></td></tr>`;
    // selected model first, then the other one for comparison
    [KEY, KEY === 'model' ? 'wcofs' : 'model'].forEach(k => {
      const m = g[k]; if (!m) return;
      const day = dayOf(m, di);
      if (!day) { rows += `<tr><td>${KEYS[k]}</td><td>no data for this day</td></tr>`; return; }
      const D = Math.min(+depthEl.value, m.maxDepth), col = D2 => meanCol(day.colU, day.colV, weights(m, D2), D2);
      rows += `<tr><td colspan="2" style="color:#52514e;padding-top:3px">${KEYS[k]}</td></tr>` +
              `<tr><td>Surface</td><td>${fmtCur(col(0))}</td></tr>` +
              `<tr><td>0–${D} m</td><td>${fmtCur(col(D))}</td></tr>` +
              (g.diveDepth ? `<tr><td>0–${m.maxDepth} m (dive)</td><td>${fmtCur(col(m.maxDepth))}</td></tr>` : '');
    });
    if (g.hfr) {
      const gr = g.hfr.grid, r = Math.round((g.lat - gr.lat0) / gr.dlat), q = Math.round((g.lon - gr.lon0) / gr.dlon);
      const c = r >= 0 && r < gr.ny && q >= 0 && q < gr.nx ? r * gr.nx + q : -1;
      rows += `<tr><td colspan="2" style="padding-top:6px;color:inherit"><b>HF radar, last 24 h</b></td></tr>` +
              `<tr><td>Surface</td><td>${c >= 0 ? fmtCur([gr.u[c], gr.v[c]]) : '—'}</td></tr>`;
    }
    if (g.sat || g.surface) {
      const date = satDayEl.value, s = (g.surface || {})[date] || {};
      rows += `<tr><td colspan="2" style="padding-top:6px;color:inherit"><b>Satellite vs glider, ${date ? esc(fmtDate(date)) : '—'}</b></td></tr>`;
      const sd = satDay(g, 'sst'), ad = satDay(g, 'ssta'), wd = satDay(g, 'sstw'), cd = satDay(g, 'chl'), id = satDay(g, 'ice');
      const at = (d, v) => !d || !d.atGlider ? '—' : `${SATV[v].sign && d.atGlider.v > 0 ? '+' : ''}${d.atGlider.v.toFixed(SATV[v].dig)}` +
        (d.atGlider.err != null ? ` ± ${d.atGlider.err.toFixed(1)}` : '') + ` ${SATV[v].unit}` +
        (d.atGlider.observed === true ? ' (observed)' : d.atGlider.observed === false ? ' (interpolated, no clear view)' : '') +
        (d.atGlider.fromGlider ? '' : ' <span class="muted">at latest fix</span>');
      rows += `<tr><td>SST, satellite</td><td>${at(sd, 'sst')}</td></tr>` +
              (g.sat && g.sat.ssta ? `<tr><td>SST anomaly, satellite</td><td>${at(ad, 'ssta')}</td></tr>` : '') +
              (g.sat && g.sat.sstw ? `<tr><td>SST, WCOFS model</td><td>${at(wd, 'sstw')}</td></tr>` : '') +
              `<tr><td>Glider 0–${s.Tdepth || 5} m</td><td>${s.T != null ? s.T.toFixed(1) + ' °C' : '—'}${s.nProfiles ? ` <span class="muted">${s.nProfiles} profiles</span>` : ''}</td></tr>` +
              `<tr><td>Chl, satellite</td><td>${at(cd, 'chl')}</td></tr>` +
              `<tr><td>Glider 0–10 m, night</td><td>${s.chl != null ? s.chl.toFixed(2) + ' mg m⁻³' : s.nProfiles ? (s.nNight ? '—' : 'no night profiles') : '—'}${s.nNight ? ` <span class="muted">${s.nNight} profiles</span>` : ''}</td></tr>` +
              (g.sat && g.sat.ice ? `<tr><td>Sea ice, satellite</td><td>${at(id, 'ice')}</td></tr>` : '');
    }
    if (g.dac) {
      const d = g.dac, n = d.u ? d.u.length - 1 : -1;
      rows += `<tr><td colspan="2" style="padding-top:6px;color:inherit"><b>Glider-measured, depth-averaged</b></td></tr>` +
              (n >= 0 ? `<tr><td>Last dive</td><td>${fmtCur([d.u[n], d.v[n]])}</td></tr><tr><td></td><td class="muted">${fmtT(d.t[n])}; compare with the model 0–dive mean</td></tr>`
                      : `<tr><td></td><td>not shown: ${esc(d.reason || 'no data')}</td></tr>`);
    }
    return `<div class="pop"><b>${esc(g.name)}</b><table>${rows}</table></div>`;
  }

  // ---- legend
  const legend = L.control({ position: 'bottomright' });
  legend.onAdd = () => {
    const d = L.DomUtil.create('div', 'legend');
    d.innerHTML = `<b>Model current</b><div class="ramp">${RAMP.map(c => `<span style="background:${c}"></span>`).join('')}</div>` +
      `<div class="ticks"><span>0</span><span>${(MAXS / 2).toFixed(1)}</span><span>${MAXS}+ m/s</span></div>` +
      `<div><span style="color:${HFR_COLOR};font-weight:700">→</span> HF radar (observed)</div>` +
      `<div><span style="color:${DAC_COLOR};font-weight:700">→</span> glider-measured, depth-averaged</div>` +
      `<div><span style="display:inline-block;width:16px;height:3px;background:#0b0b0b;vertical-align:middle"></span> last 7 days of track (breaks where no data for over a day)</div>`;
    return d;
  };
  legend.addTo(map);

  // ---- SIO Spray gliders (CUGN, Line 90), off by default; only the part inshore of the cut is drawn
  const SP = C.spray || null, SPRAY_COLOR = '#0f7b7b';
  const sprayLayer = L.layerGroup();
  const sprayIcon = L.divIcon({ className: '', iconSize: [14, 14], iconAnchor: [7, 7],
    html: `<div style="width:10px;height:10px;margin:2px;background:${SPRAY_COLOR};border:2px solid #fff;transform:rotate(45deg);box-shadow:0 0 0 1px ${SPRAY_COLOR}"></div>` });
  function sprayPopup(s) {
    const li = s.lastIn;
    return `<b>${esc(s.name)}</b> <span class="muted">SIO Spray, not an ESD glider</span><table>` +
      `<tr><td>Last fix</td><td>${fmtT(s.time)}</td></tr><tr><td>Position</td><td>${s.lat.toFixed(4)}, ${s.lon.toFixed(4)}</td></tr>` +
      (li ? `<tr><td>Latest profile in box</td><td>${fmtT(li.time)}</td></tr>` +
            `<tr><td>0–10 m temperature</td><td>${li.T != null ? li.T.toFixed(2) + ' °C' : '—'}</td></tr>` +
            `<tr><td>0–10 m salinity</td><td>${li.S != null ? li.S.toFixed(2) : '—'}</td></tr>` : '') +
      `</table><div class="muted">California Underwater Glider Network (Scripps). <a href="${s.url}" target="_blank">Real-time data on the Glider DAC</a></div>`;
  }
  function drawSpray() {
    sprayLayer.clearLayers();
    const note = document.getElementById('sprayNote');
    if (!SP) { note.textContent = 'Spray data not available in this build.'; return; }
    const b = SP.box;
    L.rectangle([[b[0], b[2]], [b[1], b[3]]], { color: SPRAY_COLOR, weight: 1, dashArray: '4 4', fill: false, interactive: false }).addTo(sprayLayer);
    const lines = [];
    SP.gliders.forEach(s => {
      s.segments.forEach(seg => L.polyline(seg, { color: SPRAY_COLOR, weight: 2.5, dashArray: '6 4' }).addTo(sprayLayer));
      if (s.lat == null) { lines.push(`${esc(s.name)}: ${esc(s.reason || 'no data')}`); return; }
      const ageH = (Date.now() / 1000 - s.time) / 3600, age = ageH < 48 ? ageH.toFixed(0) + ' h' : (ageH / 24).toFixed(1) + ' days';
      if (s.inBox) {
        const mk = L.marker([s.lat, s.lon], { icon: sprayIcon }).addTo(sprayLayer);
        mk.bindTooltip(s.name, { permanent: true, direction: 'right', offset: [8, 0] });
        mk.bindPopup(sprayPopup(s));
        lines.push(`${esc(s.name)}: last fix ${age} ago`);
      } else {
        lines.push(`${esc(s.name)}: offshore of the cut (last fix ${Math.abs(s.lon).toFixed(2)}°W, ${age} ago)` +
                   (s.segments.length ? '; its track inside the box is shown' : ''));
      }
    });
    note.innerHTML = (lines.length ? lines.join('<br>') : 'No Spray glider out on this part of Line 90.') +
      `<br>Dashed box: the part of Line 90 shown (to ${Math.abs(b[2])}°W). Last ${SP.trackDays} days of track.`;
  }
  document.getElementById('sOn').onchange = e => { if (e.target.checked) { drawSpray(); sprayLayer.addTo(map);
    if (SP) { const b = SP.box, v = map.getBounds(), bb = L.latLngBounds([[b[0], b[2]], [b[1], b[3]]]); if (!v.contains(bb)) map.fitBounds(v.extend(bb), { padding: [10, 10] }); } } else { map.removeLayer(sprayLayer); document.getElementById('sprayNote').textContent = ''; } };

  // ---- sources
  const src = [];
  if (anyM('model')) { const m = anyM('model').model; src.push(`Model: <a href="${m.doi}" target="_blank">${esc(m.source)}</a>, run of ${esc(m.today)}.`); }
  if (anyM('wcofs')) { const m = anyM('wcofs').wcofs; src.push(`Model: <a href="${m.doi}" target="_blank">${esc(m.source)}</a>, run of ${esc(m.run)}.`); }
  if (G.some(g => g.hfr)) src.push(`Observed: ${esc(G.find(g => g.hfr).hfr.source)}.`);
  { const ok = G.filter(g => g.dac && g.dac.status === 'ok'), srcs = [...new Set(ok.map(g => g.dac.source || 'u and v from each real-time dataset on the IOOS Glider DAC'))];
    if (srcs.length) src.push('Glider-measured: ' + srcs.map(esc).join('; ') + '.'); }
  ['sst', 'ssta', 'sstw', 'chl', 'ice'].forEach(v => { const g = G.find(g => g.sat && g.sat[v]); if (g) src.push(`${v === 'sstw' ? 'Model SST' : v === 'ice' ? 'Sea ice' : v === 'ssta' ? 'SST anomaly' : 'Satellite'}: <a href="${g.sat[v].url}" target="_blank">${esc(g.sat[v].source)}</a>.`); });
  if (SP) src.push(`Other gliders: <a href="${SP.url}" target="_blank">${esc(SP.source)}</a> (<a href="${SP.doi}" target="_blank">Rudnick 2016</a>).`);
  if (C.made) src.push(`Updated ${esc(C.made)} by the site build.`);
  document.getElementById('sources').innerHTML = src.join('<br>');

  dayEl.oninput = depthEl.oninput = drawModel;
  document.getElementById('mOn').onchange = drawModel;
  document.getElementById('hOn').onchange = drawHfr;
  document.getElementById('dOn').onchange = drawDac;
  document.querySelectorAll('input[name=sat]').forEach(r => r.onchange = () => { SAT = r.value; fillSatDays(); drawSat(); });
  satDayEl.onchange = drawSat;
  document.getElementById('tOn').onchange = e => e.target.checked ? tracks.addTo(map) : map.removeLayer(tracks);
  if (!models.length) { document.getElementById('dayLabel').textContent = 'no model data'; document.getElementById('depthLabel').textContent = '—'; }
  fillSatDays(); drawModel(); drawHfr(); drawDac(); drawSat();
  if (wantG) { const k = G.findIndex(g => g.name === wantG); if (k >= 0) list.children[k].click(); }
})();
</script>
</body></html>
"""


def write_map(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    import json
    from fetch_satellite import CMAPS
    (out / "index.html").write_text(HTML.replace("__CMAPS__", json.dumps(CMAPS)), encoding="utf-8")
