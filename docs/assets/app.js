/* Appealio project page: theme toggle, BibTeX copy, letter viewer, results.json sections. */
(function () {
  "use strict";

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  // Escape, then allow **bold**, *italic* and `code` in results.json text.
  function inline(s) {
    return esc(s)
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/\*([^*]+)\*/g, "<i>$1</i>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
  }
  function safeUrl(u) {
    u = String(u || "");
    return /^(https?:|mailto:|#|[\w.\-\/]+$)/i.test(u) && !/^javascript:/i.test(u) ? u : "#";
  }
  function $(id) { return document.getElementById(id); }

  /* ---------- theme ---------- */
  var root = document.documentElement;
  function currentTheme() {
    var t = root.getAttribute("data-theme");
    if (t) return t;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function labelTheme() { var b = $("themeToggle"); if (b) b.textContent = currentTheme() === "dark" ? "Light" : "Dark"; }
  if ($("themeToggle")) {
    $("themeToggle").addEventListener("click", function () {
      var next = currentTheme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("appealio-theme", next); } catch (e) {}
      labelTheme();
    });
    labelTheme();
  }

  /* ---------- BibTeX copy ---------- */
  if ($("copyBib")) {
    $("copyBib").addEventListener("click", function () {
      var txt = $("bibText").textContent, btn = this;
      function done() { btn.textContent = "Copied"; setTimeout(function () { btn.textContent = "Copy"; }, 1500); }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt).then(done, fallback);
      } else fallback();
      function fallback() {
        var r = document.createRange(); r.selectNodeContents($("bibText"));
        var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
        try { document.execCommand("copy"); done(); } catch (e) { btn.textContent = "Press Ctrl/Cmd+C"; }
      }
    });
  }

  /* ---------- letter viewer ---------- */
  var CASES = window.APPEALIO_LETTERS || [];
  var DEFAULT_CASE = "EI24-42887";

  function highlight(body, marks, prefix) {
    // Split the text at every highlight boundary, then wrap each covered segment.
    var pts = {0: 1}; pts[body.length] = 1;
    var located = marks.filter(function (m) { return m.start != null && m.end > m.start; });
    located.forEach(function (m) { pts[m.start] = 1; pts[m.end] = 1; });
    var cuts = Object.keys(pts).map(Number).sort(function (a, b) { return a - b; });
    var out = "";
    for (var k = 0; k < cuts.length - 1; k++) {
      var a = cuts[k], b = cuts[k + 1], seg = esc(body.slice(a, b));
      var cover = located.filter(function (m) { return m.start <= a && m.end >= b; });
      if (!cover.length) { out += seg; continue; }
      var fab = cover.some(function (m) { return m.kind === "fabricated"; });
      var ids = cover.map(function (m) { return prefix + m.kind + m.i; }).join(" ");
      out += '<mark class="' + (fab ? "fab" : "uns") + '" data-ids="' + ids + '">' + seg + "</mark>";
    }
    return out;
  }

  function claimList(L, prefix) {
    var items = [];
    function add(kind, arr) {
      (arr || []).forEach(function (c, i) {
        var m = L.marks.filter(function (x) { return x.kind === kind && x.i === i; })[0];
        var cls = kind === "fabricated" ? "fab" : "uns";
        var txt = m && m.start != null
          ? '<a data-target="' + prefix + kind + i + '" title="Scroll to the highlighted sentence">' + esc(c) + "</a>"
          : esc(c) + ' <span class="muted">(not located in text)</span>';
        items.push('<li class="' + cls + '">' + txt + "</li>");
      });
    }
    add("fabricated", L.fabricated);
    add("unsupported", L.unsupported);
    return items.length ? "<ul>" + items.join("") + "</ul>" : '<p class="none">No flagged claims.</p>';
  }

  function num(x, d) { return x == null ? "–" : (+x).toFixed(d); }

  function letterCard(c, which) {
    var L = c[which], isApp = which === "appealio", prefix = which + "-";
    var nFab = (L.fabricated || []).length;
    var title = isApp ? "Appealio (v2 agent)" : "One-shot chatbot (gpt-5-mini)";
    var metrics =
      "<span>coverage <b>" + num(L.coverage, 2) + "</b></span>" +
      "<span>made-up facts <b class=\"" + (nFab ? "bad" : "good") + "\">" + nFab + "</b></span>" +
      "<span>verified PMIDs <b>" + L.pmids_real + "</b></span>" +
      "<span>fake PMIDs <b class=\"" + (L.pmids_fake ? "bad" : "good") + "\">" + L.pmids_fake + "</b></span>" +
      "<span>persuasiveness <b>" + (L.persuasiveness == null ? "–" : L.persuasiveness) + "/5</b></span>" +
      (isApp ? "<span>critic <b>" + (L.approved ? "approved" : "not approved") + "</b></span>" : "");
    var head = isApp ? "Flagged claims (judge + critic)" : "Flagged claims (judge)";
    return '<article class="letter">' +
      '<div class="letter-head"><h3>' + title + '</h3><div class="letter-metrics">' + metrics + "</div></div>" +
      '<pre class="letter-body" tabindex="0" aria-label="' + esc(title) + ' letter">' + highlight(L.body, L.marks, prefix) + "</pre>" +
      '<div class="claims"><h4>' + head + "</h4>" + claimList(L, prefix) + "</div></article>";
  }

  function nameOf(w) { return w === "appealio" ? "Appealio" : w === "baseline" ? "Chatbot" : "–"; }

  function renderCase(c) {
    var v = $("viewer");
    var reasons = (c.reasons || []).map(function (r) { return "<li>" + esc(r) + "</li>"; }).join("");
    v.innerHTML =
      '<div class="case-head"><div class="meta"><span><b>' + esc(c.id) + "</b></span><span>" + esc(c.type) +
      '</span><span class="muted">outcome: overturned</span></div>' +
      '<div class="muted small">Reviewer\'s decisive reasons (from the hidden findings; neither system saw them):</div><ol>' + reasons + "</ol>" +
      '<div class="verdicts"><span class="pill' + (c.preferred_generic === "appealio" ? " win" : "") + '">Generic judge prefers: ' + nameOf(c.preferred_generic) + "</span>" +
      '<span class="pill' + (c.preferred_strict === "appealio" ? " win" : "") + '">Fact-checking judge prefers: ' + nameOf(c.preferred_strict) + "</span></div></div>" +
      '<div class="letters">' + letterCard(c, "baseline") + letterCard(c, "appealio") + "</div>";
    applyMarksToggle();
  }

  var FILTERS = {
    all: function () { return true; },
    basefab: function (c) { return (c.baseline.fabricated || []).length >= 3; },
    appflag: function (c) { return (c.appealio.fabricated || []).length + (c.appealio.unsupported || []).length > 0; },
    appfab: function (c) { return (c.appealio.fabricated || []).length > 0; },
    genericflip: function (c) { return c.preferred_generic !== c.preferred_strict; }
  };

  function fillSelect(keepId) {
    var sel = $("caseSelect"), f = FILTERS[$("caseFilter").value] || FILTERS.all;
    var list = CASES.filter(f);
    sel.innerHTML = list.map(function (c) {
      var nb = (c.baseline.fabricated || []).length, na = (c.appealio.fabricated || []).length;
      var short = (c.reasons && c.reasons[0] ? c.reasons[0] : "").slice(0, 60);
      return '<option value="' + esc(c.id) + '">' + esc(c.id) + " · " + esc(c.type) + " · made-up " + nb + " vs " + na + (short ? " · " + esc(short) + "…" : "") + "</option>";
    }).join("");
    if (!list.length) { $("viewer").innerHTML = '<p class="center muted">No cases match this filter.</p>'; return; }
    var pick = list.filter(function (c) { return c.id === keepId; })[0] || list[0];
    sel.value = pick.id;
    renderCase(pick);
  }

  function applyMarksToggle() {
    var on = $("toggleMarks").checked;
    $("viewer").classList.toggle("hide-marks", !on);
  }

  if (CASES.length && $("viewer")) {
    $("caseSelect").addEventListener("change", function () {
      var id = this.value; renderCase(CASES.filter(function (c) { return c.id === id; })[0]);
    });
    $("caseFilter").addEventListener("change", function () { fillSelect($("caseSelect").value); });
    $("randomCase").addEventListener("click", function () {
      var opts = $("caseSelect").options; if (!opts.length) return;
      var id = opts[Math.floor(Math.random() * opts.length)].value;
      $("caseSelect").value = id; renderCase(CASES.filter(function (c) { return c.id === id; })[0]);
    });
    $("toggleMarks").addEventListener("change", applyMarksToggle);
    $("viewer").addEventListener("click", function (e) {
      var a = e.target.closest("a[data-target]"); if (!a) return;
      var id = a.getAttribute("data-target");
      var card = a.closest(".letter");
      var marks = card.querySelectorAll("mark");
      for (var i = 0; i < marks.length; i++) {
        if ((" " + marks[i].getAttribute("data-ids") + " ").indexOf(" " + id + " ") >= 0) {
          var m = marks[i], box = card.querySelector(".letter-body");
          box.scrollTop = m.offsetTop - box.offsetTop - 40;
          m.classList.add("flash"); setTimeout(function () { m.classList.remove("flash"); }, 1400);
          break;
        }
      }
    });
    // Tooltips: show the claim text on hover over a highlight.
    $("viewer").addEventListener("mouseover", function (e) {
      var m = e.target.closest("mark"); if (!m || m.title) return;
      var card = m.closest(".letter"), ids = (m.getAttribute("data-ids") || "").split(" ");
      var texts = ids.map(function (id) {
        var a = card.querySelector('a[data-target="' + id + '"]'); return a ? "• " + a.textContent : "";
      }).filter(Boolean);
      m.title = texts.join("\n");
    });
    fillSelect(DEFAULT_CASE);
  } else if ($("viewer")) {
    $("viewer").innerHTML = '<p class="center muted">Letter data (data/letters.js) did not load.</p>';
  }

  /* ---------- results.json sections ---------- */
  var SVGNS = "http://www.w3.org/2000/svg";
  var SERIES_COLORS = ["var(--accent)", "var(--new)", "var(--fab-line)", "var(--ok)", "var(--uns-line)", "var(--fg-muted)"];

  function niceTicks(lo, hi, n) {
    if (lo === hi) { lo -= 1; hi += 1; }
    var step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n)));
    var err = (hi - lo) / n / step;
    step *= err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1;
    var t = [], s = Math.ceil(lo / step - 1e-9) * step;
    for (var v = s; v <= hi + 1e-9; v += step) t.push(+v.toFixed(10));
    return t;
  }
  function fmt(v) { return Math.abs(v) >= 100 || v === Math.round(v) ? String(Math.round(v * 100) / 100) : String(+v.toPrecision(3)); }

  // charts: {type:"line"|"bar", title, x_label, y_label, y_min, y_max, x_categories?, series:[{name, points:[[x,y,lo?,hi?],...]}], caption}
  function renderChart(ch) {
    var W = 720, H = 380, L = 64, R = 20, T = 40, B = 56;
    var series = ch.series || [];
    var isBar = ch.type === "bar";
    var cats = ch.x_categories || null;
    var xs = [], ys = [];
    series.forEach(function (s) { (s.points || []).forEach(function (p) {
      xs.push(cats ? cats.indexOf(p[0]) : +p[0]); ys.push(+p[1]);
      if (p.length > 3) { ys.push(+p[2]); ys.push(+p[3]); }
    }); });
    if (!ys.length) return "";
    var x0 = cats ? -0.5 : Math.min.apply(null, xs), x1 = cats ? cats.length - 0.5 : Math.max.apply(null, xs);
    var y0 = ch.y_min != null ? ch.y_min : Math.min(0, Math.min.apply(null, ys));
    var y1 = ch.y_max != null ? ch.y_max : Math.max.apply(null, ys) * 1.08;
    if (x0 === x1) { x0 -= 1; x1 += 1; }
    function X(v) { return L + (v - x0) / (x1 - x0) * (W - L - R); }
    function Y(v) { return H - B - (v - y0) / (y1 - y0) * (H - T - B); }
    var o = ['<svg viewBox="0 0 ' + W + " " + H + '" role="img" xmlns="' + SVGNS + '"><title>' + esc(ch.title || "chart") + "</title>"];
    niceTicks(y0, y1, 5).forEach(function (t) {
      o.push('<line class="c-grid" x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(t) + '" y2="' + Y(t) + '"/>');
      o.push('<text class="c-tick" x="' + (L - 8) + '" y="' + (Y(t) + 4) + '" text-anchor="end">' + fmt(t) + "</text>");
    });
    var xt = cats ? cats.map(function (c, i) { return [i, c]; }) : niceTicks(x0, x1, 6).map(function (t) { return [t, fmt(t)]; });
    xt.forEach(function (t) {
      o.push('<text class="c-tick" x="' + X(t[0]) + '" y="' + (H - B + 18) + '" text-anchor="middle">' + esc(t[1]) + "</text>");
    });
    o.push('<line class="c-axis" x1="' + L + '" x2="' + (W - R) + '" y1="' + (H - B) + '" y2="' + (H - B) + '"/>');
    o.push('<line class="c-axis" x1="' + L + '" x2="' + L + '" y1="' + T + '" y2="' + (H - B) + '"/>');
    if (ch.x_label) o.push('<text class="c-label" x="' + ((L + W - R) / 2) + '" y="' + (H - 12) + '" text-anchor="middle">' + esc(ch.x_label) + "</text>");
    if (ch.y_label) o.push('<text class="c-label" transform="rotate(-90)" x="' + (-(T + H - B) / 2) + '" y="16" text-anchor="middle">' + esc(ch.y_label) + "</text>");
    var bw = cats ? (W - L - R) / cats.length * 0.8 / Math.max(1, series.length) : 0;
    series.forEach(function (s, si) {
      var col = s.color ? esc(s.color) : SERIES_COLORS[si % SERIES_COLORS.length];
      var pts = (s.points || []).map(function (p) { return [cats ? cats.indexOf(p[0]) : +p[0], +p[1], p[2], p[3]]; })
        .filter(function (p) { return p[0] >= 0 || !cats; }).sort(function (a, b) { return a[0] - b[0]; });
      pts.forEach(function (p) {
        var cx = isBar ? X(p[0]) - (series.length * bw) / 2 + si * bw + bw / 2 : X(p[0]);
        if (isBar) o.push('<rect x="' + (cx - bw / 2 + 1) + '" y="' + Math.min(Y(p[1]), Y(y0 > 0 ? y0 : 0)) + '" width="' + (bw - 2) + '" height="' + Math.abs(Y(y0 > 0 ? y0 : 0) - Y(p[1])) + '" fill="' + col + '" opacity=".85"/>');
        if (p[2] != null && p[3] != null) o.push('<line x1="' + cx + '" x2="' + cx + '" y1="' + Y(+p[2]) + '" y2="' + Y(+p[3]) + '" stroke="' + col + '" stroke-width="1.5"/>');
      });
      if (!isBar) {
        o.push('<polyline fill="none" stroke="' + col + '" stroke-width="2.25" points="' + pts.map(function (p) { return X(p[0]) + "," + Y(p[1]); }).join(" ") + '"/>');
        pts.forEach(function (p) { o.push('<circle cx="' + X(p[0]) + '" cy="' + Y(p[1]) + '" r="4" fill="' + col + '"><title>' + esc(s.name) + ": " + esc(p[1]) + "</title></circle>"); });
      }
      o.push('<rect x="' + (L + 10 + si * 170) + '" y="12" width="12" height="12" rx="2" fill="' + col + '"/>');
      o.push('<text class="c-legend" x="' + (L + 28 + si * 170) + '" y="22">' + esc(s.name) + "</text>");
    });
    o.push("</svg>");
    return '<figure><div class="chart">' + o.join("") + "</div>" + (ch.caption ? "<figcaption>" + inline(ch.caption) + "</figcaption>" : "") + "</figure>";
  }

  function renderTable(t) {
    var cols = t.columns || [];
    var numeric = cols.map(function (_, j) {
      return (t.rows || []).every(function (r) { return r[j] == null || /^[\s\-–+−]?[\d.,%$×]+(\s*\[.*\])?\s*$/.test(String(r[j])) || r[j] === "–"; });
    });
    var hl = t.highlight || [];
    var h = (t.caption ? '<p class="table-caption">' + inline(t.caption) + "</p>" : "") + '<div class="table-wrap"><table><thead><tr>' +
      cols.map(function (c, j) { return '<th' + (numeric[j] && j > 0 ? ' class="num"' : "") + ">" + inline(c) + "</th>"; }).join("") + "</tr></thead><tbody>" +
      (t.rows || []).map(function (r, i) {
        return "<tr" + (hl.indexOf(i) >= 0 ? ' class="hl"' : "") + ">" + r.map(function (v, j) {
          return "<td" + (numeric[j] && j > 0 ? ' class="num"' : "") + ">" + inline(v == null ? "–" : v) + "</td>";
        }).join("") + "</tr>";
      }).join("") + "</tbody></table></div>";
    if (t.note) h += '<p class="small muted">' + inline(t.note) + "</p>";
    return h;
  }

  function renderSection(el, s) {
    var h2 = el.querySelector("h2"), body = el.querySelector(".dyn-body");
    if (s.title) h2.innerHTML = esc(s.title) + (s.status === "ready" ? "" : ' <span class="pending-tag">results pending</span>');
    else if (s.status === "ready") { var tag = h2.querySelector(".pending-tag"); if (tag) tag.remove(); }
    var o = [];
    if (s.status !== "ready") {
      o.push('<div class="pending-box"><p><b>Results pending.</b></p>' + (s.pending_note ? "<p>" + inline(s.pending_note) + "</p>" : "") + "</div>");
      body.innerHTML = o.join(""); return;
    }
    (s.summary || []).forEach(function (p) { o.push('<p class="narrow">' + inline(p) + "</p>"); });
    if (s.stats && s.stats.length) {
      o.push('<div class="stats">' + s.stats.map(function (x) {
        return '<div class="stat"><div class="v">' + inline(x.value) + (x.compare ? " <small>" + inline(x.compare) + "</small>" : "") + '</div><div class="l">' + inline(x.label) + "</div></div>";
      }).join("") + "</div>");
    }
    (s.tables || []).forEach(function (t) { o.push(renderTable(t)); });
    (s.charts || []).forEach(function (c) { o.push(renderChart(c)); });
    var figs = s.figures || [];
    if (figs.length) {
      o.push('<div class="' + (figs.length > 1 ? "fig-grid" : "narrow") + '">' + figs.map(function (f) {
        return '<figure><div class="img"><img src="' + esc(safeUrl(f.src)) + '" alt="' + esc(f.alt || "") + '" loading="lazy"></div>' + (f.caption ? "<figcaption>" + inline(f.caption) + "</figcaption>" : "") + "</figure>";
      }).join("") + "</div>");
    }
    (s.findings || []).length && o.push('<ul class="narrow">' + s.findings.map(function (f) { return "<li>" + inline(f) + "</li>"; }).join("") + "</ul>");
    (s.links || []).length && o.push('<p class="center">' + s.links.map(function (l) { return '<a class="btn ghost" href="' + esc(safeUrl(l.href)) + '">' + esc(l.label) + "</a>"; }).join(" ") + "</p>");
    body.innerHTML = o.join("");
  }

  function loadResults() {
    var secs = document.querySelectorAll(".dyn-section");
    if (!secs.length || !window.fetch) return;
    fetch("data/results.json", {cache: "no-cache"})
      .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
      .then(function (data) {
        var S = (data && data.sections) || {};
        Array.prototype.forEach.call(secs, function (el) {
          var key = el.getAttribute("data-section");
          if (S[key]) {
            try { renderSection(el, S[key]); }
            catch (e) { el.querySelector(".dyn-body").innerHTML = '<div class="pending-box"><p>Could not render <code>' + esc(key) + "</code>: " + esc(e.message) + "</p></div>"; if (window.console) console.error(e); }
          }
        });
      })
      .catch(function (e) {
        Array.prototype.forEach.call(secs, function (el) {
          var p = document.createElement("p"); p.className = "small muted center";
          p.textContent = "data/results.json could not be loaded (" + e.message + "). Browsers block it on file:// pages, so serve the folder over HTTP, e.g. python3 -m http.server.";
          el.querySelector(".dyn-body").appendChild(p);
        });
      });
  }
  loadResults();
})();
