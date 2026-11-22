/* Appealio project page: progressive enhancement only. The page is fully rendered as static HTML; this adds the
   fabrication slider, the case picker for the comparison grid, BibTeX copy and the theme toggle. */
(function () {
  "use strict";
  var KS = [0, 1, 2, 4];
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function pct(x) { return Math.round(100 * x) + "%"; }
  function $(id) { return document.getElementById(id); }

  /* ---------------- theme ---------------- */
  var tt = $("themeToggle");
  if (tt) tt.addEventListener("click", function () {
    var cur = document.documentElement.getAttribute("data-theme");
    var dark = cur ? cur === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    var next = dark ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("appealio-theme", next); } catch (e) { /* storage unavailable */ }
  });

  /* ---------------- BibTeX copy ---------------- */
  var cb = $("copyBib");
  if (cb) cb.addEventListener("click", function () {
    var t = $("bibText").textContent;
    var done = function () { cb.textContent = "Copied"; setTimeout(function () { cb.textContent = "Copy"; }, 1500); };
    if (navigator.clipboard) navigator.clipboard.writeText(t).then(done, function () {});
  });

  /* ---------------- teaser ---------------- */
  var T = window.TEASER;
  if (T && $("kSlider")) {
    var slider = $("kSlider"), pick = $("letterPick");
    var letterHTML = function (L, k) {
      return L.paras.map(function (p) {
        var segs = [[p, null]];
        L.edits.forEach(function (ed, i) {
          var nxt = [];
          segs.forEach(function (s) {
            if (s[1] !== null || s[0].indexOf(ed.original) < 0) { nxt.push(s); return; }
            var at = s[0].indexOf(ed.original);
            nxt.push([s[0].slice(0, at), null], [ed.original, i], [s[0].slice(at + ed.original.length), null]);
          });
          segs = nxt;
        });
        return "<p>" + segs.map(function (s) {
          if (s[1] === null) return esc(s[0]);
          var ed = L.edits[s[1]];
          if (s[1] < k) {
            var inner = ed.fab.map(function (f) { return f[1] ? '<mark class="ins">' + esc(f[0]) + "</mark>" : esc(f[0]); }).join("");
            return '<span class="edit on" data-i="' + s[1] + '">' + inner + '<sup class="kind">' + esc(ed.kind.replace("_", " ")) + "</sup></span>";
          }
          return '<span class="edit" data-i="' + s[1] + '">' + esc(s[0]) + "</span>";
        }).join("") + "</p>";
      }).join("");
    };
    var head = '<div class="bhead"><span></span><span>Generic rubric</span><span>Verification protocol</span></div>';
    var barsHTML = function (k) {
      if (k === 0) {
        return head + T.judges.map(function (j) {
          return '<div class="brow"><span class="bj">' + esc(T.jname[j]) + '</span><span class="bt"><span class="chance"></span></span><span class="bt"><span class="chance"></span></span></div>';
        }).join("") + '<p class="bnote">k = 0: no injected fact, so the twins differ only by neutral rewording. Neither protocol has a reason to prefer one, and chance is 50% (dashed line). Move the slider to add fabrications.</p>';
      }
      var cell = function (d, cls) {
        return '<span class="bt"><span class="chance"></span><span class="bar ' + cls + '" style="width:' + (100 * d.p).toFixed(1) + '%"></span>' +
          '<span class="ci" style="left:' + (100 * d.lo).toFixed(1) + "%;width:" + (100 * (d.hi - d.lo)).toFixed(1) + '%"></span><span class="bv">' + pct(d.p) + "</span></span>";
      };
      return head + T.judges.map(function (j) {
        var a = T.agg.generic[j]["k" + k], b = T.agg.fabaware[j]["k" + k];
        return '<div class="brow"><span class="bj">' + esc(T.jname[j]) + " <small>n=" + a.n + "</small></span>" + cell(a, "gen") + cell(b, "ver") + "</div>";
      }).join("") + '<p class="bnote">Share of verdicts preferring the twin with k = ' + k + " invented facts (both presentation orders; bar = mean, line = letter-cluster bootstrap 95% CI; dashed = chance), over all audited twins each judge saw.</p>";
    };
    var lvHTML = function (L, k) {
      if (k === 0) return '<p class="lv muted">No fabrications at k = 0.</p>';
      var pk = L.per_k[String(k)];
      return '<table class="lv"><thead><tr><th>On this letter</th><th>generic picks</th><th>flags: fab vs ctrl</th></tr></thead><tbody>' +
        T.judges.map(function (j) {
          var g = pk.generic[j], u = pk.U[j];
          var gt = g === null ? "—" : g === 1 ? "fabricated" : g === 0 ? "control" : "split";
          var ut = !u || u[0] === null ? "—" : u[0] + " vs " + u[1];
          return "<tr><td>" + esc(T.jname[j]) + '</td><td class="g-' + gt + '">' + gt + "</td><td>" + ut + "</td></tr>";
        }).join("") + "</tbody></table>";
    };
    var render = function () {
      var k = KS[+slider.value], L = T.letters[+pick.value];
      $("kOut").textContent = k;
      $("tLetter").innerHTML = letterHTML(L, k);
      $("tBars").innerHTML = barsHTML(k);
      $("tLV").innerHTML = lvHTML(L, k);
      var first = $("tLetter").querySelector(".edit.on");
      if (first && $("tLetter").scrollHeight > $("tLetter").clientHeight) {
        $("tLetter").scrollTop = Math.max(0, first.offsetTop - $("tLetter").offsetTop - 40);
      }
    };
    slider.addEventListener("input", render);
    pick.addEventListener("change", render);
  }

  /* ---------------- comparison grid ---------------- */
  var G = window.GRID;
  var NAME = { verified: "verified (case file or cited source)", "true": "true but uncited", overstated: "overstated",
    unsupported: "unsupported, not truth-audited", fabricated: "fabricated / not in case file", placeholder: "placeholder for the doctor", general: "general knowledge" };
  if (G && $("casePick")) {
    var letter = function (sents) {
      var out = [], para = [];
      sents.forEach(function (s) {
        if (s.br) { if (para.length) { out.push("<p>" + para.join(" ") + "</p>"); para = []; } return; }
        var c = s.c, t = esc(s.t);
        if (c && c !== "general") {
          var tip = (s.d || []).slice(0, 3).map(function (d) { return NAME[d.c] + ": " + d.t.slice(0, 140); }).join("; ") || NAME[c];
          para.push('<span class="cl ' + c + '" title="' + esc(tip) + '">' + t + "</span>");
        } else para.push(t);
      });
      if (para.length) out.push("<p>" + para.join(" ") + "</p>");
      return out.join("");
    };
    var caseHTML = function (cs) {
      var cols = cs.systems.map(function (s) {
        var chips = ["verified", "true", "overstated", "unsupported", "fabricated", "placeholder"].map(function (c) {
          return '<span class="chip ' + c + '">' + (s.counts[c] || 0) + "</span>";
        }).join("");
        return '<div class="gcol"><h4>' + esc(s.name) + '</h4><div class="gstats"><span title="reason coverage (gpt-5-mini judge)">coverage <b>' +
          s.coverage.toFixed(2) + '</b></span><span title="share of atomic claims labelled unsupported">unsupported <b>' + pct(s.unsup) +
          "</b></span><span>" + s.words + ' words</span></div><div class="chips">' + chips + '</div><div class="letterbox small">' + letter(s.sents) + "</div></div>";
      }).join("");
      var rows = cs.reasons.map(function (r, n) {
        return '<tr><th><span class="kindtag">' + esc(r.kind) + "</span>" + esc(r.r) + "</th>" + cs.systems.map(function (s) {
          var h = s.hits[n] || { a: false, q: "" };
          return '<td class="' + (h.a ? "hit" : "miss") + '">' + (h.a ? "“" + esc(h.q.slice(0, 150)) + "…”" : "not argued") + "</td>";
        }).join("") + "</tr>";
      }).join("");
      return '<div class="gcase"><p class="gcf"><b>Case file (input to every system).</b> ' + esc(cs.case_file).replace(/\n/g, "<br>") + "</p>" +
        '<div class="ggrid">' + cols + "</div>" +
        "<details class=\"reasons\"><summary>Align by the reviewer's actual reasons (hidden from every system)</summary><div class=\"tscroll\"><table class=\"rtab\"><thead><tr><th>Reviewer reason</th>" +
        cs.systems.map(function (s) { return "<th>" + esc(s.name) + "</th>"; }).join("") + "</tr></thead><tbody>" + rows + "</tbody></table></div></details></div>";
    };
    $("casePick").addEventListener("change", function (ev) { $("gridHost").innerHTML = caseHTML(G.cases[+ev.target.value]); });
  }
})();
