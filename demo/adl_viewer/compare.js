// Methods comparison page: reads data/compare.json (built by scripts/build_adl_compare.py) and draws
// the charts with D3. All number formatting and scales live in compare_core.js.
(function () {
  "use strict";
  var C = window.CompareCore;
  var $ = function (id) { return document.getElementById(id); };
  var tipEl = $("tip");

  // ---------------------------------------------------------------- helpers

  function showStatus(html) { var s = $("status"); s.innerHTML = html; s.hidden = false; }

  function tip(show, event, lines) {
    if (!show) { tipEl.hidden = true; return; }
    tipEl.innerHTML = "";
    lines.forEach(function (l) { var d = document.createElement("div"); d.textContent = l; tipEl.appendChild(d); });
    tipEl.hidden = false;
    var x = event.clientX + 14, y = event.clientY + 14, w = tipEl.offsetWidth, h = tipEl.offsetHeight;
    if (x + w > window.innerWidth - 6) x = event.clientX - w - 14;
    if (y + h > window.innerHeight - 6) y = event.clientY - h - 14;
    tipEl.style.left = Math.max(4, x) + "px"; tipEl.style.top = Math.max(4, y) + "px";
  }

  function text(id, s) { $(id).textContent = s; }

  function el(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html !== undefined) e.innerHTML = html;
    return e;
  }

  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  function chip(cls, label) { return '<span class="chip2 ' + cls + '">' + esc(label) + "</span>"; }

  function verdictChip(v) {
    var cls = C.verdictClass(v), raw = C.val(v);
    var label = raw === null || raw === undefined ? "not judged" : String(raw);
    return chip(raw === null || raw === undefined ? "neutral" : cls, label);
  }

  // Grouped vertical bar chart.
  // opts: groups [{label, bars [{label, value (number or {v,source}), cls, tip}]}], lines [{value, label}],
  //       unit, digits, min, max, height, labelBars (default true)
  function grouped(host, opts) {
    var W = 880, H = opts.height || 300, m = { t: 20, r: 120, b: 58, l: 50 };
    var iw = W - m.l - m.r, ih = H - m.t - m.b;
    var all = [];
    opts.groups.forEach(function (g) { g.bars.forEach(function (b) { all.push(C.val(b.value)); }); });
    var lineVals = (opts.lines || []).map(function (l) { return C.val(l.value); });
    var ymax = opts.max !== undefined ? opts.max : C.niceMax(all, lineVals);
    var ymin = opts.min !== undefined ? opts.min : C.niceMin(all);
    var svg = d3.select(host).append("svg").attr("viewBox", "0 0 " + W + " " + H).attr("role", "img");
    var g = svg.append("g").attr("transform", "translate(" + m.l + "," + m.t + ")");
    var y = d3.scaleLinear().domain([ymin, ymax]).range([ih, 0]);
    var x0 = d3.scaleBand().domain(opts.groups.map(function (d, i) { return i; })).range([0, iw]).paddingInner(0.22).paddingOuter(0.1);
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(5).tickSize(-iw).tickFormat(function (d) { return C.fmt(d, ymax <= 2 ? 1 : 0); }))
      .call(function (a) { a.select(".domain").remove(); a.selectAll("line").attr("stroke", "#ece9df"); });
    g.append("line").attr("x1", 0).attr("x2", iw).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", "#9aa0aa");
    opts.groups.forEach(function (grp, gi) {
      var gx = x0(gi), n = grp.bars.length;
      var x1 = d3.scaleBand().domain(d3.range(n)).range([0, x0.bandwidth()]).padding(n > 1 ? 0.12 : 0);
      var bw = Math.min(x1.bandwidth(), 64);
      var gg = g.append("g").attr("transform", "translate(" + gx + ",0)");
      grp.bars.forEach(function (b, bi) {
        var v = C.val(b.value), bx = x1(bi) + (x1.bandwidth() - bw) / 2;
        var cls = b.cls || "neutral";
        if (typeof v === "number" && isFinite(v)) {
          var top = y(Math.max(v, 0)), hgt = Math.max(1, Math.abs(y(v) - y(0)));
          gg.append("rect").attr("class", "bar " + cls).attr("x", bx).attr("y", top).attr("width", bw).attr("height", hgt).attr("rx", 2)
            .on("mousemove", function (ev) { tip(true, ev, b.tip || C.tipText(b.label || grp.label, b.value, opts.unit, /^(pass|fail|review)$/.test(b.cls) ? b.cls : null, opts.digits)); })
            .on("mouseleave", function () { tip(false); });
          gg.append("text").attr("class", "vlabel").attr("x", bx + bw / 2).attr("text-anchor", "middle")
            .attr("y", v >= 0 ? top - 4 : top + hgt + 12).text(C.fmt(v, opts.digits === undefined ? 2 : opts.digits));
        } else {
          gg.append("text").attr("class", "blabel").attr("x", bx + bw / 2).attr("text-anchor", "middle").attr("y", y(0) - 4).text("n/a");
        }
        if (opts.labelBars !== false && b.label) {
          gg.append("text").attr("class", "blabel").attr("x", bx + bw / 2).attr("text-anchor", "middle").attr("y", ih + 14).text(b.label);
        }
      });
      gg.append("text").attr("class", "glabel").attr("x", x0.bandwidth() / 2).attr("text-anchor", "middle").attr("y", ih + (opts.labelBars === false ? 18 : 34)).text(grp.label);
    });
    (opts.lines || []).forEach(function (l) {
      var v = C.val(l.value), ly = y(v);
      g.append("line").attr("class", "barline").attr("x1", 0).attr("x2", iw).attr("y1", ly).attr("y2", ly)
        .append("title").text(l.label + " (" + C.source(l.value) + ")");
      var t = g.append("text").attr("class", "barline-label").attr("x", iw + 6).attr("y", ly + 3);
      l.label.split("\n").forEach(function (part, i) { t.append("tspan").attr("x", iw + 6).attr("dy", i === 0 ? 0 : 12).text(part); });
    });
    if (opts.yTitle) svg.append("text").attr("class", "blabel").attr("transform", "translate(12," + (m.t + ih / 2) + ") rotate(-90)").attr("text-anchor", "middle").text(opts.yTitle);
    return svg;
  }

  function table(host, head, rows, numCols) {
    var t = "<table><thead><tr>" + head.map(function (h) { return "<th>" + h + "</th>"; }).join("") + "</tr></thead><tbody>";
    rows.forEach(function (r) {
      t += "<tr>" + r.map(function (c, i) {
        var title = c && c.title ? ' title="' + esc(c.title) + '"' : "";
        var html = c && typeof c === "object" ? c.html : c;
        return "<td" + (numCols && numCols.indexOf(i) >= 0 ? ' class="num"' : "") + title + ">" + html + "</td>";
      }).join("") + "</tr>";
    });
    host.innerHTML = t + "</tbody></table>";
  }

  function cell(n, digits, unit) { return { html: C.fmt(n, digits) + (unit || ""), title: C.source(n) }; }

  // ---------------------------------------------------------------- 1 tools

  function drawPipeline(host, cards) {
    var byId = {}; cards.forEach(function (c) { byId[c.id] = c; });
    var W = 880, H = 330, BW = 118, BH = 52;
    var svg = d3.select(host).append("svg").attr("viewBox", "0 0 " + W + " " + H).attr("role", "img")
      .attr("aria-label", "Pipeline: video to body, and video to object and contact");
    svg.append("defs").append("marker").attr("id", "arr").attr("viewBox", "0 0 10 10").attr("refX", 9).attr("refY", 5).attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto-start-reverse")
      .append("path").attr("d", "M0,0L10,5L0,10z").attr("fill", "#6b7280");
    function node(x, y, w, h, title, sub, id) {
      var cls = id && byId[id] ? byId[id].cls : "neutral";
      var g = svg.append("g").attr("class", cls).attr("transform", "translate(" + x + "," + y + ")");
      g.append("rect").attr("class", "node-box").attr("width", w).attr("height", h).attr("rx", 7);
      g.append("text").attr("class", "node-t").attr("x", w / 2).attr("y", sub ? h / 2 - 3 : h / 2 + 4).attr("text-anchor", "middle").text(title);
      if (sub) g.append("text").attr("class", "node-s").attr("x", w / 2).attr("y", h / 2 + 12).attr("text-anchor", "middle").text(sub);
      if (id && byId[id]) g.on("mousemove", function (ev) { tip(true, ev, [byId[id].name, byId[id].verdict]); }).on("mouseleave", function () { tip(false); });
      return { x: x, y: y, w: w, h: h };
    }
    function arrow(a, b) {
      var x1 = a.x + a.w, y1 = a.y + a.h / 2, x2 = b.x, y2 = b.y + b.h / 2;
      svg.append("path").attr("d", "M" + x1 + "," + y1 + "L" + x2 + "," + y2).attr("stroke", "#6b7280").attr("stroke-width", 1.6).attr("marker-end", "url(#arr)").attr("fill", "none");
    }
    svg.append("text").attr("class", "lane-t").attr("x", 4).attr("y", 14).text("Body lane");
    var rgbA = node(4, 40, 100, 70, "RGB video", "one camera");
    var mp = node(138, 40, BW, 70, "MediaPipe", "33 body + 21 per hand", "mediapipe");
    var fit = node(290, 40, 148, 70, "SMPL-X fit", "full body or arms only", "smplx_full");
    var b1 = node(486, 14, 130, 34, "B1 smoothing", null, "b1");
    var b2 = node(486, 56, 130, 34, "B2 head clamp", null, "b2");
    var b3 = node(486, 98, 130, 34, "B3 foot pin", null, "b3");
    arrow(rgbA, mp); arrow(mp, fit); arrow(fit, b1); arrow(fit, b2); arrow(fit, b3);
    svg.append("text").attr("class", "node-s").attr("x", 640).attr("y", 62).text("corrections tried");
    svg.append("text").attr("class", "node-s").attr("x", 640).attr("y", 76).text("on the fitted body");
    svg.append("text").attr("class", "lane-t").attr("x", 4).attr("y", 172).text("Object and contact lane");
    var y2 = 188, gap = 22, xs = [4, 4 + 100 + gap];
    var rgb = node(xs[0], y2, 100, 70, "RGB video", "same video");
    var labels = [
      ["Hands23", "hand + held object", "hands23"], ["SAM 2", "mask tracking, O1-O4", "sam2"],
      ["Depth Anything V2", "depth from one image", "depth"], ["3D object", "R1 to R4", "r"], ["Contact", "C1 to C4", "c"],
    ];
    var prev = rgb, x = xs[1];
    labels.forEach(function (l) {
      var n = node(x, y2, 124, 70, l[0], l[1], l[2]); arrow(prev, n); prev = n; x += 124 + 22;
    });
    svg.append("text").attr("class", "node-s").attr("x", 4).attr("y", 292).text("Depth is lined up with the fitted body to put the object in 3D. Box colour is the verdict in the metrics files (green works, red fails, amber undecided, blue no pass rule). Hover a box for its verdict.");
    svg.append("text").attr("class", "node-s").attr("x", 4).attr("y", 308).text("O1 Hands23 box, O2 filled and smoothed boxes, O3 SAM 2 masks from O1 boxes, O4 O3 with person-box filter and body points removed.");
  }

  function drawCards(host, cards) {
    cards.forEach(function (c) {
      var d = el("div", "card " + c.cls);
      d.innerHTML = '<div class="lane">' + (c.lane === "body" ? "Body lane" : "Object and contact lane") + "</div><h3>" + esc(c.name) + "</h3>" +
        '<div class="gives">' + esc(c.gives) + '</div><div class="verdict">' + esc(c.verdict) + '</div><div class="src">source: ' + esc(c.source) + "</div>";
      host.appendChild(d);
    });
  }

  // ---------------------------------------------------------------- 2 body

  function drawBody(b) {
    var p8 = {};
    b.groups.forEach(function (r) { if (r.group === "P8") p8[r.method] = r; });
    var names = { mediapipe: "MediaPipe", arms: "SMPL-X arms mode", full: "SMPL-X full mode" };
    var short = { mediapipe: "MediaPipe", arms: "arms", full: "full" };
    var scls = { mediapipe: "s-mp", arms: "s-arms", full: "s-full" };
    var errs = [["root", "Root-relative"], ["pa", "PA (pose shape only)"], ["rot_only", "Rotation-only"]];
    var groups = errs.map(function (e) {
      return { label: e[1], bars: ["mediapipe", "arms", "full"].map(function (k) {
        return { label: short[k], value: p8[k][e[0]], cls: scls[k], tip: C.tipText(names[k] + ", " + e[1], p8[k][e[0]], "mm", null, 1) };
      }) };
    });
    grouped($("ch-body-groups"), { groups: groups, unit: "mm", digits: 0, height: 320 });
    var lg = el("div", "legendline", '<span><span class="sw s-mp"></span>MediaPipe</span><span><span class="sw s-arms"></span>SMPL-X arms mode</span><span><span class="sw s-full"></span>SMPL-X full mode</span>');
    $("ch-body-groups").after(lg);
    var o = b.orientation, wp = b.wrong_person;
    var p12 = {};
    b.groups.forEach(function (r) { if (r.group === "P12") p12[r.method] = r; });
    var gainP8 = C.val(p8.mediapipe.root) - C.val(p8.full.root), gainP12 = C.val(p12.mediapipe.root) - C.val(p12.full.root);
    function moved(g) { return g > 0 ? "gains " + C.fmt(g, 1) : g < 0 ? "loses " + C.fmt(-g, 1) : "changes nothing"; }
    text("tk-body", "MediaPipe is about " + C.fmt(o.mediapipe_p8_root_mm) + " mm off per joint on the arms. The SMPL-X fit in full mode " + moved(gainP8) + " mm there (" + C.fmt(p8.full.root) +
      ") but " + moved(gainP12) + " mm on arms and legs together (" + C.fmt(p12.full.root) + " against " + C.fmt(p12.mediapipe.root) + " for MediaPipe). Most of the error is the whole body turned the wrong way (about " + C.fmt(o.rotation_share_mm) + " mm of it, median " + C.fmt(o.mediapipe_median_deg, 1) + " degrees).");

    var cc = b.corrections.filter(function (c) { return c.id !== "full"; });
    var ws = C.val(b.verdict_mm.works_max_rise), fs = C.val(b.verdict_mm.fails_min_rise);
    var good = cc.filter(function (c) { return C.verdictClass(c.verdict) === "pass"; }).map(function (c) { return c.label; });
    text("tk-corr", "Smoothing (B1) is safe and cuts jitter; the head clamp (B2) changes nothing; the foot pin (B3) gains less than a millimetre. Only changes above +" + C.fmt(ws) + " mm count against a correction.");
    grouped($("ch-corr"), {
      groups: [{ label: "Change in 22-joint root-relative error (mm); the dashed bar is the allowed rise", bars: cc.map(function (c) {
        return { label: c.label.replace("Savitzky-Golay smoothing", "Savitzky-Golay").replace(" smoothing", "").replace("one-euro", "one-euro"), value: c.delta_root_mm, cls: C.verdictClass(c.verdict),
          tip: C.tipText(c.label + " (" + C.val(c.verdict) + ")", c.delta_root_mm, "mm", C.verdictClass(c.verdict), 2) };
      }) }],
      lines: [{ value: b.verdict_mm.works_max_rise, label: "+" + C.fmt(ws) + " mm:\nstill works" }, { value: b.verdict_mm.fails_min_rise, label: "+" + C.fmt(fs) + " mm:\nfails above" }],
      unit: "mm", digits: 2, height: 260, min: -2, max: 4,
    });
    table($("corr-table"), ["Correction", "What it should improve", "Before", "After", "Verdict"], cc.map(function (c) {
      return [esc(c.label), esc(C.val(c.target_name)), cell(c.target_raw, 2), cell(c.target_fixed, 2), verdictChip(c.verdict)];
    }), [2, 3]);

    var ab = b.arm_bar, lim = ab.limit_mm;
    text("tk-arm", "The old 10 mm arm bar says the full fit may not drift more than 10 mm from arms mode. Against the MediaPipe input it does (+" + C.fmt(ab.vs_input_delta_mm, 1) +
      " mm), but against the truth the full fit is better (" + C.fmtSigned(ab.vs_gt_delta_mm, 1) + " mm). The bar measures closeness to the input, not accuracy.");
    grouped($("ch-arm"), {
      groups: [
        { label: "Against the MediaPipe input", bars: [{ label: "full minus arms", value: ab.vs_input_delta_mm, cls: C.val(ab.vs_input_holds) ? "pass" : "fail" }] },
        { label: "Against ground truth", bars: [{ label: "full minus arms", value: ab.vs_gt_delta_mm, cls: C.val(ab.vs_gt_holds) ? "pass" : "fail" }] },
      ],
      lines: [{ value: lim, label: "10 mm limit" }], unit: "mm", digits: 1, height: 240, min: -20, max: 20,
    });
    var facts = $("body-facts");
    [[C.fmtPct(wp.rate, 1), "frames where MediaPipe locks onto the partner (" + C.fmt(wp.frames_flagged) + " of " + C.fmt(wp.frames_total) + "), even with a perfect person crop", wp.rate],
      [C.fmt(o.mediapipe_median_deg, 1) + " deg", "median whole-body rotation error of MediaPipe against ground truth", o.mediapipe_median_deg],
      [C.fmt(o.full_median_deg, 1) + " deg", "same for the SMPL-X full fit", o.full_median_deg],
      [C.fmt(wp.views_scored), "camera views scored (" + C.fmt(wp.frames_scored) + " frames after dropping wrong-person frames)", wp.views_scored]].forEach(function (f) {
      var d = el("div", "fact", "<b>" + esc(f[0]) + "</b>" + esc(f[1])); d.title = C.source(f[2]); facts.appendChild(d);
    });
  }

  // ---------------------------------------------------------------- 3 objects

  function drawObjects(ob) {
    var setNames = { all: "All frames", contact: "Hand on the object", no_contact: "Hand not on the object" };
    var meths = ["O1", "O2", "O3", "O4"];
    function make(key, bar, higher) {
      return ["all", "contact", "no_contact"].map(function (s) {
        return { label: setNames[s], bars: meths.map(function (m) {
          var n = ob.sets[s][m][key];
          return { label: m, value: n, cls: C.barClass(n, bar, higher),
            tip: C.tipText(m + ", " + setNames[s].toLowerCase(), n, "", C.barClass(n, bar, higher), 2).concat(["verdict in file: " + C.val(ob.sets[s][m].verdict)]) };
        }) };
      });
    }
    var c = ob.sets.contact, a = ob.sets.all;
    text("tk-obj", "SAM 2 masks from Hands23 boxes (O3) are good when the hand is on the object (IoU " + C.fmt(c.O3.median_iou, 2) + ") and useless when it is not (" + C.fmt(ob.sets.no_contact.O3.median_iou, 2) +
      "): over all frames they score " + C.fmt(a.O3.median_iou, 2) + ". Removing person-like boxes (O4) makes it worse (" + C.fmt(c.O4.median_iou, 2) + " even with the hand on the object).");
    $("obj-legend").innerHTML = '<span>O1 Hands23 object box</span><span>O2 boxes filled and smoothed</span><span>O3 SAM 2 mask from O1 boxes</span><span>O4 O3 without person-like boxes</span>';
    grouped($("ch-iou"), { groups: make("median_iou", ob.iou_bar, true), lines: [{ value: ob.iou_bar, label: "0.5 needed" }], max: 1, digits: 2, height: 290 });
    grouped($("ch-recall"), { groups: make("recall", ob.recall_bar, true), lines: [{ value: ob.recall_bar, label: "0.6 needed" }], max: 1, digits: 2, height: 290 });
    var rows = [];
    ["all", "contact", "no_contact"].forEach(function (s) {
      meths.forEach(function (m) {
        var r = ob.sets[s][m];
        rows.push([setNames[s], m, cell(r.median_iou, 3), cell(r.recall, 3), cell(r.false_output_rate, 2), r.gt_body_leak ? cell(r.gt_body_leak, 2) : "n/a", verdictChip(r.verdict)]);
      });
    });
    table($("obj-table"), ["Frames", "Method", "Median IoU", "Recall", "Outputs a mask when none is visible", "Mask spills onto the body", "Verdict in file"], rows, [2, 3, 4, 5]);
  }

  // ---------------------------------------------------------------- 4 3D

  function drawR3d(o) {
    var reps = [["r1", "R1 hand point"], ["r2", "R2 depth centroid"], ["r3", "R3 box centre"], ["r4", "R4 pose in hand"]];
    var setShort = { all: "all frames", contact: "hand on object", no_contact: "hand off object" };
    var works = o.centre_works_mm, tiny = { all: "all", contact: "hand on", no_contact: "hand off" };
    var r3c = o.centre.r3.contact.median_mm, r3a = o.centre.r3.all.median_mm;
    text("tk-r3d", "No way of putting the object in 3D comes close: the best (R3) is " + C.fmt(r3a) + " mm off over all frames and " + C.fmt(r3c) + " mm with the hand on the object, against a bar of " + C.fmt(works) + " mm.");
    grouped($("ch-centre"), {
      groups: reps.map(function (r) {
        return { label: r[1], bars: ["all", "contact", "no_contact"].map(function (s) {
          var n = o.centre[r[0]][s].median_mm;
          return { label: tiny[s], value: n, cls: C.barClass(n, works, false), tip: C.tipText(r[1] + ", " + setShort[s], n, "mm", C.barClass(n, works, false), 0) };
        }) };
      }),
      lines: [{ value: works, label: "150 mm: works" }, { value: o.centre_fails_mm, label: "300 mm:\nfails above" }], unit: "mm", digits: 0, height: 320, max: 1000,
    });
    var l = o.r3_lateral_z.contact;
    text("tk-lat", "With the hand on the object, depth is the larger error: " + C.fmt(-C.val(l.z_mm)) + " mm toward the camera against " + C.fmt(l.lateral_mm) + " mm sideways. The sideways figure still includes some of the depth error, so it is an upper bound.");
    grouped($("ch-lat"), {
      groups: ["all", "contact", "no_contact"].map(function (s) {
        var z = o.r3_lateral_z[s];
        return { label: setShort[s], bars: [
          { label: "sideways", value: z.lateral_mm, cls: C.barClass(z.lateral_mm, works, false, o.centre_fails_mm), tip: C.tipText("R3 sideways error, " + setShort[s], z.lateral_mm, "mm", C.barClass(z.lateral_mm, works, false, o.centre_fails_mm), 0) },
          { label: "depth", value: z.z_mm, cls: "neutral", tip: C.tipText("R3 depth error (negative = too near), " + setShort[s], z.z_mm, "mm", null, 0) },
        ] };
      }),
      lines: [{ value: works, label: "150 mm bar\n(sideways)" }], unit: "mm", digits: 0, height: 290,
    });
    grouped($("ch-size"), {
      groups: ["all", "contact", "no_contact"].map(function (s) {
        var n = o.r3_size_error[s];
        return { label: setShort[s], bars: [{ label: "box size error", value: n, cls: C.barClass(n, o.size_works, false), tip: C.tipText("R3 size error, " + setShort[s], n, "", C.barClass(n, o.size_works, false), 2) }] };
      }),
      lines: [{ value: o.size_works, label: "0.30: works" }], digits: 2, height: 250,
    });

    var d = o.r4_drift, gc = d.gt_contact;
    text("tk-drift", "R4 assumes the object does not move in the hand. Measured on frames with true contact it slides " + C.fmt(gc.r4_trans_mm) + " mm and turns " + C.fmt(gc.r4_rot_deg) + " degrees, against " + C.fmt(gc.gt_trans_mm) +
      " mm and " + C.fmt(gc.gt_rot_deg, 1) + " degrees in the true data (an upper bound on the ratio: the wrist rotation is not observed).");
    function drift(host, kt, kg, unit, dig) {
      grouped($(host), {
        groups: ["gt_contact", "hands23"].map(function (k) {
          return { label: d[k].label, bars: [
            { label: "R4 estimate", value: d[k][kt], cls: "s-r4", tip: C.tipText("R4 estimate, " + d[k].label, d[k][kt], unit, null, dig) },
            { label: "ground truth", value: d[k][kg], cls: "s-gt", tip: C.tipText("Ground truth, " + d[k].label, d[k][kg], unit, null, dig) },
          ] };
        }), unit: unit, digits: dig, height: 270,
      });
    }
    drift("ch-drift-t", "r4_trans_mm", "gt_trans_mm", "mm", 0);
    drift("ch-drift-r", "r4_rot_deg", "gt_rot_deg", "degrees", 1);

    var da = o.depth_alignment, gb = o.etri_bars, ctrl = o.depth_control_r2_gt_intrinsics_mm;
    text("tk-depth", "Lining Depth Anything's depth up with the body helps only " + C.fmt(da.a_fit_body.gain, 2) + " over using one constant depth, and even with the true body only " + C.fmt(da.b_gt_body_affine.gain, 2) +
      ". The ETRI clips showed the same (gain between " + C.fmt(o.etri_gain_range[0], 2) + " and " + C.fmt(o.etri_gain_range[1], 2) + "). Depth-lifted z should not be trusted.");
    var bars = [];
    ["a_fit_body", "b_gt_body_affine", "c_gt_body_metric"].forEach(function (k) { bars.push({ group: "CORE4D", label: da[k].label, n: da[k].gain }); });
    (o.etri_clips || []).forEach(function (c) { bars.push({ group: "ETRI", label: "clip " + c.clip, n: c.gain }); });
    function gclass(n) { var v = C.val(n); if (!gb) return "neutral"; return v >= C.val(gb.works) ? "pass" : v < C.val(gb.fails) ? "fail" : "review"; }
    grouped($("ch-depth"), {
      groups: bars.map(function (b) { return { label: b.label, bars: [{ label: b.group, value: b.n, cls: gclass(b.n), tip: C.tipText(b.group + ": " + b.label, b.n, "", gb ? gclass(b.n) : null, 3) }] }; }),
      lines: gb ? [{ value: gb.works, label: "0.4: works" }, { value: gb.fails, label: "0.2: fails below" }] : [], digits: 2, height: 300, min: -0.1, max: 0.6,
    });
  }

  // ---------------------------------------------------------------- 5 contact

  function drawContact(k) {
    var m = k.methods, by = {}; m.forEach(function (x) { by[x.id] = x; });
    var best = by["C1"];
    text("tk-contact", "No contact method works as a detector. The best, C1 (Hands23's own contact class), gets F1 " + C.fmt(best.f1, 2) + " and kappa " + C.fmt(best.kappa, 2) +
      " (bars: " + C.fmt(k.f1_bar, 1) + " and " + C.fmt(k.kappa_bar, 1) + "). Voting several methods together (C4) is worse (kappa " + C.fmt(by["C4"].kappa, 2) + "), and C2 is worse than chance (" + C.fmt(by["C2"].kappa, 2) + ").");
    function vcls(x) { return C.verdictClass(x.verdict_o4fb); }
    grouped($("ch-f1"), {
      groups: m.map(function (x) { return { label: x.id, bars: [{ label: "F1", value: x.f1, cls: vcls(x), tip: C.tipText(x.id + " F1", x.f1, "", vcls(x), 2).concat(["file verdict: " + C.val(x.verdict_o4fb), "definition: " + C.val(x.definition)]) }] }; }),
      lines: [{ value: k.f1_bar, label: "0.7: works" }, { value: k.f1_fail, label: "0.4: fails below" }], max: 1, digits: 2, height: 280, labelBars: false,
    });
    grouped($("ch-kappa"), {
      groups: m.map(function (x) { var c = vcls(x); return { label: x.id, bars: [{ label: "kappa", value: x.kappa, cls: c, tip: C.tipText(x.id + " kappa", x.kappa, "", c, 2) }] }; }),
      lines: [{ value: k.kappa_bar, label: "0.5: works" }], min: -0.2, max: 1, digits: 2, height: 280, labelBars: false,
    });
    table($("contact-table"), ["Method", "Definition", "Precision", "Recall", "F1", "Kappa", "Windows (true: " + C.fmt(k.gt_windows) + ")", "Matched", "Verdict (O4 / O3 masks)"],
      m.map(function (x) { return [x.id, esc(C.val(x.definition)), cell(x.precision, 2), cell(x.recall, 2), cell(x.f1, 2), cell(x.kappa, 2), cell(x.windows), cell(x.windows_matched), verdictChip(x.verdict_o4fb) + " " + verdictChip(x.verdict_o3)]; }), [2, 3, 4, 5, 6, 7]);
    var oc = k.hands23_classes.filter(function (c) { return c.id === "object_contact"; })[0];
    text("tk-h23", "Hands23 says “object contact” on " + C.fmt(oc.share_of_gt_contact, 2) + " of true contact frames, but only " + C.fmt(oc.p_gt_contact, 2) + " of the frames it labels that way are true contact; it also has no hand at all on " +
      C.fmtPct(k.gt_contact_without_h23_detection, 1) + " of true contact frames.");
    grouped($("ch-h23"), {
      groups: k.hands23_classes.map(function (c) {
        return { label: C.CLASS_NAMES[c.id] || c.id, bars: [
          { label: "share of true contact", value: c.share_of_gt_contact, cls: "s-r4", tip: C.tipText(c.id + ": share of all true-contact frames", c.share_of_gt_contact, "", null, 3) },
          { label: "true contact when so labelled", value: c.p_gt_contact, cls: "s-gt", tip: C.tipText(c.id + ": share of its frames that are true contact", c.p_gt_contact, "", null, 2) },
        ] };
      }), max: 1, digits: 2, height: 300, labelBars: false,
    });
    $("ch-h23").after(el("div", "legendline", '<span><span class="sw s-r4"></span>share of all true-contact frames that got this label</span><span><span class="sw s-gt"></span>chance that a frame with this label is true contact</span>'));
  }

  // ---------------------------------------------------------------- 6 verdicts

  function drawVerdicts(rows, kinds) {
    $("verdict-legend").innerHTML = "<span>Outcome (the write-up\u2019s judgement, not a metric rule):</span>" + kinds.map(function (k) { return chip("o-" + k.id, k.label); }).join(" ");
        text("tk-verdicts", "ETRI had no ground truth, so its verdicts were consistency checks. Against CORE4D: the depth z error is confirmed, O4 and the C1+C2 pairing are overturned (for large rigid objects), the body corrections split, what the object is stays open, and the 10 mm arm bar number holds but is not a quality gate.");
    table($("verdict-table"), ["Item", "Question", "ETRI verdict", "CORE4D result", "Outcome", "What changed"], rows.map(function (r) {
      return [{ html: "<b>" + esc(r.id) + "</b>", title: r.sources.join("; ") }, esc(r.question), esc(r.etri), esc(r.core4d), chip("o-" + r.kind, r.outcome), esc(r.changed)];
    }));
  }

  // ---------------------------------------------------------------- load

  function render(d) {
    var cards = d.tools.cards;
    drawPipeline($("pipeline"), cards);
    drawCards($("tool-cards"), cards);
    text("tk-tools", "Two lanes run on the same video. Nothing in the object lane is trustworthy enough yet to use alone; in the body lane, only smoothing earns its place.");
    drawBody(d.body);
    drawObjects(d.objects);
    var o3 = d.objects3d, et = d.etri || {};
    var clips = et.depth_alignment ? Object.keys(et.depth_alignment).map(function (c) { return { clip: c, gain: et.depth_alignment[c].gain }; }) : [];
    o3.etri_clips = clips;
    o3.etri_bars = et.depth_gain_bars || null;
    var gv = clips.map(function (c) { return C.val(c.gain); });
    o3.etri_gain_range = gv.length ? [Math.min.apply(null, gv), Math.max.apply(null, gv)] : [NaN, NaN];
    drawR3d(o3);
    drawContact(d.contact);
    drawVerdicts(d.etri_vs_core4d, d.outcome_kinds);
    $("foot").innerHTML = "<b>Sources.</b> Metrics: " + d.meta.core4d_files.concat(d.meta.etri_files).map(esc).join(", ") + ". Write-ups: " + d.meta.docs.map(esc).join(", ") +
      ". " + esc(d.meta.note) + " Numbers marked “derived” show their formula on hover.";
  }

  function init() {
    if (typeof d3 === "undefined") { showStatus("The chart library (D3 7.9.0 from cdnjs) did not load. Check the internet connection and reload."); return; }
    fetch("data/compare.json").then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(render).catch(function (err) {
      showStatus("<b>data/compare.json is missing or unreadable</b> (" + esc(err.message) + "). Build it from the repo root with " +
        "<code>PYTHONPATH=src .venv/bin/python scripts/build_adl_compare.py</code> and serve this folder with " +
        "<code>python3 -m http.server 8791 --directory demo/adl_viewer</code>.");
      console.error(err);
    });
  }
  init();
})();
