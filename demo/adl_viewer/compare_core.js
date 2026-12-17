// Pure helpers of the methods comparison page (demo/adl_viewer/compare.js): number formatting,
// verdict classes, chart scales. No DOM, so node can test it.
// Browser global: window.CompareCore. Node: require("./compare_core.js").
(function () {
  "use strict";

  var MINUS = "−";

  // compare.json stores numbers as {v, source}; a bare value passes through.
  function val(n) {
    return n !== null && typeof n === "object" && !Array.isArray(n) && "v" in n ? n.v : n;
  }

  function source(n) {
    return n !== null && typeof n === "object" && "source" in n ? n.source : "";
  }

  // 1234.5 -> "1235"; 0.2234 with 2 digits -> "0.22"; null/NaN -> "n/a". Uses a true minus sign.
  function fmt(v, digits) {
    v = val(v);
    if (typeof v !== "number" || !isFinite(v)) return "n/a";
    var s = v.toFixed(digits === undefined ? 0 : digits);
    if (/^-0(\.0+)?$/.test(s)) s = s.slice(1);
    return s.charAt(0) === "-" ? MINUS + s.slice(1) : s;
  }

  function fmtSigned(v, digits) {
    v = val(v);
    if (typeof v !== "number" || !isFinite(v)) return "n/a";
    var s = fmt(v, digits);
    return v > 0 && s.charAt(0) !== MINUS ? "+" + s : s;
  }

  function fmtPct(v, digits) {
    v = val(v);
    if (typeof v !== "number" || !isFinite(v)) return "n/a";
    return fmt(v * 100, digits === undefined ? 0 : digits) + "%";
  }

  // "works" / "fails" / "needs owner review" (any case) -> "pass" | "fail" | "review".
  function verdictClass(verdict) {
    var s = String(val(verdict) === null || val(verdict) === undefined ? "" : val(verdict)).toLowerCase();
    if (s === "works" || s === "pass" || s === "true") return "pass";
    if (s === "fails" || s === "fail" || s === "false") return "fail";
    return "review";
  }

  // A value against a drawn bar. higherIsBetter: score at or above the bar passes; otherwise at or below.
  // With a failBar, values between the two bars are "review" and only values beyond failBar fail.
  function barClass(value, bar, higherIsBetter, failBar) {
    value = val(value); bar = val(bar);
    if (typeof value !== "number" || !isFinite(value)) return "review";
    var ok = higherIsBetter ? value >= bar : value <= bar;
    if (ok) return "pass";
    // Optional drawn fail bar: between the two bars the result is undecided, not failed.
    if (failBar !== undefined && failBar !== null) {
      var fb = val(failBar);
      if (typeof fb === "number" && isFinite(fb) && (higherIsBetter ? value >= fb : value <= fb)) return "review";
    }
    return "fail";
  }

  var CLASS_LABEL = { pass: "passes", fail: "fails", review: "undecided" };

  // Axis top: the largest value or drawn bar, plus 12% headroom, rounded up to a 1/2/5 step.
  function niceMax(values, bars) {
    var m = 0, all = (values || []).concat(bars || []);
    for (var i = 0; i < all.length; i++) {
      var v = val(all[i]);
      if (typeof v === "number" && isFinite(v) && v > m) m = v;
    }
    if (m <= 0) return 1;
    var target = m * 1.12, exp = Math.pow(10, Math.floor(Math.log(target) / Math.LN10));
    var steps = [1, 2, 2.5, 5, 10];
    for (var j = 0; j < steps.length; j++) if (steps[j] * exp >= target - 1e-12) return steps[j] * exp;
    return 10 * exp;
  }

  // Axis bottom for charts with negative values: nice negative of the most negative value, else 0.
  function niceMin(values) {
    var m = 0;
    for (var i = 0; i < (values || []).length; i++) {
      var v = val(values[i]);
      if (typeof v === "number" && isFinite(v) && v < m) m = v;
    }
    return m < 0 ? -niceMax([-m], []) : 0;
  }

  // Tooltip: "label: value unit", pass/fail line, source line.
  function tipText(label, n, unit, cls, digits) {
    var lines = [label + ": " + fmt(n, digits === undefined ? 2 : digits) + (unit ? " " + unit : "")];
    if (cls) lines.push(CLASS_LABEL[cls] || cls);
    var src = source(n);
    if (src) lines.push("source: " + src);
    return lines;
  }

  // Plain names for the tool and method ids shown on the page.
  var CONTACT_NAMES = { "C1": "C1", "C1-any": "C1-any", "C2": "C2", "C3": "C3", "C3-3D": "C3-3D", "C4": "C4", "C4-alt": "C4-alt" };
  var CLASS_NAMES = {
    object_contact: "Hands23 says: object contact",
    no_detection: "Hands23 says: no hand found",
    no_contact: "Hands23 says: no contact",
    other_person_contact: "Hands23 says: other person",
  };

  var api = {
    val: val, source: source, fmt: fmt, fmtSigned: fmtSigned, fmtPct: fmtPct, verdictClass: verdictClass,
    barClass: barClass, niceMax: niceMax, niceMin: niceMin, tipText: tipText, CLASS_LABEL: CLASS_LABEL,
    CONTACT_NAMES: CONTACT_NAMES, CLASS_NAMES: CLASS_NAMES,
  };
  if (typeof window !== "undefined") window.CompareCore = api;
  if (typeof module !== "undefined") module.exports = api;
})();
