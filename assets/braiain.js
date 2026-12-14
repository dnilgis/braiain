/* brAIAIn: a trigram language model trained only on what it was given.
   This file rebuilds any version in the browser from the public training data
   and talks with it. No server, no API calls. */
(function () {
  "use strict";
  var BOS = "<s>", EOS = "</s>";
  var cache = {};

  function getJSON(path) {
    if (!cache[path]) {
      // One retry: the host occasionally answers 503 for a moment.
      var get = function () { return fetch(path, { cache: "no-cache" }).then(function (r) {
        if (!r.ok) throw new Error(path + " " + r.status);
        return r.json();
      }); };
      cache[path] = get().catch(function () {
        return new Promise(function (ok) { setTimeout(ok, 800); }).then(get);
      }).catch(function (e) { delete cache[path]; throw e; });
    }
    return cache[path];
  }

  function load() {
    return Promise.all([
      getJSON("/data/versions.json"),
      getJSON("/data/corpus.json"),
      getJSON("/data/training.json")
    ]).then(function (x) {
      return { versions: x[0], corpus: x[1], training: x[2] };
    });
  }

  // Tables have no prototype, so a word like "__proto__" or "constructor" is just a word.
  function dict() { return Object.create(null); }

  function train(passages) {
    var tri = dict(), bi = dict(), uni = dict();
    passages.forEach(function (p) {
      var t = [BOS, BOS].concat(p.split(/\s+/).filter(Boolean), [EOS]);
      for (var i = 2; i < t.length; i++) {
        var k = t[i - 2] + " " + t[i - 1], c = t[i], b = t[i - 1];
        (tri[k] = tri[k] || dict())[c] = (tri[k][c] || 0) + 1;
        (bi[b] = bi[b] || dict())[c] = (bi[b][c] || 0) + 1;
        if (c !== EOS) uni[c] = (uni[c] || 0) + 1;
      }
    });
    return { tri: tri, bi: bi, uni: uni };
  }

  // Same recipe as scripts/train.py: founding text + paid sentences up to v,
  // plus the last few passages earlier versions wrote, plus the newest sentence weighted.
  function passagesFor(d, v) {
    var human = d.training.genesis.slice();
    d.corpus.forEach(function (c) { if (c.text && c.v <= v) human.push(c.text); });
    var self = [];
    d.versions.forEach(function (e) { if (e.v >= 1 && e.v <= v && e.self_new) self = self.concat(e.self_new); });
    self = self.slice(-d.training.self_window);
    var newest = d.corpus.filter(function (c) { return c.text && c.v === v; }).map(function (c) { return c.text; });
    var extra = [];
    for (var i = 1; i < d.training.newest_weight; i++) extra = extra.concat(newest);
    return human.concat(self, extra);
  }

  var models = {};
  function model(d, v) {
    if (!models[v]) models[v] = train(passagesFor(d, v));
    return models[v];
  }

  function pick(table) {
    var keys = Object.keys(table).sort(), total = 0, i;
    for (i = 0; i < keys.length; i++) total += table[keys[i]];
    var r = Math.random() * total;
    for (i = 0; i < keys.length; i++) { r -= table[keys[i]]; if (r <= 0) return keys[i]; }
    return keys[keys.length - 1];
  }

  function norm(w) { return w.toLowerCase().replace(/[^a-z0-9']/g, ""); }

  // Choose a word from the question that the model knows, so it looks like it listened.
  function startWord(m, prompt) {
    if (!m.known) {
      m.known = dict();
      Object.keys(m.bi).forEach(function (w) { if (w !== BOS) { var n = norm(w); if (n) (m.known[n] = m.known[n] || []).push(w); } });
    }
    var known = m.known;
    var stop = { the: 1, a: 1, an: 1, and: 1, is: 1, are: 1, to: 1, of: 1, i: 1, you: 1, it: 1, what: 1, how: 1, why: 1, do: 1, does: 1, can: 1, my: 1, your: 1, me: 1, in: 1, on: 1, for: 1, be: 1, with: 1, that: 1, this: 1 };
    var words = prompt.split(/\s+/).map(norm).filter(function (w) { return w && known[w]; });
    var list = words.filter(function (w) { return !Object.prototype.hasOwnProperty.call(stop, w); });
    if (!list.length) return null;
    var w = list[Math.floor(Math.random() * list.length)];
    var forms = known[w];
    return forms[Math.floor(Math.random() * forms.length)];
  }

  // Decoding: draw eight answers and keep the one that shares the most words with the
  // question (ties go to the longer one). Short answers look broken, so three words minimum.
  function generate(m, prompt, maxWords) {
    var q = {};
    (prompt || "").split(/\s+/).map(norm).forEach(function (w) { if (w && w.length > 2) q[w] = 1; });
    var best = "", bestScore = -1;
    for (var i = 0; i < 8; i++) {
      var s = generateOnce(m, i < 5 ? prompt : "", maxWords), n = s.split(" ").length;
      if (!s) continue;
      var overlap = 0, seen = {};
      s.split(/\s+/).map(norm).forEach(function (w) { if (q[w] && !seen[w]) { overlap++; seen[w] = 1; } });
      var score = overlap * 100 + Math.min(n, 30) + (n >= 3 ? 50 : 0);
      if (score > bestScore) { best = s; bestScore = score; }
    }
    return best;
  }

  function generateOnce(m, prompt, maxWords) {
    maxWords = maxWords || 40;
    if (!Object.keys(m.uni).length) return "";
    var start = prompt ? startWord(m, prompt) : null;
    var a = BOS, b = BOS, out = [];
    if (start) { b = start; out.push(start); }
    while (out.length < maxWords) {
      var k = a + " " + b, c;
      if (m.tri[k]) c = pick(m.tri[k]);
      else if (m.bi[b]) c = pick(m.bi[b]);
      else break;
      if (c === EOS) break;
      out.push(c); a = b; b = c;
    }
    var s = out.join(" ");
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  // Technical specifications. Every value is measured on the model in this browser;
  // only the vocabulary around it is borrowed from real labs.
  function specs(d, v) {
    var m = model(d, v), passages = passagesFor(d, v), e = d.versions.filter(function (x) { return x.v === v; })[0] || {};
    var params = 0, adds = 0, tokens = 0, k, j;
    for (k in m.tri) for (j in m.tri[k]) { params++; adds += m.tri[k][j]; }
    for (k in m.bi) for (j in m.bi[k]) { params++; adds += m.bi[k][j]; }
    for (k in m.uni) adds += m.uni[k];
    passages.forEach(function (p) { tokens += p.split(/\s+/).filter(Boolean).length; });
    var t0 = performance.now(), n = 0;
    while (performance.now() - t0 < 30) { generate(m, "", 40); n++; }
    var ms = (performance.now() - t0) / n;
    var cutoff = e.released ? new Date(e.released).toISOString().slice(0, 10) : "";
    var markers = 0;
    for (k in m.tri) for (j in m.tri[k]) if (k.indexOf(BOS) >= 0 || j === EOS) markers++;
    for (k in m.bi) for (j in m.bi[k]) if (k === BOS || j === EOS) markers++;
    return [
      ["Architecture", "Autoregressive count-based trigram language model with backoff", "Predicts the next word from the two before it. When it has never seen those two together, it falls back to one."],
      ["Context window", "2 tokens", "Industry term for how much it remembers. It remembers two words."],
      ["Parameters", params.toLocaleString(), "Distinct word pairs and triples it has counted, including " + markers.toLocaleString() + " that mark where a sentence starts or ends."],
      ["Embedding dimensions", "0", "It does not represent words as vectors. It represents them as words."],
      ["Layers / attention heads", "0 / 0", "Attention is implicit. It attends to the previous two words, fully."],
      ["Mixture of Experts", "1 expert", "Routing overhead: none."],
      ["Training tokens", tokens.toLocaleString(), "Every word in the training text, counted once per occurrence."],
      ["Training compute", adds.toLocaleString() + " count updates", "Training is counting. No multiplication, no gradients."],
      ["Gradient steps", "0", "The loss was never computed, so it never had to go down."],
      ["Precision", "Whole-number counts", "Stored exactly as counted."],
      ["Tokenizer", "Whitespace", "Splits on spaces, keeping case and punctuation. Vocabulary: " + Object.keys(m.uni).length.toLocaleString() + " distinct tokens."],
      ["Alignment", "RLHF", "Reinforcement Learning from Human Funding."],
      ["Constitution", "The Ten Instructions", "Twelve lines, written before the model existed. Binding."],
      ["Knowledge cutoff", cutoff, v === 0 ? "The day its founding text was written. No payments yet." : "The day it was trained on its most recent sentence."],
      ["Inference latency", took(ms / 1000) + " per answer", "Measured just now, on your device."],
      ["Emergent capabilities", "None observed", "Monitoring continues at current scale."]
    ];
  }
  function specTable(rows) {
    return '<div class="table-wrap"><table class="specs"><tbody>' + rows.map(function (r) {
      return '<tr><td><b>' + esc(r[0]) + '</b></td><td class="mono">' + esc(r[1]) + '</td><td class="muted small">' + esc(r[2]) + '</td></tr>';
    }).join("") + '</tbody></table></div>';
  }

  // One error state for every page: say it failed, offer a retry.
  function fail(el, what) {
    if (!el) return;
    el.innerHTML = '<div class="notice" role="alert">' + esc(what || "The model data could not be loaded.") +
      ' <a href="" onclick="location.reload();return false">Try again</a>.</div>';
  }
  function took(sec) {
    return sec < 0.001 ? Math.max(1, Math.round(sec * 1e6)) + " microseconds" : (sec * 1000).toFixed(1) + " milliseconds";
  }
  function live(cfg) {
    cfg = cfg || window.BRAIAIN_CONFIG || {};
    var t = Date.parse(cfg.opensAt || "");
    return !!cfg.paymentLink && (isNaN(t) || Date.now() >= t);
  }

  // Display name: whole numbers for paid releases, point releases (2.5, 2.5 (new), 2.67-turbo) for lab ones.
  function vname(e) { return (e && e.name) || ("brAIAIn-" + (e ? e.v : "")); }
  function nameOf(d, v) { var x = (d.versions || d).filter(function (e) { return e.v === v; })[0]; return x ? vname(x) : "brAIAIn-" + v; }
  window.BRAIAIN = { train: train, vname: vname, nameOf: nameOf, load: load, model: model, generate: generate, passagesFor: passagesFor, getJSON: getJSON, specs: specs, specTable: specTable, fail: fail, took: took, live: live };

  // shared page bits
  document.addEventListener("DOMContentLoaded", function () {
    var btn = document.querySelector(".menu"), nav = document.querySelector(".nav");
    if (btn && nav) {
      nav.id = nav.id || "site-nav";
      btn.setAttribute("aria-controls", nav.id);
      var setOpen = function (open) { nav.classList.toggle("open", open); btn.setAttribute("aria-expanded", open ? "true" : "false"); };
      btn.addEventListener("click", function () { setOpen(!nav.classList.contains("open")); });
      document.addEventListener("keydown", function (e) { if (e.key === "Escape" && nav.classList.contains("open")) { setOpen(false); btn.focus(); } });
    }
    var cfg = window.BRAIAIN_CONFIG || {};
    applyMode(cfg);
    countdowns(cfg);
    waitlists(cfg);
  });
})();

// Buying is open only when a payment link exists AND the opening time has passed.
// Re-run when the countdown reaches zero, so the page flips at the same moment for everyone.
function applyMode(cfg) {
  var isLive = window.BRAIAIN.live(cfg);
  var links = { "": cfg.paymentLink, certificate: cfg.paymentLinkCertificate, naming: cfg.paymentLinkNaming };
  var prices = { "": cfg.price || "$1.49", certificate: cfg.priceCertificate || "$3.99", naming: cfg.priceNaming || "$6.99" };
  document.documentElement.classList.toggle("teaser", !isLive);
  document.documentElement.classList.toggle("is-live", isLive);
  document.querySelectorAll("[data-buy]").forEach(function (a) {
    var t = a.getAttribute("data-buy") || "", link = links[t];
    if (!a.hasAttribute("data-live-html")) a.setAttribute("data-live-html", a.innerHTML);
    // Every buy button goes to the write-first page, where the sentence is previewed and filled in at
    // checkout. Only the button on that page itself (or one marked data-direct) goes straight to Stripe.
    if (isLive && link && !a.hasAttribute("data-direct") && a.id !== "t-go") { a.href = "/teach.html" + (t ? "?t=" + t : ""); a.removeAttribute("rel"); a.innerHTML = a.getAttribute("data-live-html"); a.removeAttribute("aria-disabled"); a.classList.remove("off"); }
    else if (isLive && link) { a.href = link; a.rel = "noopener"; a.innerHTML = a.getAttribute("data-live-html"); a.removeAttribute("aria-disabled"); a.classList.remove("off"); }
    else if (isLive && !link) { a.removeAttribute("href"); a.setAttribute("aria-disabled", "true"); a.classList.add("off"); }
    else { a.href = "/#waitlist"; if (a.hasAttribute("data-teaser-text")) a.textContent = a.getAttribute("data-teaser-text"); }
  });
  document.querySelectorAll("[data-price]").forEach(function (el) { el.textContent = prices[el.getAttribute("data-price") || ""] || prices[""]; });
}

// Countdown to cfg.opensAt, the same moment for every visitor.
function countdowns(cfg) {
  var els = document.querySelectorAll("[data-countdown]");
  if (!els.length) return;
  var target = Date.parse(cfg.opensAt || "");
  if (!isNaN(target)) {
    var when = new Date(target);
    var local = when.toLocaleString("en-US", { weekday: "long", month: "long", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short" });
    document.querySelectorAll("[data-opens]").forEach(function (el) { el.textContent = "Opens " + local + ", your time."; });
    var z = function (t) { return new Date(t).toISOString().replace(/[-:]/g, "").replace(/\.\d{3}/, ""); };
    var cal = "https://calendar.google.com/calendar/render?action=TEMPLATE&text=" + encodeURIComponent("brAIAIn opens for training") +
      "&dates=" + z(target) + "/" + z(target + 3600000) +
      "&details=" + encodeURIComponent("$1.49 buys one sentence in the next version of brAIAIn. https://www.braiain.com/feed.html");
    document.querySelectorAll("[data-cal]").forEach(function (el) { el.href = cal; });
  }
  function pad(n) { return (n < 10 ? "0" : "") + n; }
  function plural(n, w) { return n + " " + w + (n === 1 ? "" : "s"); }
  function tick() {
    if (window.BRAIAIN.live(cfg)) return;
    var left = Math.max(0, Math.floor((target - Date.now()) / 1000));
    var h = Math.floor(left / 3600), m = Math.floor(left % 3600 / 60), sec = left % 60;
    var txt = isNaN(target) ? "soon" : (left > 0 ? pad(h) + ":" + pad(m) + ":" + pad(sec) : "opening shortly");
    els.forEach(function (el) { el.textContent = txt; });
    document.querySelectorAll("[data-countdown-words]").forEach(function (el) {
      el.textContent = isNaN(target) ? "" : left > 0 ? plural(h, "hour") + ", " + plural(m, "minute") + ", " + plural(sec, "second")
        : "The opening time has passed. Checkout opens as soon as it is switched on, and the waitlist hears first.";
    });
    if (left > 0) setTimeout(tick, 1000 - (Date.now() % 1000));
    else applyMode(cfg);
  }
  tick();
}

// Waitlist forms post to cfg.waitlistEndpoint (any form service that accepts a POST, e.g. Formspree).
function waitlists(cfg) {
  document.querySelectorAll("form[data-waitlist]").forEach(function (f) {
    if (!cfg.waitlistEndpoint) {
      f.style.display = "none";
      var off = document.createElement("p");
      off.className = "muted small";
      off.textContent = "Waitlist sign-ups open soon. There is a waitlist for the waitlist.";
      f.parentNode.insertBefore(off, f.nextSibling);
      return;
    }
    var msg = f.querySelector("[data-msg]");
    f.addEventListener("submit", function (e) {
      e.preventDefault();
      var email = f.querySelector("input[type=email]").value.trim();
      if (!email) return;
      var btn = f.querySelector("button"); btn.disabled = true;
      fetch(cfg.waitlistEndpoint, { method: "POST", headers: { "Accept": "application/json", "Content-Type": "application/json" },
        body: JSON.stringify({ email: email, list: "braiain-waitlist" }) })
        .then(function (r) {
          if (!r.ok) throw new Error(r.status);
          f.reset();
          var done = document.createElement("p");
          done.className = "small"; done.setAttribute("role", "status"); done.tabIndex = -1;
          done.textContent = "You are on the waitlist. We will email you once, when training opens, and then delete your address.";
          f.parentNode.insertBefore(done, f); f.style.display = "none";
          shareBox(done, cfg); done.focus();
        })
        .catch(function () { msg.textContent = "That did not go through. Please try again in a minute."; })
        .then(function () { btn.disabled = false; });
    });
  });
}

// After joining: let people share. There is no real position number, so none is shown.
function shareBox(f, cfg) {
  if (f.parentNode.querySelector(".share")) return;
  var url = "https://www.braiain.com/";
  var opens = Date.parse(cfg.opensAt || ""), mins = Math.round((opens - Date.now()) / 60000), hrs = Math.round(mins / 60);
  var when = mins <= 0 ? "" : mins < 60 ? " Paid training opens within the hour." : hrs === 1 ? " Paid training opens in about an hour." : " Paid training opens in " + hrs + " hours.";
  var text = "I joined the waitlist for brAIAIn, the AI model trained only on sentences people pay to add." + when;
  var box = document.createElement("div");
  box.className = "share";
  box.innerHTML = '<p class="small muted" style="margin:14px 0 8px">Tell someone. Every friend you bring is one more sentence the model does not know yet.</p>' +
    '<div class="share-row">' +
    (navigator.share ? '<button class="btn small" type="button" data-s="native">Share</button>' : "") +
    '<button class="btn ghost small" type="button" data-s="copy">Copy link</button>' +
    '<a class="btn ghost small" href="sms:?&body=' + encodeURIComponent(text + " " + url) + '">Text a friend</a>' +
    '<a class="btn ghost small" target="_blank" rel="noopener" href="https://twitter.com/intent/tweet?text=' + encodeURIComponent(text) + '&url=' + encodeURIComponent(url) + '">Post on X</a>' +
    '<a class="btn ghost small" target="_blank" rel="noopener" href="https://www.facebook.com/sharer/sharer.php?u=' + encodeURIComponent(url) + '">Facebook</a></div>';
  f.parentNode.insertBefore(box, f.nextSibling);
  var n = box.querySelector('[data-s="native"]');
  if (n) n.addEventListener("click", function () { navigator.share({ title: "brAIAIn", text: text, url: url }).catch(function () {}); });
  box.querySelector('[data-s="copy"]').addEventListener("click", function (e) {
    var b = e.currentTarget;
    (navigator.clipboard ? navigator.clipboard.writeText(text + " " + url) : Promise.reject()).then(function () { b.textContent = "Copied"; }, function () { b.textContent = url; });
  });
}

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
}
function fmtDate(iso) {
  if (!iso) return "";
  var d = new Date(iso);
  return d.toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" });
}
function qp(name) { return new URLSearchParams(location.search).get(name); }

// Answer actions: share the answer as a picture, or teach the model the right answer.
// answerActions(el, {q, a, name, url}) appends a row of three buttons to el.
function answerImage(q, a, name) {
  var W = 1200, H = 630, c = document.createElement("canvas"); c.width = W; c.height = H;
  var x = c.getContext("2d"), F = "Inter, system-ui, -apple-system, Segoe UI, sans-serif";
  x.fillStyle = "#ffffff"; x.fillRect(0, 0, W, H);
  var g = x.createRadialGradient(960, 120, 20, 960, 120, 620);
  g.addColorStop(0, "rgba(196,170,238,.55)"); g.addColorStop(.5, "rgba(250,190,160,.45)"); g.addColorStop(1, "rgba(255,255,255,0)");
  x.fillStyle = g; x.fillRect(0, 0, W, H);
  function wrap(text, font, size, maxW, maxLines) {
    x.font = font.replace("{s}", size); var words = String(text).split(/\s+/), lines = [], line = "";
    for (var i = 0; i < words.length; i++) {
      var t = line ? line + " " + words[i] : words[i];
      if (x.measureText(t).width > maxW && line) { lines.push(line); line = words[i]; } else line = t;
    }
    if (line) lines.push(line);
    if (lines.length > maxLines) { lines = lines.slice(0, maxLines); lines[maxLines - 1] = lines[maxLines - 1].replace(/\s+\S*$/, "") + "…"; }
    return lines;
  }
  x.fillStyle = "#111"; x.font = "600 28px " + F; x.fillText("BRAIAIN", 80, 92);
  x.fillStyle = "#666"; x.font = "600 20px " + F; x.fillText("I ASKED BRAIAIN", 80, 160);
  x.fillStyle = "#333";
  var ql = wrap(q, "600 {s}px " + F, 36, 1040, 2), y = 206;
  x.font = "600 36px " + F; ql.forEach(function (l) { x.fillText(l, 80, y); y += 46; });
  var size = 54, al;
  for (; size >= 32; size -= 4) { al = wrap("“" + a + "”", "700 {s}px " + F, size, 1040, 5); if (al.length * size * 1.18 <= 560 - y) break; }
  x.fillStyle = "#111"; x.font = "700 " + size + "px " + F; y += 24 + size;
  al.forEach(function (l) { x.fillText(l, 80, y); y += Math.round(size * 1.18); });
  x.fillStyle = "#666"; x.font = "400 22px " + F;
  x.fillText((name || "brAIAIn") + " · a real model trained only on what people paid to teach it · braiain.com", 80, 588);
  return new Promise(function (ok) { c.toBlob(function (b) { ok(b); }, "image/png"); });
}
// Checkout without boxes: the sentence, credit and codename travel in client_reference_id
// ("w1-" + base64url of the three joined by U+001F), which scripts/train.py reads back.
// Stripe allows 200 characters there, so this returns "" when the text is too long; the caller
// then falls back to the regular link, where the buyer pastes the sentence.
// A quick check before checkout, so nobody pays for a sentence the screen will reject. The real
// screen (scripts/train.py) is stricter; this only catches the common cases.
function linkish(t) {
  t = String(t || "");
  if (/https?:|www\.|\b[a-z0-9-]+\.(com|net|org|io|co|ai|app|dev|me|us|uk|ca|xyz|info|biz|shop|store|site|online|tv|gg|ly)\b/i.test(t)) return "Leave out links and web addresses. The screen rejects them after payment.";
  if (/\S+@\S+\.\S+/.test(t)) return "Leave out email addresses. The screen rejects them after payment.";
  if (/\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}\b|\+\d[\d\s-]{8,}/.test(t)) return "Leave out phone numbers. The screen rejects them after payment.";
  if (/(^|[\s(])@\w{2,}/.test(t)) return "Leave out social media handles. The screen rejects them after payment.";
  return "";
}
function writeRef(sentence, name, codename) {
  var cl = function (x) { return String(x || "").replace(/\u001f/g, " "); };
  sentence = cl(sentence); name = cl(name); codename = cl(codename);
  var raw = [sentence || "", name || "", codename || ""].join("\u001f").replace(/\u001f+$/, "");
  var b = btoa(unescape(encodeURIComponent(raw))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  var ref = "w1-" + b;
  return ref.length <= 200 ? ref : "";
}
function writeCheckout(tier, f) {
  var cfg = window.BRAIAIN_CONFIG || {}, t = tier === "certificate" ? "Certificate" : tier === "naming" ? "Naming" : "";
  var write = cfg["paymentLinkWrite" + t], plain = cfg["paymentLink" + t], ref = writeRef(f.sentence, f.name, f.codename);
  var q = [];
  if (f.promo) q.push("prefilled_promo_code=" + encodeURIComponent(f.promo));
  if (f.email) q.push("prefilled_email=" + encodeURIComponent(f.email));
  if (write && ref) return { url: write + "?" + q.concat(["client_reference_id=" + ref]).join("&"), oneTap: true };
  return { url: plain ? plain + (q.length ? "?" + q.join("&") : "") : "", oneTap: false };
}
function teachLink(q, a) {
  return "/teach.html?q=" + encodeURIComponent(String(q).slice(0, 300)) + "&a=" + encodeURIComponent(String(a).slice(0, 400));
}
function answerActions(el, o) {
  function track(n, p) { try { if (window.gtag) window.gtag("event", n, p || {}); } catch (e) {} }
  var row = document.createElement("div"); row.className = "msg-actions";
  row.innerHTML = '<button type="button" class="msg-share" data-k="link">Share</button>' +
    '<button type="button" class="msg-share" data-k="img">Save as image</button>' +
    '<a class="msg-teach" href="' + esc(teachLink(o.q, o.a)) + '">Teach it the right answer</a>';
  el.appendChild(row);
  var text = "I asked brAIAIn “" + o.q + "”. It said: “" + o.a + "”";
  row.querySelector('[data-k="link"]').addEventListener("click", function (e) {
    var b = e.currentTarget;
    if (navigator.share) navigator.share({ title: "brAIAIn", text: text, url: o.url }).catch(function () {});
    else (navigator.clipboard ? navigator.clipboard.writeText(text + " " + o.url) : Promise.reject()).then(function () { b.textContent = "Link copied"; }, function () { b.textContent = o.url; });
    track("share_answer", { kind: "link" });
  });
  row.querySelector('[data-k="img"]').addEventListener("click", function (e) {
    var b = e.currentTarget; b.textContent = "Making image...";
    var go = function () { return answerImage(o.q, o.a, o.name); };
    (document.fonts && document.fonts.ready ? document.fonts.ready.then(go) : go()).then(function (blob) {
      var file = null; try { file = new File([blob], "brAIAIn-answer.png", { type: "image/png" }); } catch (x) {}
      if (file && navigator.canShare && navigator.canShare({ files: [file] })) {
        navigator.share({ files: [file], text: text + " " + o.url }).then(function () { b.textContent = "Save as image"; }, function () { b.textContent = "Save as image"; });
      } else {
        var u = URL.createObjectURL(blob), dl = document.createElement("a"); dl.href = u; dl.download = "brAIAIn-answer.png";
        document.body.appendChild(dl); dl.click(); dl.remove(); setTimeout(function () { URL.revokeObjectURL(u); }, 4000);
        b.textContent = "Image saved";
      }
      track("share_answer", { kind: "image" });
    }, function () { b.textContent = "Could not make the image"; });
  });
  row.querySelector(".msg-teach").addEventListener("click", function () { track("teach_click", {}); });
}

// Analytics events (Google Analytics, if loaded). No personal data is sent.
(function () {
  function track(name, params) { try { if (window.gtag) window.gtag("event", name, params || {}); } catch (e) {} }
  var p = new URLSearchParams(location.search), ref = p.get("ref");
  if (ref && !p.get("utm_source")) track("ref_visit", { ref: ref.slice(0, 40) });
  if (/\/thanks(\.html)?$/.test(location.pathname)) {
    // Count a sale once per real checkout (Stripe sends a session id), not every reload.
    try {
      var sid = sessionStorage.getItem("braiain-sid");
      if (sid && !localStorage.getItem("braiain-counted-" + sid)) { track("checkout_complete"); localStorage.setItem("braiain-counted-" + sid, "1"); }
    } catch (e) {}
  }
  document.addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest("a, button");
    if (!a) return;
    if (a.hasAttribute("data-buy")) {
      var tier = a.getAttribute("data-buy") || "sentence", href = a.getAttribute("href") || "";
      if (/buy\.stripe\.com/.test(href)) track("begin_checkout", { tier: tier, value: { sentence: 1.49, certificate: 3.99, naming: 6.99 }[tier] || 1.49, currency: "USD" });
    } else if (a.id === "peel") track("peel_layer");
    else if (a.id === "card-dl") track("release_card_download");
    else if (/huggingface\.co|x\.com\//.test(a.getAttribute("href") || "")) track("outbound_social", { to: (a.getAttribute("href") || "").split("/")[2] });
  }, true);
  document.addEventListener("submit", function (e) { if (e.target && e.target.id === "ask") track("chat_message"); }, true);
})();

// Theme: follows the system unless the visitor picks one. Applied before the page paints.
(function () {
  var KEY = "braiain-theme", root = document.documentElement;
  function saved() { try { return localStorage.getItem(KEY); } catch (e) { return null; } }
  var t = saved(); if (t === "dark" || t === "light") root.setAttribute("data-theme", t);
  function isDark() { var a = root.getAttribute("data-theme"); return a ? a === "dark" : !!(window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches); }
  var SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
  var MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
  document.addEventListener("DOMContentLoaded", function () {
    var wrap = document.querySelector("header.top .wrap"); if (!wrap) return;
    var b = document.createElement("button"); b.type = "button"; b.className = "theme-toggle";
    function paint() { var d = isDark(); b.innerHTML = d ? SUN : MOON; b.setAttribute("aria-label", d ? "Switch to light mode" : "Switch to dark mode"); }
    paint();
    b.addEventListener("click", function () { var n = isDark() ? "light" : "dark"; root.setAttribute("data-theme", n); try { localStorage.setItem(KEY, n); } catch (e) {} paint(); });
    var cta = wrap.querySelector(".cta"); if (cta) wrap.insertBefore(b, cta); else wrap.appendChild(b);
  });
})();

// Announcement bar: the newest release, on every page, dismissible per release.
document.addEventListener("DOMContentLoaded", function () {
  var top = document.querySelector("header.top"); if (!top || !window.BRAIAIN) return;
  // Gift season (Nov 15 to Dec 24, visitor's local date): the bar sells gift tickets instead.
  // ?banner=gift previews it on any date.
  var now = new Date(), md = (now.getMonth() + 1) * 100 + now.getDate();
  var giftSeason = (md >= 1115 && md <= 1224) || /[?&]banner=gift\b/.test(location.search);
  if (giftSeason && !/\/(gifts|redeem)\.html$/.test(location.pathname)) {
    var gkey = "braiain-announce-gifts-" + now.getFullYear();
    try { if (localStorage.getItem(gkey)) return; } catch (e) {}
    var cfg0 = window.BRAIAIN_CONFIG || {}, gp = cfg0.price || "$1.49";
    var gb = document.createElement("div"); gb.className = "announce"; gb.setAttribute("role", "region"); gb.setAttribute("aria-label", "Announcement");
    gb.innerHTML = '<a href="/gifts.html?ref=bar">Gift tickets from ' + esc(gp) + '. Nothing ships, so it still works on December 24 →</a><button type="button" aria-label="Dismiss">×</button>';
    gb.querySelector("button").addEventListener("click", function () { gb.remove(); try { localStorage.setItem(gkey, "1"); } catch (e) {} });
    top.parentNode.insertBefore(gb, top);
    return;
  }
  BRAIAIN.getJSON("/data/versions.json").then(function (vs) {
    var l = vs[vs.length - 1]; if (!l || !l.v || l.removed) return;
    var key = "braiain-announce-" + l.v;
    try { if (localStorage.getItem(key)) return; } catch (e) {}
    var bar = document.createElement("div"); bar.className = "announce"; bar.setAttribute("role", "region"); bar.setAttribute("aria-label", "Announcement");
    bar.innerHTML = '<a href="/model.html?v=' + l.v + '">Introducing ' + esc(BRAIAIN.vname(l)) + (l.codename ? " “" + esc(l.codename) + "”" : "") + '. It knows ' + ((l.metrics || {}).vocabulary || 0) + ' words. Read the release notes →</a><button type="button" aria-label="Dismiss">×</button>';
    bar.querySelector("button").addEventListener("click", function () { bar.remove(); try { localStorage.setItem(key, "1"); } catch (e) {} });
    top.parentNode.insertBefore(bar, top);
  }).catch(function () {});
});

// Tables: keep hyphenated names (brAIAIn-12, SSL-3, GPT-4o) on one line instead of splitting at the hyphen.
(function () {
  var RE = /[A-Za-z0-9.$]+(?:-[A-Za-z0-9.]+)+/g;
  // Wide tables (5+ columns) become label/value cards on phones; see table.stack in site.css.
  function stack(root) {
    var ts = root.querySelectorAll ? root.querySelectorAll("table") : [];
    for (var i = 0; i < ts.length; i++) {
      var t = ts[i], head = t.tHead ? t.tHead.rows[0] : null;
      if (!head && t.rows[0] && !t.rows[0].querySelector("td")) head = t.rows[0];
      if (!head || (head.cells.length < 5 && !t.classList.contains("stack"))) continue;
      var labels = [].map.call(head.cells, function (c) { return c.innerText.replace(/\s+/g, " ").trim(); });
      t.classList.add("stack");
      for (var r = 0; r < t.rows.length; r++) {
        if (t.rows[r] === head) continue;
        var cs = t.rows[r].cells;
        for (var k = 0; k < cs.length; k++) if (!cs[k].hasAttribute("data-label")) cs[k].setAttribute("data-label", labels[k] || "");
      }
    }
  }
  var NAME = /brAIAIn-\d+(?:\.\d+)?(?:[a-z]|-[a-z0-9]+)*(?: \(new\)| Pro Max| Experimental)?|\b[A-Z][A-Za-z]*-\d+[A-Za-z]*\b/g, SKIP = { SCRIPT: 1, STYLE: 1, TEXTAREA: 1, TITLE: 1, OPTION: 1, CODE: 1, PRE: 1 };
  function wrap(t, re) {
    var s = t.nodeValue, frag = document.createDocumentFragment(), last = 0, m;
    re.lastIndex = 0;
    while ((m = re.exec(s))) {
      if (m[0].length > 24) continue;
      frag.appendChild(document.createTextNode(s.slice(last, m.index)));
      var sp = document.createElement("span"); sp.className = "nw"; sp.textContent = m[0]; frag.appendChild(sp);
      last = m.index + m[0].length;
    }
    if (!last) return;
    frag.appendChild(document.createTextNode(s.slice(last)));
    t.parentNode.replaceChild(frag, t);
  }
  function fix(root) {
    stack(root);
    var w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null), n, todo = [];
    while ((n = w.nextNode())) {
      var p = n.parentNode;
      if (!p || p.className === "nw" || SKIP[p.nodeName] || p.closest && p.closest("svg,textarea,script,style")) continue;
      if (!/\w-\w/.test(n.nodeValue)) continue;
      todo.push([n, p.closest && p.closest("td,th") ? RE : NAME]);
    }
    todo.forEach(function (x) { wrap(x[0], x[1]); });
  }
  function start() {
    fix(document);
    if (window.MutationObserver) {
      var busy = false;
      new MutationObserver(function () {
        if (busy) return; busy = true;
        setTimeout(function () { busy = false; fix(document); }, 50);
      }).observe(document.body, { childList: true, subtree: true });
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();

// Seasonal sales, in the style of every software company. Prices never change; the discounts are 0%.
(function () {
  var PHASES = [
    ["2026-11-01", "2026-11-26", "Early Black Friday", "Black Friday prices are available now, weeks early. They are the same as the regular prices. Lock them in before they stay exactly the same."],
    ["2026-11-27", "2026-11-29", "Black Friday", "Every sentence is 0% off. This is our biggest sale of the year, by percentage."],
    ["2026-11-30", "2026-11-30", "Cyber Monday", "An additional 0% off, on top of the Black Friday discount. The discounts stack."],
    ["2026-12-01", "2026-12-20", "Holiday Sale", "Prices slashed from $2.49 to $1.49. This one is real. Most orders ship within minutes, so it usually arrives by Christmas even if you order on Christmas."],
    ["2026-12-21", "2026-12-24", "Last-Minute Gifts", "Gift tickets arrive by email in about ten minutes. Order at 11:59 pm on December 24 and it still arrives by Christmas. No shipping cutoff, because there is no shipping."],
    ["2026-12-25", "2026-12-25", "Christmas Day", "Forgot someone? Gift tickets still arrive in about ten minutes. It is still Christmas."],
    ["2026-12-26", "2026-12-31", "Year-End Clearance", "Every remaining sentence must go. We have an unlimited number of sentences."]
  ];
  function today() { var d = new Date(); return d.getFullYear() + "-" + ("0" + (d.getMonth() + 1)).slice(-2) + "-" + ("0" + d.getDate()).slice(-2); }
  function start() {
    var t = today(), p = null;
    for (var i = 0; i < PHASES.length; i++) if (t >= PHASES[i][0] && t <= PHASES[i][1]) p = PHASES[i];
    document.querySelectorAll("[data-promo]").forEach(function (el) {
      if (!p) { el.hidden = true; return; }
      el.hidden = false; el.className = "promo";
      el.innerHTML = '<span class="promo-badge">' + p[2] + '</span><span class="promo-text">' + p[3] + (location.pathname === "/gifts.html" ? "" : ' <a href="/gifts.html">Holiday gift guide</a>.') + '</span>';
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();

// Title sponsor bar: one line under the header on every page, held by the highest bidder.
document.addEventListener("DOMContentLoaded", function () {
  var top = document.querySelector("header.top"); if (!top || !window.BRAIAIN || /[?&]raw=1/.test(location.search)) return;
  BRAIAIN.getJSON("/data/sponsor.json").then(function (sp) {
    var c = sp && sp.current, bar = document.createElement("div");
    bar.className = "sponsor-bar"; bar.setAttribute("role", "note"); bar.setAttribute("aria-label", "Title sponsor");
    var next = c ? (c.cents + (sp.step_cents || 100)) : (sp.open_cents || 199);
    bar.innerHTML = '<div class="wrap">' + (c
      ? 'brAIAIn is presented by <b>' + esc(c.name) + '</b>' + (c.line ? ': ' + esc(c.line) : '')
      : 'brAIAIn is presented by <b>nobody</b>. The title sponsorship is available.') +
      ' <a href="/sponsor.html">' + (c ? 'Outbid them for $' + (next / 100).toFixed(next % 100 ? 2 : 0) : 'Opening bid $' + (next / 100).toFixed(next % 100 ? 2 : 0)) + '</a></div>';
    top.parentNode.insertBefore(bar, top.nextSibling);
  }).catch(function () {});
});
