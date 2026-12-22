// Live voice assistant (Streamlit components v2, runs in the app page).
// Microphone (or the scripted demo) -> 16 kHz PCM16, 100 ms frames -> WebSocket to the model
// gateway (/v1/voice/agent/ws). The gateway runs streaming ASR, the front LLM, background
// tools and speech synthesis (local_llm/voice_agent.py) and sends back captions, assistant
// text, WAV audio, tool progress and timings. This file plays the audio (reporting each
// chunk's start and end), stops it at once on "barge_in", and draws the conversation, the
// background-work board and a timeline. When the session ends its summary goes back to Python
// as the trigger value "session", which saves it as a run.

const RATE = 16000;
const FRAME = 1600; // 100 ms
const MAX_SECONDS = 600;
const WORKLET = `
class LalCapture extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) this.port.postMessage(channel.slice(0));
    return true;
  }
}
registerProcessor("lal-va-capture", LalCapture);`;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function esc(t) {
  return String(t === undefined || t === null ? "" : t).replace(
    /[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

function secs(x) {
  return x === null || x === undefined ? "—" : `${Number(x).toFixed(2)} s`;
}

function b64bytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function pcm16(b64) {
  const bytes = b64bytes(b64);
  return new Int16Array(bytes.buffer, 0, Math.floor(bytes.length / 2));
}

// The scenario mascots' shapes (viewBox 200 x 210, voice_scenarios.json "shape"); eyes sit near (100, 107).
const MASCOT_SHAPES = {
  bun: "M28 150 C24 86 58 44 100 44 C142 44 176 86 172 150 C171 168 158 178 140 178 L60 178 C42 178 29 168 28 150 Z",
  cup: "M40 58 C40 49 47 44 56 44 L144 44 C153 44 160 49 160 58 L148 166 C146 178 138 184 126 184 L74 184 C62 184 54 178 52 166 Z",
  box: "M100 38 C158 38 172 52 172 112 C172 172 158 186 100 186 C42 186 28 172 28 112 C28 52 42 38 100 38 Z",
  cloud: "M58 178 C34 178 20 160 22 140 C24 120 40 108 56 108 C54 72 76 50 104 50 C130 50 148 68 152 92 C172 92 182 112 180 134 C178 160 162 178 140 178 Z",
  pill: "M100 34 C132 34 154 58 154 90 L154 134 C154 166 132 188 100 188 C68 188 46 166 46 134 L46 90 C46 58 68 34 100 34 Z",
};

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const L = data.labels;
  const store = (window.__lalVoiceAgent = window.__lalVoiceAgent || {});
  const $ = (sel) => parentElement.querySelector(sel);
  const ui = {
    mic: $(".va-mic"), demo: $(".va-demo"), stop: $(".va-stop"), dot: $(".va-dot"),
    status: $(".va-status"), chat: $(".va-chat"), live: $(".va-live"),
    liveText: $(".va-live-text"), cards: $(".va-cards"), timeline: $(".va-timeline"),
    metrics: $(".va-metrics"), scene: $(".va-scene"),
    root: $(".va-root"), mascot: $(".va-mascot"), mascotName: $(".va-mascot-name"),
    mascotState: $(".va-mascot-state"), capUser: $(".va-cap-user"), capAsst: $(".va-cap-asst"),
    call: $(".va-call"), callStatus: $(".va-call-status"), ai: $(".va-ai"),
  };
  // "character" view (views/voice_scenes.py): a mascot that talks instead of the chat, timeline and metrics
  const character = data.view === "character";
  ui.root.classList.toggle("character", character);
  if (character && data.mascot) {
    ui.mascot.style.setProperty("--m", data.mascot.color);
    ui.root.style.setProperty("--va-mascot", data.mascot.color);
    ui.mascot.setAttribute("data-shape", data.mascot.shape || "box");
    const d = MASCOT_SHAPES[data.mascot.shape] || MASCOT_SHAPES.box;
    parentElement.querySelectorAll(".m-shape").forEach((x) => x.setAttribute("d", d));
    ui.mascotName.textContent = data.mascot.name || "";
    // one round button calls and hangs up; the AI caller under it (both drive the bar's buttons)
    ui.call.onclick = () => (ui.mic.disabled ? ui.stop : ui.mic).click();
    ui.ai.onclick = () => ui.demo.click();
    $(".va-ai-label").textContent = L.demo;
  }
  if (character && data.role) {  // the caller's part, its key items marked as with a highlighter
    $(".va-role-icon").textContent = data.role.icon || "call";
    $(".va-role-title").textContent = data.role.title || "";
    let html = esc(data.role.text || "");
    for (const m of data.role.marks || []) {
      const e = esc(m);
      if (e) html = html.replace(e, `<mark>${e}</mark>`);
    }
    $(".va-role-text").innerHTML = html;
  }
  $(".va-mic-label").textContent = L.mic;
  $(".va-demo-label").textContent = L.demo;
  $(".va-stop-label").textContent = L.stop;
  $(".va-chat-title").textContent = L.chat;
  $(".va-board-title").textContent = L.board;
  $(".va-timeline-title").textContent = L.timeline;
  $(".va-metrics-title").textContent = L.metrics;
  const mountId = `${Date.now()}-${Math.random()}`;
  let s = store[data.key];
  if (s) s.mountId = mountId;

  // -- drawing ------------------------------------------------------------------------------

  function sessionNow() {
    if (!s || s.lastT === null) return 0;
    if (s.phase === "done" || s.phase === "failed") return s.lastT;
    return s.lastT + (performance.now() - s.lastLocal) / 1000;
  }

  function render() {
    const live = s && ["connecting", "live", "finishing"].includes(s.phase);
    ui.mic.disabled = live;
    ui.demo.disabled = live || !data.demo || (!data.demo.sim && !data.demo.lines.length);
    ui.stop.disabled = !live;
    ui.dot.className = "va-dot" + (live ? (s.ready && s.llmReady ? " on" : " busy") : "");
    ui.status.className = "va-status" + (s && s.error ? " va-error" : "");
    ui.status.textContent = statusText();
    renderChat();
    renderScene();
    renderStage();
    renderCards();
    renderTimeline();
    renderMetrics();
  }

  function statusText() {
    if (!s) return L.idle;
    if (s.error) return s.error;
    if (s.phase === "connecting") return L.connecting;
    if (s.phase === "live") {
      if (!s.ready) return L.loading_asr;
      if (!s.llmReady) return L.loading_llm;
      if (s.demoStep) return s.demoStep;
      return s.speaking.size ? L.speaking : L.listening;
    }
    return L[s.phase] || "";
  }

  function renderChat() {
    if (!s || !s.messages.length) {
      ui.chat.innerHTML = `<div class="va-empty">${esc(L.empty)}</div>`;
      ui.live.className = "va-live";
      ui.liveText.textContent = "";
      return;
    }
    const rows = s.messages.map((m) => {
      if (m.role === "user") {
        return `<div class="va-msg user${m.partial ? " partial" : ""}">` +
          `<div class="va-bubble">${esc(m.text)}</div>` +
          `<div class="va-tags">${m.partial ? esc(L.hearing) : esc(L.you)}</div></div>`;
      }
      const tags = [];
      if (s.speaking.has(m.sid)) {
        tags.push(`<span class="va-speaking"><i></i><i></i><i></i><i></i></span>` +
                  `<span>${esc(L.speaking_tag)}</span>`);
      }
      if (m.kind === "filler") tags.push(`<span class="va-tag fill">${esc(L.filler_tag)}</span>`);
      if (m.kind === "answer") {
        tags.push(`<span class="va-tag tool"><span class="va-icon">build</span>` +
                  `${esc(L.answer_tag)}</span>`);
      }
      if (m.cut) {
        tags.push(`<span class="va-tag cut"><span class="va-icon">front_hand</span>` +
                  `${esc(L.cut_tag)}</span>`);
      }
      const cls = `va-msg asst${m.kind === "filler" ? " filler" : ""}${m.cut ? " cut" : ""}`;
      // After a barge-in, the part that was never played is shown struck through.
      const said = m.cut && m.chunks && m.chunks.length ? m.chunks.map((c) =>
        c.state === "cut" ? `<span class="va-unsaid">${esc(c.text)}</span>` : esc(c.text)).join("")
        : esc(m.text);
      return `<div class="${cls}"><div class="va-bubble">${said}</div>` +
        `<div class="va-tags">${esc(L.assistant)} ${tags.join(" ")}</div></div>`;
    });
    const stick = ui.chat.scrollHeight - ui.chat.scrollTop - ui.chat.clientHeight < 60;
    ui.chat.innerHTML = rows.join("");
    if (stick || s.phase !== "done") ui.chat.scrollTop = ui.chat.scrollHeight;
    const hearing = s.userSpeaking;
    ui.live.className = "va-live" + (hearing ? " on" : "");
    ui.liveText.textContent = hearing ? L.user_talking : (s.toolsRunning ? L.tools_running : "");
  }

  // The mascot's state: speaking (its audio plays), listening (the user talks), thinking (the model or a
  // tool is working), idle, or off (no call); the captions are each side's latest words.
  function renderStage() {
    if (!character) return;
    const live = s && ["connecting", "live", "finishing"].includes(s.phase);
    let state = "off";
    if (live && s.speaking.size) state = "speaking";
    else if (live && s.userSpeaking) state = "listening";
    else if (live && (s.toolsRunning || s.segs.llm.some((x) => x.end === null) || !s.llmReady)) state = "thinking";
    else if (live) state = "idle";
    ui.mascot.setAttribute("class", `va-mascot ${state}`);
    ui.mascotState.textContent = (L.mascot_states || {})[state] || "";
    ui.root.classList.toggle("calling", Boolean(live));
    ui.call.classList.toggle("live", Boolean(live));
    ui.call.querySelector(".va-icon").textContent = live ? "call_end" : "call";
    ui.call.disabled = ui.mic.disabled && ui.stop.disabled;
    ui.ai.hidden = Boolean(live) || ui.demo.disabled;
    ui.callStatus.className = "va-call-status" + (s && s.error ? " va-error" : "");
    ui.callStatus.textContent = live || (s && s.error) ? statusText() : "";
    const last = (role) => {
      const m = s ? [...s.messages].reverse().find((x) => x.role === role && x.text) : null;
      return m ? m.text : "";
    };
    ui.capUser.textContent = last("user");
    ui.capAsst.textContent = last("asst");
  }

  // A scenario call (voice_scenarios.py): what the business's system holds now, and the check
  // against the caller's role card.
  function renderScene() {
    const v = (s && s.scene) || data.scene;  // before a call: the page's empty order and checklist
    if (!v) { ui.scene.innerHTML = ""; ui.scene.className = "va-scene"; return; }
    const lines = (v.lines || []).map((x) => `<li>${esc(x)}</li>`).join("") ||
      `<li class="va-note">${esc(L.scene_empty || "—")}</li>`;
    const checks = ((v.check || {}).items || []).map((c) =>
      `<li class="${c.ok ? "ok" : "no"}"><span class="va-icon">${c.ok ? "check_circle" : "radio_button_unchecked"}</span>` +
      `${esc(c.what)}</li>`).join("");
    const ok = (v.check || {}).ok;
    ui.scene.className = "va-scene on" + (ok ? " pass" : "");
    ui.scene.innerHTML =
      `<div class="va-head"><span class="va-icon">storefront</span><span>${esc(v.name)}` +
      ` · ${esc(v.status || "")}</span></div><ul class="va-scene-lines">${lines}</ul>` +
      `<div class="va-scene-check"><b>${esc(ok ? (L.scene_pass || "達成") : (L.scene_goal || "角色卡目標"))}</b>` +
      `<ul>${checks}</ul></div>`;
  }

  function renderCards() {
    const cards = s ? Object.values(s.cards) : [];
    if (!cards.length) {
      ui.cards.innerHTML = `<div class="va-note">${esc(L.no_tools)}</div>`;
      return;
    }
    ui.cards.innerHTML = cards.map((c) => {
      const running = c.ok === null;
      const cls = `va-card${running ? " running" : c.ok ? "" : " failed"}`;
      const icon = running ? `<span class="va-icon va-spin">progress_activity</span>`
        : `<span class="va-icon">${c.ok ? "check_circle" : "error"}</span>`;
      const cached = !running && c.ok && c.seconds !== undefined && c.seconds < 0.05;
      const took = running ? `${(sessionNow() - c.start).toFixed(1)} s…`
        : secs(c.seconds) + (cached ? ` · ${L.cached}` : "");
      const args = Object.entries(c.args || {}).map(([k, v]) => `${k}=${v}`).join(", ");
      let body = "";
      const r = c.result || {};
      if (!running && r.error) body = `<div class="va-result">${esc(r.error)}</div>`;
      else if (!running && c.name === "search_places") {
        const places = (r.places || []).slice(0, 5).map((p) =>
          `<li>${esc(p.name)} · ${esc(p.distance_m)} m` +
          `${p.opening_hours ? " · " + esc(p.opening_hours) : ""}</li>`).join("");
        body = `<div class="va-result">${esc(r.note || "")}<ol>${places}</ol></div>` +
          `<div class="va-attr">${esc(r.attribution || "")} · ${esc((r.sources || []).join(", "))}</div>`;
      } else if (!running) {
        body = `<div class="va-result">${esc(c.summary || "")}</div>` +
          (r.source ? `<div class="va-attr">${esc(r.source)}</div>` : "");
      } else {
        body = `<div class="va-result">${esc(L.tool_running)}</div>`;
      }
      return `<div class="${cls}"><div class="va-card-top">${icon}<span>${esc(c.name)}</span>` +
        `<span class="va-secs">${esc(took)}</span></div>` +
        `<span class="va-args">${esc(args)}</span>${body}</div>`;
    }).join("");
  }

  function renderTimeline() {
    if (!s || s.lastT === null) {
      ui.timeline.innerHTML = `<div class="va-note">${esc(L.no_timeline)}</div>`;
      return;
    }
    const now = sessionNow();
    const t0 = Math.max(Math.min(s.firstT === null ? now : s.firstT, now) - 0.5, 0);
    const span = Math.max(now - t0, 5);
    const pos = (t) => `${(100 * (t - t0)) / span}%`;
    const wid = (a, b) => `${Math.max((100 * (b - a)) / span, 0.4)}%`;
    const seg = (cls, a, b, title) => `<div class="va-seg ${cls}" title="${esc(title)}" ` +
      `style="left:${pos(a)};width:${wid(a, b === null ? now : b)}"></div>`;
    const lanes = [
      [L.lane_user, s.segs.user.map((x) => seg("user" + (x[1] === null ? " running" : ""),
                                                 x[0], x[1], L.lane_user))],
      [L.lane_llm, s.segs.llm.map((x) => seg("llm" + (x.end === null ? " running" : ""),
                                               x.start, x.end, x.what))],
      [L.lane_asst, s.segs.asst.map((x) => seg(`asst ${x.kind}${x.cut ? " cut" : ""}`,
                                                 x.start, x.end, x.text || ""))],
      [L.lane_tool, s.segs.tool.map((x) => seg("tool" + (x.end === null ? " running" : ""),
                                                 x.start, x.end, x.name))],
    ];
    const ticks = [];
    const step = span > 60 ? 10 : span > 25 ? 5 : 2;
    for (let t = Math.ceil(t0 / step) * step; t <= now; t += step) {
      ticks.push(`<span style="left:${pos(t)}">${t}s</span>`);
    }
    ui.timeline.innerHTML = lanes.map(([name, bars]) =>
      `<div class="va-lane"><span>${esc(name)}</span><div class="va-track">${bars.join("")}` +
      `</div></div>`).join("") + `<div class="va-axis">${ticks.join("")}</div>`;
  }

  function renderMetrics() {
    const turns = s ? Object.values(s.turns) : [];
    if (!turns.length) {
      ui.metrics.innerHTML = `<div class="va-note">${esc(L.metrics_note)}</div>`;
      return;
    }
    const head = `<tr><th>${esc(L.m_turn)}</th><th>${esc(L.m_asr)}</th><th>${esc(L.m_llm)}</th>` +
      `<th>${esc(L.m_response)}</th><th>${esc(L.m_tool)}</th><th>${esc(L.m_answer)}</th></tr>`;
    const rows = turns.map((t) => `<tr><td>${esc(t.user)}</td><td>${secs(t.asr_s)}</td>` +
      `<td>${secs(t.llm_first_s)}</td><td><b>${secs(t.response_s)}</b></td>` +
      `<td>${secs(t.tool_s)}</td><td>${secs(t.answer_s)}</td></tr>`).join("");
    ui.metrics.innerHTML = `<table>${head}${rows}</table>` +
      `<div class="va-note">${esc(L.metrics_note)}</div>`;
  }

  // -- audio out ------------------------------------------------------------------------------

  function send(obj) {
    try {
      if (s.ws && s.ws.readyState === 1) s.ws.send(JSON.stringify(obj));
    } catch (e) { /* closed */ }
  }

  function enqueueAudio(ev) {
    const bytes = b64bytes(ev.wav);
    s.decodeChain = s.decodeChain.then(() => s.ctx.decodeAudioData(bytes.buffer)).then((buf) => {
      if (s.stopped.has(ev.speech_id)) {
        send({ type: "played", speech_id: ev.speech_id, seq: ev.seq, stopped: true });
        return;
      }
      s.lastPiece = performance.now();
      (s.lastPieceOf = s.lastPieceOf || {})[ev.speech_id] = s.lastPiece;
      const item = { sid: ev.speech_id, seq: ev.seq, buffer: buf };
      if (s.demo && !s.made[ev.speech_id]) {
        (s.held[ev.speech_id] = s.held[ev.speech_id] || []).push(item);
        return;
      }
      s.queue.push(item);
      playNext();
    }).catch(() => send({ type: "played", speech_id: ev.speech_id, seq: ev.seq }));
  }

  function chunk(sid, seq) {
    const m = s.messages.find((x) => x.role === "asst" && x.sid === sid);
    return m && m.chunks ? m.chunks.find((c) => c.seq === seq) : null;
  }

  // Speech arrives in pieces as the model makes it. A model that makes speech barely faster than
  // it plays (Qwen3-Omni: 0.67-0.8 s per second of speech alone, 1.2-1.5 s with any other work
  // on the Mac, measured 2026-11-05) ran dry after every 0.6 s piece and stuttered. So a speech
  // starts once PREBUFFER_S of it is queued, or once no new piece has come for SETTLE_MS (it is
  // short, or finished); after running dry it waits the same way, pausing now and then instead
  // of stuttering. Speech made faster than real time (the cascade's TTS) is hardly delayed.
  const PREBUFFER_S = 2.0;
  const SETTLE_MS = 1500;
  // 12-21: settling is per speech, and a fully made one plays at once: a short filler (「好的。」)
  // waited 7 s while the answer behind it was still arriving piece by piece.
  function primed() {
    const sid = s.queue[0].sid;
    if (s.flowing === sid || s.made[sid]) return true;
    const queued = s.queue.filter((q) => q.sid === sid).reduce((t, q) => t + q.buffer.duration, 0);
    const last = (s.lastPieceOf || {})[sid] || s.lastPiece;
    return queued >= PREBUFFER_S || performance.now() - last >= SETTLE_MS;
  }

  function playNext() {
    if (s.current || !s.queue.length || !s.ctx) return;
    if (!primed()) {
      clearTimeout(s.primeTimer);
      s.primeTimer = setTimeout(playNext, 100);
      return;
    }
    const item = s.queue.shift();
    s.flowing = item.sid;
    const c = chunk(item.sid, item.seq);
    if (c) c.state = "playing";
    const source = s.ctx.createBufferSource();
    source.buffer = item.buffer;
    source.connect(s.ctx.destination);
    item.source = source;
    s.current = item;
    source.onended = () => {
      if (s.current !== item) return;
      s.current = null;
      if (!s.queue.length || s.queue[0].sid !== item.sid) s.flowing = null;  // ran dry, or ended
      const done = chunk(item.sid, item.seq);
      if (done) done.state = "played";
      send({ type: "played", speech_id: item.sid, seq: item.seq });
      playNext();
    };
    if (!s.speechStart[item.sid]) s.speechStart[item.sid] = performance.now();
    send({ type: "playing", speech_id: item.sid, seq: item.seq });
    source.start();
  }

  function bargeIn(ids) {
    ids.forEach((id) => {
      s.stopped.add(id);
      const m = s.messages.find((x) => x.role === "asst" && x.sid === id);
      (m && m.chunks ? m.chunks : []).forEach((c) => {
        if (c.state === "queued") c.state = "cut";
      });
    });
    if (s.flowing && s.stopped.has(s.flowing)) s.flowing = null;
    ids.forEach((id) => {
      (s.held[id] || []).forEach((item) => send({ type: "played", speech_id: item.sid, seq: item.seq, stopped: true }));
      delete s.held[id];
    });
    if (s.current && s.stopped.has(s.current.sid)) {
      const item = s.current;
      s.current = null;
      item.source.onended = null;
      try { item.source.stop(); } catch (e) { /* already stopped */ }
      send({ type: "played", speech_id: item.sid, seq: item.seq, stopped: true });
    }
    s.queue = s.queue.filter((item) => {
      if (!s.stopped.has(item.sid)) return true;
      send({ type: "played", speech_id: item.sid, seq: item.seq, stopped: true });
      return false;
    });
    playNext();
  }

  // -- events from the gateway -------------------------------------------------------------------

  function asstMessage(ev) {
    let m = s.messages.find((x) => x.role === "asst" && x.sid === ev.speech_id);
    if (!m) {
      const partial = s.messages.findIndex((x) => x.role === "user" && x.partial);
      m = { role: "asst", sid: ev.speech_id, turn: ev.turn, kind: ev.kind, text: "", cut: false };
      // A reply to words still being transcribed (a cloud model answers before its transcript
      // is final) goes after them; any other reply stays above the "hearing" bubble.
      const pending = partial >= 0 ? s.messages[partial] : null;
      const answersIt = pending && pending.turn != null && ev.turn != null && ev.turn >= pending.turn;
      if (partial >= 0 && !answersIt) s.messages.splice(partial, 0, m);
      else s.messages.push(m);
    }
    return m;
  }

  function onEvent(ev) {
    if (!s) return;
    if (typeof ev.t === "number") {
      s.lastT = ev.t;
      s.lastLocal = performance.now();
    }
    if (ev.type !== "audio") s.events.push(ev);
    switch (ev.type) {
      case "ready":
        s.ready = true;
        s.asrLoad = ev.load_seconds;
        s.appendOnly = !!ev.append_only;
        if (s.mode === "mic") startMic();
        else startFeeder();
        break;
      case "llm_ready":
        s.llmReady = true;
        s.llmLoad = ev.seconds;
        break;
      case "error":
        if (!s.ready) return fail(ev.error || L.closed);
        s.error = ev.error;
        break;
      case "vad":
        if (s.firstT === null) s.firstT = ev.at;
        if (ev.state === "start") {
          s.userSpeaking = true;
          s.segs.user.push([ev.at, null]);
        } else {
          s.userSpeaking = false;
          const open = s.segs.user.find((x) => x[1] === null);
          if (open) open[1] = ev.at;
        }
        break;
      case "user_partial": {
        let m = s.messages.find((x) => x.role === "user" && x.partial);
        if (!m) { m = { role: "user", text: "", partial: true }; s.messages.push(m); }
        m.text = ev.text;
        if (ev.turn != null) m.turn = ev.turn;
        break;
      }
      case "user_final": {
        let m = s.messages.find((x) => x.role === "user" && x.partial);
        if (!m) { m = { role: "user" }; s.messages.push(m); }
        Object.assign(m, { text: ev.text, partial: false, turn: ev.turn });
        s.finals += 1;
        s.lastFinalTurn = ev.turn;
        s.idleMark = s.idleCount;
        break;
      }
      case "llm":
        if (ev.phase === "start") s.segs.llm.push({ start: ev.t, end: null, what: ev.what });
        else {
          const open = s.segs.llm.find((x) => x.end === null);
          if (open) open.end = ev.t;
        }
        break;
      case "assistant": {
        const m = asstMessage(ev);
        m.text = ev.text;
        m.kind = ev.kind;
        s.speechKind[ev.speech_id] = { kind: ev.kind, turn: ev.turn };
        if (!s.speechAt[ev.speech_id]) s.speechAt[ev.speech_id] = performance.now();
        if (ev.final) {
          // fully made: the held pieces play now, any still decoding go straight to the queue
          s.decodeChain = s.decodeChain.then(() => {
            s.made[ev.speech_id] = true;
            const held = s.held[ev.speech_id] || [];
            delete s.held[ev.speech_id];
            if (!s.stopped.has(ev.speech_id)) s.queue.push(...held);
            playNext();
          });
        }
        break;
      }
      case "audio": {
        if (!s.speechAt[ev.speech_id]) s.speechAt[ev.speech_id] = performance.now();
        const m = asstMessage(ev);
        m.kind = ev.kind;
        m.chunks = m.chunks || [];
        m.chunks.push({ seq: ev.seq, text: ev.text, state: "queued" });
        s.speechKind[ev.speech_id] = { kind: ev.kind, turn: ev.turn };
        enqueueAudio(ev);
        break;
      }
      case "speaking": {
        let seg = s.segs.asst.find((x) => x.sid === ev.speech_id);
        if (ev.on) {
          s.speaking.add(ev.speech_id);
          if (!seg) {
            const info = s.speechKind[ev.speech_id] || {};
            seg = { sid: ev.speech_id, start: ev.t, end: null, kind: info.kind, cut: false };
            s.segs.asst.push(seg);
          }
        } else {
          s.speaking.delete(ev.speech_id);
          if (seg && seg.end === null) seg.end = ev.t;
        }
        break;
      }
      case "barge_in":
        bargeIn(ev.speech_ids || []);
        (ev.speech_ids || []).forEach((id) => {
          s.speaking.delete(id);
          const m = s.messages.find((x) => x.role === "asst" && x.sid === id);
          if (m) m.cut = true;
          const seg = s.segs.asst.find((x) => x.sid === id);
          if (seg) { seg.cut = true; if (seg.end === null) seg.end = ev.at; }
        });
        s.bargeIns += 1;
        break;
      case "scenario_state":
        s.scene = ev;
        break;
      case "tool_start":
        s.cards[ev.call_id] = { ...ev, ok: null };
        s.toolCount += 1;
        s.segs.tool.push({ id: ev.call_id, start: ev.start, end: null, name: ev.name });
        s.toolsRunning += 1;
        break;
      case "tool_end": {
        Object.assign(s.cards[ev.call_id] || {}, ev);
        const seg = s.segs.tool.find((x) => x.id === ev.call_id);
        if (seg) seg.end = ev.end;
        s.toolsRunning = Math.max(s.toolsRunning - 1, 0);
        break;
      }
      case "turn":
        s.turns[ev.turn] = ev;
        break;
      case "idle":
        s.idleCount += 1;
        break;
      case "sim_line":
        s.simLine = ev;
        break;
      case "done":
        finish(ev);
        return;
      default:
        break;
    }
    render();
  }

  function finish(ev) {
    s.phase = "done";
    clearInterval(s.timer);
    clearInterval(s.feedTimer);
    teardownMic();
    s.speaking.clear();
    render();
    setTriggerValue("session", {
      id: s.id, mode: s.mode, params: s.params, started_at: s.startedAt,
      asr_load_s: s.asrLoad, llm_load_s: s.llmLoad, barge_ins: s.bargeIns,
      summary: ev.summary,
      messages: s.messages.filter((m) => !m.partial).map((m) => ({
        role: m.role, text: m.text, turn: m.turn, kind: m.kind, cut: !!m.cut,
        unsaid: (m.chunks || []).filter((c) => c.state === "cut").map((c) => c.text).join(""),
      })),
    });
  }

  function fail(message) {
    if (!s || s.phase === "done") return;
    s.error = message;
    s.phase = "failed";
    clearInterval(s.timer);
    clearInterval(s.feedTimer);
    teardownMic();
    try { s.ws && s.ws.close(); } catch (e) { /* closed */ }
    render();
  }

  // -- audio in: microphone -------------------------------------------------------------------------

  function sendPcm(chunk) {
    s.sent += chunk.length;
    if (s.ws && s.ws.readyState === 1) s.ws.send(chunk.buffer);
  }

  function teardownMic() {
    if (!s) return;
    try { s.stream && s.stream.getTracks().forEach((t) => t.stop()); } catch (e) { /* gone */ }
    try { s.micNode && s.micNode.disconnect(); } catch (e) { /* gone */ }
    s.stream = null;
    s.micNode = null;
  }

  function push(x) {
    for (let i = 0; i < x.length; i++) {
      s.acc += x[i];
      s.cnt += 1;
      s.phaseIn += 1;
      if (s.phaseIn >= s.ratio) {
        const v = Math.max(-1, Math.min(1, s.acc / s.cnt));
        s.pending.push(Math.round(v * 32767));
        s.acc = 0;
        s.cnt = 0;
        s.phaseIn -= s.ratio;
      }
    }
    while (s.pending.length >= FRAME) sendPcm(Int16Array.from(s.pending.splice(0, FRAME)));
    if (s.sent / RATE >= MAX_SECONDS) stop();
  }

  async function startMic() {
    try {
      // Echo cancellation on: the assistant talks through the speakers while the mic is open.
      s.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false,
                 autoGainControl: false },
      });
    } catch (e) {
      const denied = e && (e.name === "NotAllowedError" || e.name === "SecurityError");
      fail(denied ? L.denied : `${L.no_mic} (${e && e.name ? e.name : e})`);
      return;
    }
    s.ratio = s.ctx.sampleRate / RATE;
    const source = s.ctx.createMediaStreamSource(s.stream);
    const mute = s.ctx.createGain();
    mute.gain.value = 0;
    mute.connect(s.ctx.destination);
    if (s.ctx.audioWorklet && window.AudioWorkletNode) {
      const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
      await s.ctx.audioWorklet.addModule(url);
      const node = new AudioWorkletNode(s.ctx, "lal-va-capture");
      node.port.onmessage = (e) => s && s.phase === "live" && push(e.data);
      source.connect(node);
      node.connect(mute);
      s.micNode = node;
    } else {
      const node = s.ctx.createScriptProcessor(4096, 1, 1);
      node.onaudioprocess = (e) =>
        s && s.phase === "live" && push(e.inputBuffer.getChannelData(0).slice(0));
      source.connect(node);
      node.connect(mute);
      s.micNode = node;
    }
    render();
  }

  // -- audio in: the scripted demo ----------------------------------------------------------------

  function startFeeder() {
    // A virtual microphone: one 100 ms frame per 100 ms of wall time, silence unless a demo
    // line is being "spoken" (that line is also played aloud).
    s.feedStart = performance.now();
    s.framesSent = 0;
    s.feedTimer = setInterval(() => {
      if (!s || s.phase !== "live") return;
      const due = Math.floor((performance.now() - s.feedStart) / 100);
      while (s.framesSent < due) {
        const frame = new Int16Array(FRAME);
        const line = s.feeding;
        if (line) {
          if (line.pos === 0) playLine(line);
          frame.set(line.pcm.subarray(line.pos, line.pos + FRAME));
          line.pos += FRAME;
          if (line.pos >= line.pcm.length) { s.feeding = null; line.done(); }
        }
        sendPcm(frame);
        s.framesSent += 1;
      }
    }, 25);
    runDemo();
  }

  function playLine(line) {
    const buf = s.ctx.createBuffer(1, line.pcm.length, RATE);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < line.pcm.length; i++) ch[i] = line.pcm[i] / 32768;
    const src = s.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(s.ctx.destination);
    src.start();
  }

  function speak(line) {
    return new Promise((resolve) => {
      s.feeding = { pcm: line.pcm, pos: 0, done: resolve };
    });
  }

  // The test script says a line only once the assistant is completely done with the last one:
  // every reply it began after the line is fully made and played, nothing is looking things
  // up, an "idle" has come since, and 1 s has passed. After a lookup it also waits for the
  // spoken answer. Each wait gives up after a while, so a model that stays silent does not
  // stall the script. (In this mode each reply is played only once fully made, see enqueueAudio,
  // so a model that makes speech slowly still sounds whole; its timings are measured where it
  // is made, so the comparison between models is unaffected.)
  function mineSince(t0) {
    return Object.entries(s.speechAt).filter(([, at]) => at >= t0).map(([sid]) => sid);
  }
  async function answered(t0, toolsBefore, idleBefore) {
    // a duplex model may decide to stay quiet (MiniCPM-o on 「謝謝你，再見」): then on to
    // the next line instead of waiting for a reply and an idle that never come
    if (!(await until(() => mineSince(t0).length > 0, 45000))) return;
    if (s.toolCount > toolsBefore) {
      await until(() => mineSince(t0).some((sid) => (s.speechKind[sid] || {}).kind === "answer"), 120000);
    }
    await until(() => {
      const mine = mineSince(t0);
      return mine.every((sid) => s.made[sid] || s.stopped.has(sid)) && !Object.keys(s.held).length
        && !s.current && !s.queue.length && !s.toolsRunning && s.idleCount > idleBefore;
    }, 240000);
    await sleep(1000);
  }

  async function until(test, ms) {
    const end = performance.now() + ms;
    while (performance.now() < end) {
      if (!s || s.phase !== "live") return false;
      if (test()) return true;
      await sleep(50);
    }
    return false;
  }

  async function runSim() {
    // A simulated user (an LLM playing the user, local_llm/user_sim.py): after each reply the
    // gateway writes and speaks the next line from the conversation so far and the goal.
    const sim = data.demo.sim;
    await until(() => s.llmReady, 120000);
    await sleep(800);
    for (let i = 0; i < sim.max_turns; i++) {
      if (!s || s.phase !== "live") return;
      s.simLine = null;
      s.demoStep = `${L.sim_thinking} ${i + 1}/${sim.max_turns}`;
      render();
      send({ type: "sim_next", goal: sim.goal, voice: sim.voice, lang: sim.lang });
      await until(() => s.simLine, 90000);
      const line = s.simLine;
      if (!line || !line.text || !line.pcm) break;
      s.demoStep = `${L.demo_step} ${i + 1}: ${line.text}`;
      render();
      const before = s.finals;
      const toolsBefore = s.toolCount;
      const idleBefore = s.idleCount;
      const t0 = performance.now();
      await speak({ text: line.text, pcm: pcm16(line.pcm) });
      await until(() => s.finals > before, 15000);
      await answered(t0, toolsBefore, idleBefore);
      if (line.done) break;
    }
    s.demoStep = null;
    await sleep(500);
    stop();
  }

  // The barge line ("好，那就第一家吧") picks the first place, so it waits until the spoken
  // answer has said that place: the sentence piece naming it has played to its end. Said
  // 2.2 s into the answer it came while the assistant was still on 「內湖附近有幾間不錯的
  // 早午餐店」, before any place. If the answer never names the first place as the lookup
  // spells it, the first piece played out and barge_after_ms will do.
  function namedFirst(turn) {
    const m = s.messages.find((x) => x.role === "asst" && x.kind === "answer" && x.turn === turn);
    if (!m || !m.chunks || !s.speechStart[m.sid]) return false;
    const cards = Object.values(s.cards).filter((c) => c.name === "search_places");
    const card = cards[cards.length - 1];
    const places = (card && card.result && card.result.places) || [];
    const name = places.length ? String(places[0].name || "").replace(/\s+/g, "") : "";
    const chunks = [...m.chunks].sort((a, b) => a.seq - b.seq);
    const starts = chunks.map((c, i) => (c.text ? i : -1)).filter((i) => i >= 0);  // piece starts
    const played = (upto) => chunks.slice(0, upto).every((c) => c.state === "played");
    const at = name ? starts.findIndex((i) => chunks[i].text.replace(/\s+/g, "").includes(name)) : -1;
    if (at >= 0) {
      const end = at + 1 < starts.length ? starts[at + 1] : chunks.length;
      return played(end) && (end < chunks.length || s.made[m.sid]);
    }
    const firstEnd = starts.length > 1 ? starts[1] : chunks.length;
    return played(firstEnd) && performance.now() - s.speechStart[m.sid] > data.demo.barge_after_ms
      && (starts.length > 1 || s.made[m.sid]);
  }

  async function runDemo() {
    if (data.demo.sim) return runSim();
    const lines = data.demo.lines.map((l) => ({ ...l, pcm: pcm16(l.pcm) }));
    await until(() => s.llmReady, 120000);
    await sleep(800);
    // Without barge-in the assistant would not stop for the interrupting line and both would
    // talk at once: then that line too waits for the reply, like the others.
    const interrupts = Boolean(data.params.barge);
    const normal = interrupts ? lines.filter((l) => !l.barge) : lines;
    const barge = interrupts ? lines.find((l) => l.barge) : null;
    for (let i = 0; i < normal.length; i++) {
      if (!s || s.phase !== "live") return;
      s.demoStep = `${L.demo_step} ${i + 1}/${normal.length}: ${normal[i].text}`;
      render();
      const before = s.finals;
      const toolsBefore = s.toolCount;
      const idleBefore = s.idleCount;
      const t0 = performance.now();
      await speak(normal[i]);
      const last = i === normal.length - 1;
      if (last && barge) {
        // Interrupt while the assistant reads out the list.
        await until(() => s.finals > before, 15000);
        const turn = s.lastFinalTurn;
        await until(() => namedFirst(turn) || s.idleCount > s.idleMark, 60000);
        s.demoStep = `${L.demo_barge}: ${barge.text}`;
        render();
        const bargeBefore = s.finals;
        const bargeTools = s.toolCount;
        const bargeIdle = s.idleCount;
        const bargeT0 = performance.now();
        await speak(barge);
        await until(() => s.finals > bargeBefore, 15000);
        await answered(bargeT0, bargeTools, bargeIdle);
      } else {
        await until(() => s.finals > before, 15000);
        await answered(t0, toolsBefore, idleBefore);
      }
    }
    s.demoStep = null;
    await sleep(500);
    stop();
  }

  // -- session --------------------------------------------------------------------------------------

  async function start(mode) {
    const old = store[data.key];
    if (old && old.ws) { try { old.ws.close(); } catch (e) { /* closed */ } }
    s = store[data.key] = {
      id: `${Date.now()}`, mode, params: data.params, startedAt: new Date().toISOString(),
      mountId, phase: "connecting", error: null, ready: false, llmReady: false,
      messages: [], cards: {}, turns: {}, events: [], speaking: new Set(),
      segs: { user: [], llm: [], asst: [], tool: [] }, speechKind: {}, speechStart: {},
      queue: [], current: null, flowing: null, lastPiece: 0, primeTimer: null,
      // test-script mode: each reply is held until it is fully made, then played whole (fair
      // timings between models); a scenario's AI caller (character view) hears it as it comes,
      // like a real call, so the agent does not go quiet for the length of its whole reply
      demo: mode === "demo" && !character, held: {}, made: {}, speechAt: {},
      stopped: new Set(), decodeChain: Promise.resolve(),
      finals: 0, idleCount: 0, idleMark: 0, lastFinalTurn: null, bargeIns: 0, toolsRunning: 0, toolCount: 0,
      userSpeaking: false, lastT: null, lastLocal: 0, firstT: null, demoStep: null,
      pending: [], sent: 0, acc: 0, cnt: 0, phaseIn: 0, ratio: 3, feeding: null,
    };
    // One AudioContext for playback (and the mic), made inside the click so it may play.
    s.ctx = new AudioContext();
    try { await s.ctx.resume(); } catch (e) { /* plays once allowed */ }
    s.timer = setInterval(() => { if (s.phase === "live") render(); }, 250);
    render();
    const p = data.params;
    const query = new URLSearchParams({
      asr: p.asr, llm: p.llm, voice: p.voice, rate: String(p.rate || 0),
      net: p.net ? "1" : "0", barge: p.barge ? "1" : "0", s2tw: "1",
      engine: p.engine || "cascade", captions: p.captions === false ? "0" : "1",
      hear: p.hear ? "1" : "0", scenario: p.scenario || "",
      held: mode === "demo" && !character ? "1" : "0",  // replies played once fully made (enqueueAudio)
    });
    let ws;
    try {
      ws = new WebSocket(`${data.ws_url}?${query}`);
    } catch (e) {
      return fail(L.no_gateway);
    }
    s.ws = ws;
    ws.binaryType = "arraybuffer";
    ws.onopen = () => { s.phase = "live"; render(); };
    ws.onmessage = (m) => onEvent(JSON.parse(m.data));
    ws.onerror = () => fail(L.no_gateway);
    ws.onclose = () => {
      if (s && s.ws === ws && s.phase !== "done" && s.phase !== "failed") fail(L.closed);
    };
  }

  function stop() {
    if (!s || (s.phase !== "live" && s.phase !== "connecting")) return;
    s.phase = "finishing";
    clearInterval(s.feedTimer);
    teardownMic();
    if (s.pending.length) sendPcm(Int16Array.from(s.pending.splice(0)));
    send({ type: "stop" });
    render();
  }

  ui.mic.onclick = () => start("mic");
  ui.demo.onclick = () => start("demo");
  ui.stop.onclick = stop;
  render();
  return () => {
    // Unmounted: when no newer mount of this component follows (a rerun mounts it again
    // at once), the page was left: stop listening and talking.
    setTimeout(() => {
      const cur = store[data.key];
      if (!cur || cur.mountId !== mountId || parentElement.isConnected) return;
      if (["connecting", "live", "finishing"].includes(cur.phase)) {
        clearInterval(cur.timer);
        clearInterval(cur.feedTimer);
        try { cur.stream && cur.stream.getTracks().forEach((t) => t.stop()); } catch (e) { /* */ }
        try { cur.ws && cur.ws.close(); } catch (e) { /* closed */ }
        try { cur.ctx && cur.ctx.close(); } catch (e) { /* closed */ }
        cur.phase = "failed";
        cur.error = L.closed;
      }
    }, 600);
  };
}
