#pragma once

namespace mp {

inline const char* kWebUiHtml = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>minicpm-polaris · RX 550 Inference Engine</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #121722; --panel2: #181f2e; --border: #263044;
    --text: #e6edf7; --muted: #8a97ad; --accent: #f97316; --accent2: #38bdf8;
    --ok: #22c55e; --warn: #eab308; --bad: #ef4444; --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text); font-family: system-ui, -apple-system, sans-serif; }
  .app { display: grid; grid-template-columns: 1fr 340px; height: 100vh; }
  @media (max-width: 900px) { .app { grid-template-columns: 1fr; grid-template-rows: 1fr auto; } .side { max-height: 44vh; border-left: 0; border-top: 1px solid var(--border); } }
  .main { display: flex; flex-direction: column; min-width: 0; height: 100%; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 12px 18px; border-bottom: 1px solid var(--border); background: var(--panel); gap: 12px; }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; letter-spacing: .2px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); }
  .badge { font-family: var(--mono); font-size: 11px; padding: 3px 8px; border-radius: 999px; border: 1px solid var(--border); background: var(--panel2); color: var(--muted); white-space: nowrap; }
  .badge.safe { border-color: rgba(34,197,94,.45); color: #86efac; background: rgba(34,197,94,.1); }
  .badge.fast { border-color: rgba(234,179,8,.45); color: #fde047; background: rgba(234,179,8,.1); }
  .chat { flex: 1; overflow-y: auto; padding: 18px; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 82%; padding: 11px 14px; border-radius: 12px; line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; font-size: 14px; }
  .msg.user { align-self: flex-end; background: #1e293b; border: 1px solid #334155; }
  .msg.assistant { align-self: flex-start; background: var(--panel); border: 1px solid var(--border); }
  .msg .meta { font-family: var(--mono); font-size: 11px; color: var(--muted); margin-top: 6px; }
  .composer { border-top: 1px solid var(--border); background: var(--panel); padding: 12px 16px; display: flex; flex-direction: column; gap: 8px; }
  .row { display: flex; gap: 8px; align-items: flex-end; }
  textarea { flex: 1; resize: none; min-height: 44px; max-height: 140px; border-radius: 10px; border: 1px solid var(--border); background: var(--bg); color: var(--text); padding: 10px 12px; font: inherit; font-size: 14px; outline: none; }
  textarea:focus { border-color: var(--accent2); }
  button { border: 1px solid var(--border); background: var(--panel2); color: var(--text); border-radius: 10px; padding: 10px 14px; font-weight: 600; cursor: pointer; font-size: 13px; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #111; }
  button.primary:disabled { opacity: .45; cursor: not-allowed; }
  button.danger { border-color: rgba(239,68,68,.5); color: #fca5a5; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12px; color: var(--muted); }
  .controls input[type=number] { width: 64px; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 3px 6px; font-family: var(--mono); }
  .side { background: var(--panel); border-left: 1px solid var(--border); padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
  .card { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .card h3 { margin: 0 0 8px 0; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); display: flex; justify-content: space-between; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .kpi { background: rgba(0,0,0,.2); border: 1px solid rgba(255,255,255,.04); border-radius: 8px; padding: 8px; }
  .kpi .v { font-family: var(--mono); font-size: 18px; font-weight: 700; color: var(--text); }
  .kpi .l { font-size: 11px; color: var(--muted); }
  .bar-wrap { margin-top: 6px; }
  .bar-label { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  .bar { position: relative; height: 9px; border-radius: 999px; background: #0d111a; border: 1px solid var(--border); overflow: hidden; }
  .fill { height: 100%; border-radius: 999px; transition: width .25s ease; }
  .fill.accent { background: linear-gradient(90deg, #ea580c, #fb923c); }
  .fill.sky { background: linear-gradient(90deg, #0284c7, #38bdf8); }
  .fill.vram { background: linear-gradient(90deg, #16a34a, #22c55e); }
  .reserve { position: absolute; top: 0; right: 0; height: 100%; background: repeating-linear-gradient(45deg, rgba(234,179,8,.28), rgba(234,179,8,.28) 4px, rgba(234,179,8,.08) 4px, rgba(234,179,8,.08) 8px); border-left: 1px solid rgba(234,179,8,.7); }
  .ref-mark { position: absolute; top: 0; bottom: 0; width: 2px; background: #f8fafc; opacity: .8; }
  table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 11px; }
  th, td { text-align: right; padding: 4px 3px; border-bottom: 1px solid rgba(255,255,255,.05); }
  th:first-child, td:first-child { text-align: left; max-width: 145px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  th { color: var(--muted); font-weight: 500; }
  .t-warn { color: var(--warn); }
  .t-bad { color: var(--bad); font-weight: 700; }
  .small { font-family: var(--mono); font-size: 11px; color: var(--muted); line-height: 1.45; }
</style>
</head>
<body>
<div class="app">
  <div class="main">
    <header>
      <div class="brand"><span class="dot"></span><span>minicpm-polaris</span><span class="badge" id="backendBadge">loading...</span></div>
      <div style="display:flex;gap:8px;align-items:center;">
        <span class="badge" id="safetyBadge">checking</span>
        <span class="badge" id="ctxBadge">ctx —</span>
      </div>
    </header>
    <div class="chat" id="chat">
      <div class="msg assistant">Ready. MiniCPM-V 4.6 running locally on AMD Polaris via custom OpenCL C kernels. Display-driver safety reserve is active by default so desktop frames stay smooth.</div>
    </div>
    <div class="composer">
      <div class="row">
        <textarea id="input" rows="2" placeholder="Ask something... (Enter to send, Shift+Enter for newline)"></textarea>
        <button class="primary" id="sendBtn">Send</button>
        <button class="danger" id="stopBtn" style="display:none">Stop</button>
        <button id="clearBtn">Clear</button>
      </div>
      <div class="controls">
        <label>Temp <input type="number" id="temp" value="0" min="0" max="2" step="0.1"></label>
        <label>Max tok <input type="number" id="maxTok" value="256" min="1" max="2048" step="16"></label>
        <label><input type="checkbox" id="think"> Think</label>
        <span id="status" style="margin-left:auto;font-family:var(--mono);">idle</span>
      </div>
    </div>
  </div>
  <aside class="side">
    <div class="card">
      <h3>Performance <span id="devName"></span></h3>
      <div class="grid2">
        <div class="kpi"><div class="v" id="kDecode">—</div><div class="l">decode tok/s</div></div>
        <div class="kpi"><div class="v" id="kPrefill">—</div><div class="l">prefill tok/s</div></div>
        <div class="kpi"><div class="v" id="kTtft">—</div><div class="l">TTFT ms</div></div>
        <div class="kpi"><div class="v" id="kBw">—</div><div class="l">eff GB/s</div></div>
      </div>
      <div class="bar-wrap">
        <div class="bar-label"><span>vs Ollama baseline (47.2 tok/s)</span><span id="ollamaPct">—</span></div>
        <div class="bar"><div class="fill accent" id="ollamaFill" style="width:0%"></div><div class="ref-mark" style="left:75%" title="Ollama 47.2 tok/s"></div></div>
      </div>
      <div class="bar-wrap">
        <div class="bar-label"><span>vs RX 550 roof (87.68 GB/s)</span><span id="roofPct">—</span></div>
        <div class="bar"><div class="fill sky" id="roofFill" style="width:0%"></div></div>
      </div>
    </div>
    <div class="card">
      <h3>VRAM &amp; Display Safety <span id="vramHeadroom">—</span></h3>
      <div class="bar-wrap">
        <div class="bar-label"><span id="vramText">—</span><span id="vramReserveText">—</span></div>
        <div class="bar"><div class="fill vram" id="vramFill" style="width:0%"></div><div class="reserve" id="vramReserveBar" style="width:0%"></div></div>
      </div>
      <div class="small" style="margin-top:8px;" id="vramDetail">Weights: — · KV: — · State: —</div>
    </div>
    <div class="card">
      <h3>Kernel Hotspots <span>max ms (&lt;16.6 = 60Hz)</span></h3>
      <table>
        <thead><tr><th>Kernel</th><th>avg µs</th><th>max ms</th><th>GB/s</th></tr></thead>
        <tbody id="profBody"><tr><td colspan="4" style="text-align:center;color:var(--muted);">no profile data yet</td></tr></tbody>
      </table>
    </div>
  </aside>
</div>
<script>
const $ = id => document.getElementById(id);
const messages = [];
let aborter = null;

function addMsg(role, text) {
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  d.textContent = text;
  $('chat').appendChild(d);
  $('chat').scrollTop = $('chat').scrollHeight;
  return d;
}

async function refreshMetrics() {
  try {
    const r = await fetch('/api/metrics');
    if (!r.ok) return;
    const m = await r.json();
    $('backendBadge').textContent = m.backend || 'unknown';
    $('devName').textContent = (m.device || '').slice(0, 22);
    $('ctxBadge').textContent = `ctx ${m.pos ?? 0}/${m.max_ctx ?? 0}`;
    const sb = $('safetyBadge');
    if (m.backend && m.backend.startsWith('opencl')) {
      sb.textContent = m.display_safe ? 'DISPLAY-SAFE' : 'MAX-SPEED';
      sb.className = 'badge ' + (m.display_safe ? 'safe' : 'fast');
    } else {
      sb.textContent = 'CPU';
      sb.className = 'badge';
    }
    if (m.decode_tok_s > 0) {
      $('kDecode').textContent = m.decode_tok_s.toFixed(1);
      $('ollamaPct').textContent = ((m.decode_tok_s / 47.2) * 100).toFixed(0) + '%';
      $('ollamaFill').style.width = Math.min(100, (m.decode_tok_s / 62.93) * 100).toFixed(1) + '%';
    }
    if (m.prefill_tok_s > 0) $('kPrefill').textContent = m.prefill_tok_s.toFixed(1);
    if (m.last_prefill_ms > 0) $('kTtft').textContent = m.last_prefill_ms.toFixed(0);
    if (m.effective_gbps > 0) {
      $('kBw').textContent = m.effective_gbps.toFixed(1);
      $('roofPct').textContent = ((m.effective_gbps / 87.68) * 100).toFixed(0) + '%';
      $('roofFill').style.width = Math.min(100, (m.effective_gbps / 87.68) * 100).toFixed(1) + '%';
    }
    if (m.vram_total_mb > 0) {
      const used = m.vram_used_mb, total = m.vram_total_mb, res = m.vram_reserve_mb || 0;
      const free = Math.max(0, total - used);
      $('vramText').textContent = `${used.toFixed(0)} / ${total.toFixed(0)} MiB`;
      $('vramReserveText').textContent = `reserve ${res.toFixed(0)} MiB`;
      $('vramHeadroom').textContent = `${free.toFixed(0)} MiB free`;
      $('vramFill').style.width = Math.min(100, (used / total) * 100).toFixed(1) + '%';
      $('vramReserveBar').style.width = Math.min(100, (res / total) * 100).toFixed(1) + '%';
      $('vramDetail').textContent = `Raw weights: ${(m.weight_mb||0).toFixed(1)} MiB · KV: ${(m.kv_mb||0).toFixed(1)} MiB · State: ${(m.state_mb||0).toFixed(1)} MiB`;
    } else {
      $('vramDetail').textContent = `Host weights: ${(m.weight_mb||0).toFixed(1)} MiB · KV: ${(m.kv_mb||0).toFixed(1)} MiB · State: ${(m.state_mb||0).toFixed(1)} MiB`;
    }
    if (Array.isArray(m.profiles) && m.profiles.length) {
      const rows = m.profiles.slice(0, 8).map(p => {
        const cls = p.max_ms >= 16.6 ? 't-bad' : (p.max_ms >= 10.0 ? 't-warn' : '');
        return `<tr><td title="${p.name}">${p.name}</td><td>${p.avg_us.toFixed(0)}</td><td class="${cls}">${p.max_ms.toFixed(2)}</td><td>${p.eff_gbps.toFixed(1)}</td></tr>`;
      }).join('');
      $('profBody').innerHTML = rows;
    }
  } catch (_) {}
}

async function send() {
  const text = $('input').value.trim();
  if (!text || aborter) return;
  $('input').value = '';
  messages.push({role: 'user', content: text});
  addMsg('user', text);
  const outEl = addMsg('assistant', '');
  const metaEl = document.createElement('div');
  metaEl.className = 'meta';
  $('sendBtn').disabled = true;
  $('stopBtn').style.display = 'inline-block';
  $('status').textContent = 'streaming...';
  aborter = new AbortController();
  const t0 = performance.now();
  let ttft = 0, full = '', chunks = 0;

  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      signal: aborter.signal,
      body: JSON.stringify({
        model: 'minicpm-v-4.6',
        messages,
        stream: true,
        temperature: parseFloat($('temp').value) || 0,
        max_tokens: parseInt($('maxTok').value, 10) || 256,
        think: $('think').checked
      })
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        try {
          const j = JSON.parse(payload);
          const tok = j.choices?.[0]?.delta?.content || '';
          if (tok) {
            if (!ttft) ttft = performance.now() - t0;
            full += tok;
            chunks++;
            outEl.textContent = full;
            $('chat').scrollTop = $('chat').scrollHeight;
          }
        } catch (_) {}
      }
    }
    messages.push({role: 'assistant', content: full});
    const totalMs = performance.now() - t0;
    const decMs = Math.max(1, totalMs - ttft);
    metaEl.textContent = `${chunks} tok · TTFT ${ttft.toFixed(0)} ms · ${(1000*chunks/decMs).toFixed(1)} tok/s`;
    outEl.appendChild(metaEl);
  } catch (e) {
    if (e.name === 'AbortError') {
      metaEl.textContent = 'stopped';
      outEl.appendChild(metaEl);
    } else {
      outEl.textContent = 'Error: ' + e.message;
    }
  } finally {
    aborter = null;
    $('sendBtn').disabled = false;
    $('stopBtn').style.display = 'none';
    $('status').textContent = 'idle';
    refreshMetrics();
  }
}

$('sendBtn').onclick = send;
$('stopBtn').onclick = () => { if (aborter) aborter.abort(); };
$('clearBtn').onclick = () => {
  messages.length = 0;
  $('chat').innerHTML = '';
  addMsg('assistant', 'Conversation cleared.');
};
$('input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
refreshMetrics();
setInterval(refreshMetrics, 5000);
</script>
</body>
</html>
)HTML";

} // namespace mp
