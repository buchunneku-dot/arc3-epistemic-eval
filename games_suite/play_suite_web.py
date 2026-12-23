"""Zero-dependency local browser player for our original 64x64 benchmark games.

Usage:
    python -m games_suite.play_suite_web --port 8001 --blind
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
import webbrowser

from .palette import PALETTE
from .registry import list_games, make_game

LOCK = threading.Lock()
SESSIONS: dict[str, object] = {}
BLIND = True

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Epistemic-Transfer Bench | Game Suite</title>
<style>
  body { margin:0; background:#0b0d12; color:#e5e7eb; font-family:system-ui,sans-serif; display:flex; flex-direction:column; align-items:center; padding:18px; gap:14px; }
  header { display:flex; flex-wrap:wrap; align-items:center; gap:10px; background:#141821; padding:10px 14px; border-radius:10px; border:1px solid #262c3a; }
  select, input, button { background:#1c2230; color:#f3f4f6; border:1px solid #333c4f; border-radius:6px; padding:6px 10px; font-size:14px; }
  button { cursor:pointer; }
  button:hover { background:#273043; }
  button:disabled { opacity:0.35; cursor:not-allowed; }
  main { display:flex; flex-wrap:wrap; gap:18px; align-items:flex-start; justify-content:center; }
  canvas { image-rendering:pixelated; border:2px solid #2d3548; border-radius:6px; background:#0f1116; cursor:crosshair; }
  .panel { background:#141821; border:1px solid #262c3a; border-radius:10px; padding:14px; width:260px; display:flex; flex-direction:column; gap:10px; }
  .pad { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; }
  .meta { font-size:13px; color:#a5b4fc; line-height:1.5; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { border-bottom:1px solid #232938; padding:4px; text-align:right; }
  th:first-child, td:first-child { text-align:left; }
</style>
</head>
<body>
<header>
  <strong>Epistemic-Transfer Bench</strong>
  <select id="gameSel"></select>
  <label>seed <input id="seedInp" type="number" value="0" style="width:86px" /></label>
  <button id="randBtn">random seed</button>
  <button id="startBtn">start</button>
</header>
<main>
  <canvas id="board" width="512" height="512"></canvas>
  <div class="panel">
    <div id="status" class="meta">Loading...</div>
    <div class="pad">
      <div></div><button id="b1" data-act="1">↑ 1</button><div></div>
      <button id="b3" data-act="3">← 3</button><button id="b2" data-act="2">↓ 2</button><button id="b4" data-act="4">→ 4</button>
    </div>
    <div style="display:flex; gap:6px; flex-wrap:wrap;">
      <button id="b5" data-act="5">5 space</button>
      <button id="b7" data-act="7">7 undo (Z)</button>
      <button id="bReset">reset level (R)</button>
      <button id="bGrid">grid (G)</button>
    </div>
    <div class="meta">Keys: WASD/Arrows 1–4 · Space/F 5 · Click board 6 · Z undo · R reset · G grid.</div>
    <table id="tbl"><thead><tr><th>Level</th><th>Actions</th><th>Budget</th></tr></thead><tbody></tbody></table>
  </div>
</main>
<script>
const PAL = __PALETTE__;
const BLIND = __BLIND__;
let sid = null, avail = [], frame = null, showGrid = false;
const canvas = document.getElementById('board'), ctx = canvas.getContext('2d');
const S = 8;

function draw() {
  if (!frame) return;
  for (let r = 0; r < 64; r++) {
    for (let c = 0; c < 64; c++) {
      ctx.fillStyle = PAL[frame[r][c]];
      ctx.fillRect(c * S, r * S, S, S);
    }
  }
  if (showGrid) {
    ctx.strokeStyle = 'rgba(255,255,255,0.10)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 64; i += 4) {
      ctx.beginPath(); ctx.moveTo(i*S,0); ctx.lineTo(i*S,512); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0,i*S); ctx.lineTo(512,i*S); ctx.stroke();
    }
  }
}

function updateUI(d) {
  frame = d.frame;
  draw();
  document.getElementById('status').innerHTML =
    `<b>${d.id}</b> · Level ${d.level} / ${d.num_levels}<br>` +
    `Actions: ${d.level_actions} (budget ${d.level_budget}) · Total: ${d.total_actions}<br>` +
    `State: <b>${d.state}</b>`;
  [1,2,3,4,5,7].forEach(a => {
    const el = document.getElementById('b' + a);
    if (el) el.disabled = !avail.includes(a);
  });
  const tb = document.querySelector('#tbl tbody');
  tb.innerHTML = d.cleared.map(x => `<tr><td>L${x.level}</td><td>${x.actions}</td><td>${x.baseline}</td></tr>`).join('');
  history.replaceState(null, '', `#${d.id}/${document.getElementById('seedInp').value}`);
}

async function api(path, body) {
  const r = await fetch(path, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) });
  return r.json();
}

async function startGame() {
  const gid = document.getElementById('gameSel').value;
  const seed = parseInt(document.getElementById('seedInp').value || '0', 10);
  const d = await api('/api/new', { game: gid, seed });
  sid = d.session; avail = d.available_actions;
  updateUI(d);
}

async function sendAction(act, x=null, y=null) {
  if (!sid || !avail.includes(act)) return;
  const d = await api('/api/step', { session: sid, action: act, x, y });
  updateUI(d);
}

async function init() {
  const games = await (await fetch('/api/games')).json();
  const sel = document.getElementById('gameSel');
  sel.innerHTML = games.map(g => `<option value="${g.id}">${BLIND ? g.id : g.id + ' — ' + g.title} (${g.levels} levels)</option>`).join('');
  const m = location.hash.match(/^#([^/]+)\/(\d+)$/);
  if (m && games.some(g => g.id === m[1])) {
    sel.value = m[1];
    document.getElementById('seedInp').value = m[2];
  }
  await startGame();
}

document.getElementById('startBtn').onclick = startGame;
document.getElementById('randBtn').onclick = () => { document.getElementById('seedInp').value = Math.floor(Math.random()*999999); startGame(); };
document.getElementById('bGrid').onclick = () => { showGrid = !showGrid; draw(); };
document.getElementById('bReset').onclick = async () => { if (sid) updateUI(await api('/api/reset_level', { session: sid })); };
document.querySelectorAll('[data-act]').forEach(b => b.onclick = () => sendAction(parseInt(b.dataset.act, 10)));
canvas.onclick = e => {
  const rect = canvas.getBoundingClientRect();
  const x = Math.floor((e.clientX - rect.left) / (rect.width / 64));
  const y = Math.floor((e.clientY - rect.top) / (rect.height / 64));
  sendAction(6, x, y);
};
window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const map = { ArrowUp:1, w:1, W:1, ArrowDown:2, s:2, S:2, ArrowLeft:3, a:3, A:3, ArrowRight:4, d:4, D:4, ' ':5, f:5, F:5, z:7, Z:7 };
  if (map[e.key]) { e.preventDefault(); sendAction(map[e.key]); }
  else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); document.getElementById('bReset').click(); }
  else if (e.key === 'g' || e.key === 'G') { e.preventDefault(); showGrid = !showGrid; draw(); }
});
init();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, obj, code=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            html = HTML.replace("__PALETTE__", json.dumps(PALETTE)).replace("__BLIND__", "true" if BLIND else "false").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/games":
            self._send_json(list_games())
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        with LOCK:
            if self.path == "/api/new":
                g = make_game(body["game"], int(body.get("seed", 0)))
                tok = secrets.token_hex(8)
                SESSIONS[tok] = g
                while len(SESSIONS) > 24:
                    SESSIONS.pop(next(iter(SESSIONS)))
                snap = g._snapshot()
                snap.update(session=tok, id=g.game_id, available_actions=list(g.available_actions))
                self._send_json(snap)
            elif self.path == "/api/step":
                g = SESSIONS.get(body.get("session"))
                if g is None:
                    self._send_json({"error": "unknown session"}, 404)
                    return
                snap = g.step(int(body["action"]), body.get("x"), body.get("y"))
                snap.update(session=body["session"], id=g.game_id, available_actions=list(g.available_actions))
                self._send_json(snap)
            elif self.path == "/api/reset_level":
                g = SESSIONS.get(body.get("session"))
                if g is None:
                    self._send_json({"error": "unknown session"}, 404)
                    return
                g.reset_level()
                snap = g._snapshot()
                snap.update(session=body["session"], id=g.game_id, available_actions=list(g.available_actions))
                self._send_json(snap)
            else:
                self._send_json({"error": "not found"}, 404)


def main():
    global BLIND
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--blind", action="store_true", help="Hide game titles (no rule hints)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    BLIND = args.blind
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Playing {len(list_games())} original games at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
