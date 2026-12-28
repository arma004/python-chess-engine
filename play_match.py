"""Play a match in the browser: you against the engine, or any two agents against each other.

    python play_match.py

opens a board at http://127.0.0.1:8000. Everything runs on this computer.
"""
import argparse
import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.svg

from chess_engine.match import ENGINE, load_agent, observe

ROOT = Path(__file__).parent
MOVES_PER_CLOCK = 24  # agents plan a whole game; most spend about this share of their clock on a move


def find_players():
    """Everyone who can take a seat: {name shown in the menu: agent file}."""
    def number(path):
        return int(re.search(r"\d+$", path.stem).group())

    players = {"Engine": ENGINE}
    for path in sorted((ROOT / "versions").glob("chess_agent_v*.py"), key=number, reverse=True):
        players[f"Version {number(path)}"] = path
    for path in sorted((ROOT / "variants").glob("variant_*.py")):
        players[path.stem.replace("_", " ").title()] = path
    return players


class Match:
    """The agents at the board. The browser keeps the moves and sends them with every request."""

    def __init__(self):
        self.players = find_players()
        self.game, self.agents = None, {}
        self.lock = threading.Lock()

    @staticmethod
    def replay(moves):
        board = chess.Board()
        for move in moves:
            board.push_uci(move)
        return board

    def state(self, moves):
        board, san = chess.Board(), []
        for text in moves:
            move = board.parse_uci(text)
            san.append(board.san(move))
            board.push(move)
        outcome = board.outcome(claim_draw=True)
        return {
            "pieces": {chess.square_name(square): piece.symbol() for square, piece in board.piece_map().items()},
            "turn": "white" if board.turn else "black",
            "legal": [] if outcome else [move.uci() for move in board.legal_moves],
            "san": san,
            "check": chess.square_name(board.king(board.turn)) if board.is_check() else None,
            "result": outcome and outcome.result(),
            "reason": outcome and outcome.termination.name.lower().replace("_", " "),
        }

    def think(self, game, moves, player, seconds):
        """The player's move. Each colour of each game gets a fresh agent, so nothing leaks between games."""
        board = self.replay(moves)
        with self.lock:
            if game != self.game:
                self.game, self.agents = game, {}
            seat = player, board.turn
            if seat not in self.agents:
                self.agents[seat] = load_agent(self.players[player])
            clock = dict.fromkeys(chess.COLORS, min(max(float(seconds), 0.05), 60) * MOVES_PER_CLOCK)
            move = self.agents[seat].act(observe(board, clock))["move"]
        if chess.Move.from_uci(move) not in board.legal_moves:
            raise ValueError(f"{player} answered with the illegal move {move}")
        return {"move": move}


class Handler(BaseHTTPRequestHandler):
    match = None

    def reply(self, body, kind="application/json", status=200):
        data = (json.dumps(body) if kind == "application/json" else body).encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=86400" if kind == "image/svg+xml" else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply(PAGE, "text/html")
        elif self.path == "/players":
            self.reply(list(self.match.players))
        elif piece := re.fullmatch(r"/piece/([wb])([pnbrqk])\.svg", self.path):
            symbol = piece[2].upper() if piece[1] == "w" else piece[2]
            self.reply(str(chess.svg.piece(chess.Piece.from_symbol(symbol))), "image/svg+xml")
        else:
            self.reply({"error": "not found"}, status=404)

    def do_POST(self):
        actions = {"/state": self.match.state, "/think": self.match.think}
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply(actions[self.path](**request))
        except (KeyError, TypeError, ValueError) as error:
            self.reply({"error": str(error)}, status=400)

    def log_message(self, *_):
        pass


PAGE = """<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chess match</title>
<link rel="icon" href="/piece/wn.svg">
<style>
  :root { color-scheme: light dark; --bg: #f4f2ee; --ink: #24211d; --soft: #6d675e; --line: #d5cfc4; --panel: #fff; --accent: #2f6b4f; }
  @media (prefers-color-scheme: dark) { :root { --bg: #1d1c1a; --ink: #ece8e1; --soft: #a39c91; --line: #3b3834; --panel: #282623; --accent: #6fb492; } }
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; background: var(--bg); color: var(--ink); font: 16px/1.45 system-ui, sans-serif; }
  main { display: flex; flex-wrap: wrap; gap: 28px; justify-content: center; padding: 28px 16px; }
  #board { width: min(92vw, calc(100vh - 56px), 720px); aspect-ratio: 1; display: grid; grid-template: repeat(8, 1fr) / repeat(8, 1fr); }
  .square { position: relative; border: 0; padding: 0; min-width: 0; min-height: 0; font: 600 12px system-ui, sans-serif; background: #ebdfc8; color: #8f6c4d; }
  .square.dark { background: #a98363; color: #f1e6d3; }
  .square img { width: 100%; height: 100%; display: block; pointer-events: none; }
  .square.last { box-shadow: inset 0 0 0 99px rgb(214 190 60 / .45); }
  .square.selected { box-shadow: inset 0 0 0 99px rgb(47 125 85 / .55); }
  .square.check { box-shadow: inset 0 0 0 99px rgb(200 50 40 / .6); }
  .square.target { cursor: pointer; }
  .square.target::after { content: ""; position: absolute; inset: 36%; border-radius: 50%; background: rgb(30 60 45 / .5); }
  .square.target.taken::after { inset: 4%; background: none; border: 5px solid rgb(30 60 45 / .5); }
  .square:focus-visible { outline: 3px solid var(--accent); outline-offset: -3px; z-index: 1; }
  .rank { position: absolute; left: 4px; top: 2px; } .file { position: absolute; right: 4px; bottom: 1px; }
  aside { width: min(92vw, 290px); display: flex; flex-direction: column; gap: 14px; }
  label { display: grid; gap: 4px; font-size: 14px; color: var(--soft); }
  select, aside button, dialog button { font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; }
  aside button, dialog button { cursor: pointer; } button:disabled { opacity: .5; cursor: default; }
  #new { background: var(--accent); border-color: var(--accent); color: var(--bg); font-weight: 600; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  #status { margin: 0; font-size: 20px; font-weight: 600; min-height: 1.45em; }
  #moves { margin: 0; padding: 0; list-style: none; max-height: 300px; overflow-y: auto; font-variant-numeric: tabular-nums; }
  #moves li { display: grid; grid-template-columns: 2.5em 1fr 1fr; padding: 2px 0; } #moves li span:first-child { color: var(--soft); }
  dialog { border: 1px solid var(--line); border-radius: 8px; background: var(--panel); } dialog img { width: 60px; display: block; }
</style>
<main>
  <div id="board" aria-label="Chess board"></div>
  <aside>
    <p id="status" role="status"></p>
    <div class="row"><label>White<select id="white"></select></label><label>Black<select id="black"></select></label></div>
    <label>Thinking time per move, roughly
      <select id="seconds"><option value="0.2">0.2 seconds</option><option value="1" selected>1 second</option><option value="3">3 seconds</option><option value="10">10 seconds</option></select></label>
    <button id="new">New game</button>
    <div class="row"><button id="undo">Take back</button><button id="flip">Turn board</button></div>
    <ol id="moves"></ol>
  </aside>
</main>
<dialog id="promotion" aria-label="Promote to"></dialog>
<script>
const $ = id => document.getElementById(id);
let moves = [], state = null, selected = null, flipped = false, game = 0, seats = {};

async function post(path, body) {
  const answer = await fetch(path, {method: "POST", body: JSON.stringify(body)});
  const data = await answer.json();
  if (!answer.ok) throw new Error(data.error);
  return data;
}
const human = () => state && !state.result && seats[state.turn] === "You";
const image = symbol => `/piece/${symbol === symbol.toUpperCase() ? "w" : "b"}${symbol.toLowerCase()}.svg`;

function draw() {
  const last = moves.at(-1) || "", targets = human() && selected ? state.legal.filter(m => m.startsWith(selected)) : [];
  const focus = document.activeElement?.dataset?.square;
  $("board").replaceChildren(...Array.from({length: 64}, (_, i) => {
    const col = i % 8, row = i >> 3, file = flipped ? 7 - col : col, rank = flipped ? row : 7 - row;
    const name = "abcdefgh"[file] + (rank + 1), piece = state.pieces[name], square = document.createElement("button");
    square.className = "square" + ((file + rank) % 2 ? "" : " dark");
    square.dataset.square = name;
    square.setAttribute("aria-label", name + (piece ? ` ${piece === piece.toUpperCase() ? "white" : "black"} ${{p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king"}[piece.toLowerCase()]}` : ""));
    if (last.slice(0, 2) === name || last.slice(2, 4) === name) square.classList.add("last");
    if (state.check === name) square.classList.add("check");
    if (selected === name) square.classList.add("selected");
    if (targets.some(m => m.slice(2, 4) === name)) square.classList.add("target", ...(piece ? ["taken"] : []));
    if (piece) square.append(Object.assign(new Image(), {src: image(piece), alt: ""}));
    if (!col) square.append(Object.assign(document.createElement("span"), {className: "rank", textContent: rank + 1}));
    if (row === 7) square.append(Object.assign(document.createElement("span"), {className: "file", textContent: "abcdefgh"[file]}));
    square.onclick = () => click(name);
    return square;
  }));
  if (focus) $("board").querySelector(`[data-square=${focus}]`).focus();
  $("moves").replaceChildren(...Array.from({length: Math.ceil(state.san.length / 2)}, (_, i) => {
    const line = document.createElement("li");
    for (const text of [`${i + 1}.`, state.san[2 * i], state.san[2 * i + 1] || ""])
      line.append(Object.assign(document.createElement("span"), {textContent: text}));
    return line;
  }));
  $("moves").scrollTop = $("moves").scrollHeight;
  const side = state.turn === "white" ? "White" : "Black";
  $("status").textContent = state.result ? `${state.result.replace("1/2-1/2", "Draw")}, ${state.reason}`
    : human() ? `Your move (${side})` : `${seats[state.turn]} is thinking (${side})`;
  $("undo").disabled = !Object.values(seats).includes("You") || !moves.length;
}

async function step() {
  const current = game, count = moves.length;
  try {
    const next = await post("/state", {moves});
    if (current !== game || count !== moves.length) return;
    state = next; selected = null; draw();
    if (state.result || human()) return;
    const answer = await post("/think", {game: String(current), moves, player: seats[state.turn], seconds: $("seconds").value});
    if (current !== game || count !== moves.length) return;
    moves.push(answer.move);
    step();
  } catch (error) { if (current === game) $("status").textContent = `Problem: ${error.message}`; }
}

function promote(colour) {
  return new Promise(done => {
    const dialog = $("promotion");
    dialog.replaceChildren(...[..."qrbn"].map(kind => {
      const button = document.createElement("button");
      button.setAttribute("aria-label", {q: "queen", r: "rook", b: "bishop", n: "knight"}[kind]);
      button.append(Object.assign(new Image(), {src: `/piece/${colour}${kind}.svg`, alt: ""}));
      button.onclick = () => dialog.close(kind);
      return button;
    }));
    dialog.returnValue = "";
    dialog.onclose = () => done(dialog.returnValue);
    dialog.showModal();
  });
}

async function click(name) {
  if (!human()) return;
  const options = selected ? state.legal.filter(m => m.startsWith(selected + name)) : [];
  if (!options.length) {
    selected = selected !== name && state.legal.some(m => m.startsWith(name)) ? name : null;
    return draw();
  }
  let move = options[0];
  if (move.length === 5) {
    const kind = await promote(state.turn[0]);
    if (!kind) return;
    move = move.slice(0, 4) + kind;
  }
  moves.push(move);
  step();
}

function start() {
  game = Date.now(); moves = []; seats = {white: $("white").value, black: $("black").value};
  flipped = seats.black === "You" && seats.white !== "You";
  step();
}
$("new").onclick = start;
$("flip").onclick = () => { flipped = !flipped; draw(); };
$("undo").onclick = () => {
  // back to the position before the last move of a human
  do moves.pop(); while (moves.length && seats[moves.length % 2 ? "black" : "white"] !== "You");
  game = Date.now();
  step();
};
fetch("/players").then(answer => answer.json()).then(names => {
  for (const [id, chosen] of [["white", "You"], ["black", "Engine"]])
    $(id).replaceChildren(...["You", ...names].map(name => new Option(name, name, false, name === chosen)));
  start();
});
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="only start the server")
    args = parser.parse_args()

    Handler.match = Match()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"The board is set up at {address} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
