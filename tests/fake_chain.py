# A fake JSON-RPC node for one ERC-20 token: POST /add {"to","units"} puts a Transfer in the next block.
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
TOKEN = "0x00000000000000000000000000000000000070ce"
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
st = {"head": 1000, "logs": []}; lock = threading.Lock()
def hx(n): return hex(n)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with lock:
            if self.path == "/add":
                st["logs"].append((st["head"] + 1, {"address": TOKEN, "topics": [TRANSFER, "0x" + "0"*62 + "07", "0x" + "0"*24 + b["to"][2:].lower()], "data": "0x%064x" % int(b["units"]), "transactionHash": "0x%064x" % (len(st["logs"]) + 1), "logIndex": "0x0", "removed": False}))
                out = {"ok": True}
            else:
                st["head"] += 1; m, p = b["method"], b["params"]
                if m == "eth_chainId": r = "0xdef1"
                elif m == "eth_blockNumber": r = hx(st["head"])
                elif m == "eth_call": r = "0x%064x" % 18 if p[0]["data"] == "0x313ce567" else "0x%064x%064x%s" % (32, 4, "54455354".ljust(64, "0"))
                elif m == "eth_getLogs":
                    a, z = int(p[0]["fromBlock"], 16), int(p[0]["toBlock"], 16)
                    r = [l for (n, l) in st["logs"] if a <= n <= z and l["address"] == p[0]["address"].lower()]
                else: r = None
                out = {"jsonrpc": "2.0", "id": b["id"], "result": r}
        d = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
