// Node's built-in http module, single process, same routes as the others.
"use strict";
const http = require("http");
const fs = require("fs");
const path = require("path");

const port = Number(process.argv[process.argv.indexOf("--port") + 1] || 18084);
const indexBody = fs.readFileSync(path.join(__dirname, "../../examples/http_router_sim/index.html"));

function send(res, status, body, type) {
  res.writeHead(status, { "content-type": type, "content-length": Buffer.byteLength(body) });
  res.end(body);
}

const routes = [
  ["GET", /^\/$/, (req, res) => send(res, 200, indexBody, "text/html")],
  ["GET", /^\/health$/, (req, res) => send(res, 200, '{"status":"ok"}', "application/json")],
  ["GET", /^\/users\/([^/]+)$/, (req, res, m) =>
    send(res, 200, JSON.stringify({ id: m[1], name: `User ${m[1]}` }), "application/json")],
  ["GET", /^\/users\/([^/]+)\/posts\/([^/]+)$/, (req, res, m) =>
    send(res, 200, JSON.stringify({ user_id: m[1], post_id: m[2] }), "application/json")],
  ["POST", /^\/echo$/, (req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const parsed = JSON.parse(Buffer.concat(chunks).toString());
      send(res, 200, JSON.stringify({ echo: parsed }), "application/json");
    });
  }],
  ["GET", /^\/assets\/(.*)$/, (req, res, m) => send(res, 200, `serving asset: ${m[1]}\n`, "text/plain")],
];

http.createServer((req, res) => {
  for (const [method, pattern, handler] of routes) {
    if (req.method !== method) continue;
    const m = pattern.exec(req.url);
    if (m) return handler(req, res, m);
  }
  send(res, 404, "not found\n", "text/plain");
}).listen(port, "127.0.0.1");
