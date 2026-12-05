# Standard Library

Walrus's standard library is a set of native modules. Import one with `import`; the result is a `module` value whose members you reach with dot access.

```walrus
import "std/io";
import "std/sys" as system;
import "std/math";
import "std/net";
import "std/http";
import "std/async" as asyncx;
```

## `std/core`

| Function               | Description                                   |
| ---------------------- | --------------------------------------------- |
| `core.len(x)`          | Get length of string, list, tuple, dict, or module |
| `core.iter(x)`         | Create an iterator for an iterable value      |
| `core.str(x)`          | Convert value to string                       |
| `core.type(x)`         | Get type name of a value                      |
| `core.input(prompt)`   | Read user input with prompt                   |
| `core.gc()`            | Manually trigger garbage collection (VM mode) |
| `core.heap_stats()`    | Get heap statistics as a dict (VM mode)       |
| `core.gc_threshold(n)` | Configure GC allocation threshold (VM mode)   |

`core` is auto-imported by the prelude in every file.
You only need an explicit import if you want a different alias:

```walrus
import "std/core" as c;
```

## `std/io` - File I/O Operations

| Function                         | Description                                                       |
| -------------------------------- | ----------------------------------------------------------------- |
| `io.file_open(path, mode)`       | Open a file, returns a handle. Modes: `"r"`, `"w"`, `"a"`, `"rw"` |
| `io.file_read(handle)`           | Read entire file contents as string                               |
| `io.file_read_line(handle)`      | Read a single line (returns `void` at EOF)                        |
| `io.file_write(handle, content)` | Write string to file, returns bytes written                       |
| `io.file_close(handle)`          | Close a file handle                                               |
| `io.file_exists(path)`           | Check if a file exists (returns bool)                             |
| `io.read_file(path)`             | Convenience: read entire file in one call                         |
| `io.write_file(path, content)`   | Convenience: write entire file in one call                        |

**Example: File Operations**

```walrus
import "std/io";

// Simple read/write (convenience functions)
io.write_file("hello.txt", "Hello, Walrus!");
let content = io.read_file("hello.txt");
println(content);  // Hello, Walrus!

// Handle-based operations (for larger files or streaming)
let handle = io.file_open("data.txt", "w");
io.file_write(handle, "Line 1\n");
io.file_write(handle, "Line 2\n");
io.file_close(handle);

// Reading with handles
let reader = io.file_open("data.txt", "r");
let line = io.file_read_line(reader);
while line != void {
    println(line);
    line = io.file_read_line(reader);
}
io.file_close(reader);
```

## `std/sys` - System Operations

| Function            | Description                                          |
| ------------------- | ---------------------------------------------------- |
| `sys.env_get(name)` | Get environment variable (returns `void` if not set) |
| `sys.args()`        | Get command line arguments as a list                 |
| `sys.cwd()`         | Get current working directory                        |
| `sys.exit(code)`    | Exit the program with the given status code          |

**Example: System Information**

```walrus
import "std/sys";

// Environment variables
let home = sys.env_get("HOME");
if home != void {
    println(f"Home directory: {home}");
}

// Command line arguments
let args = sys.args();
println(f"Program: {args[0]}");
if core.len(args) > 1 {
    println(f"Arguments: {args[1..]}");
}

// Current directory
println(f"Working directory: {sys.cwd()}");

// Exit with status
if core.len(args) < 2 {
    println("Usage: walrus script.walrus <args>");
    sys.exit(1);
}
```

## `std/net` - TCP Networking (VM mode)

| Function                            | Description                                                    |
| ----------------------------------- | -------------------------------------------------------------- |
| `net.tcp_bind(host, port)`          | Bind a TCP listener and return a listener handle              |
| `net.tcp_accept(listener)`          | Accept one incoming connection and return a stream handle     |
| `net.tcp_connect(host, port)`       | Connect to a host/port and return a stream handle             |
| `net.tcp_local_port(listener)`      | Return the listener's local bound port (useful with port `0`) |
| `net.tcp_peer_addr(stream)`         | Return the remote peer address for a connected stream         |
| `net.tcp_stream_local_addr(stream)` | Return the local socket address for a connected stream        |
| `net.tcp_set_read_timeout(stream, ms_or_void)` | Set or clear the read timeout on a stream       |
| `net.tcp_set_write_timeout(stream, ms_or_void)`| Set or clear the write timeout on a stream      |
| `net.tcp_set_nodelay(stream, enabled)` | Enable or disable `TCP_NODELAY`                            |
| `net.tcp_shutdown(stream, how)`     | Shutdown `read`, `write`, or `both` sides of a TCP stream    |
| `net.tcp_read(stream, max_bytes)`   | Read up to `max_bytes` bytes (returns `void` at EOF)          |
| `net.tcp_read_line(stream)`         | Read one line (returns `void` at EOF)                         |
| `net.tcp_write(stream, content)`    | Write UTF-8 content and return bytes written                  |
| `net.tcp_close(stream)`             | Close a stream handle                                         |
| `net.tcp_close_listener(listener)`  | Close a listener handle                                       |

**Example: Loopback Round Trip**

```walrus
import "std/net" as net;

let listener = net.tcp_bind("127.0.0.1", 0);
let port = net.tcp_local_port(listener);

let client = net.tcp_connect("127.0.0.1", port);
let server = net.tcp_accept(listener);

net.tcp_write(client, "ping\n");
println(net.tcp_read_line(server)); // ping

net.tcp_write(server, "pong\n");
println(net.tcp_read_line(client)); // pong

net.tcp_close(client);
net.tcp_close(server);
net.tcp_close_listener(listener);
```

## `std/http` - HTTP Helpers (VM mode)

`std/http` is backed by Hyper HTTP primitives (`hyper::http`) plus `httparse` for HTTP/1 request parsing.

| Function                                           | Description                                                              |
| -------------------------------------------------- | ------------------------------------------------------------------------ |
| `http.parse_request_line(line)`                    | Parse request line into `{ ok, method, target, path, query, version }` |
| `http.parse_query(query)`                          | Parse query string into a dict                                           |
| `http.parse_query_pairs(query)`                    | Parse query string into a decoded list of `[key, value]` pairs          |
| `http.normalize_path(path)`                        | Normalize path (collapse repeated slashes, trim trailing slash)          |
| `http.match_route(pattern, path)`                  | Route matching with `:param` segments and trailing `*` wildcard          |
| `http.status_text(status)`                         | Return status reason phrase (for example `404 -> "Not Found"`)           |
| `http.response(status, body)`                      | Build an HTTP/1.1 response string with default headers                   |
| `http.response_with_headers(status, body, headers)`| Build response with caller-provided headers dict                         |
| `http.make_response(status, body)`                 | Build a response object `{status, body, headers, header_pairs}`          |
| `http.make_response_with_headers(status, body, headers)` | Build a response object with headers                              |
| `http.serialize_response(response)`                | Serialize a response object back into an HTTP/1.1 response string        |
| `http.read_request(stream, max_body_bytes)`        | Read/parse one HTTP request (`void` on EOF, `{ ok: false, error }` on malformed input) |

**Example: Minimal HTTP Echo**

```walrus
import "std/net" as net;
import "std/http" as http;

let listener = net.tcp_bind("127.0.0.1", 8081);
let stream = net.tcp_accept(listener);

let req = http.read_request(stream, 8192);
if req != void and req["ok"] {
    let body = "echo\n" + req["body"] + "\n";
    let response = http.response_with_headers(200, body, {"x-walrus": "http"});
    net.tcp_write(stream, response);
}

net.tcp_close(stream);
net.tcp_close_listener(listener);
```

**HTTP Benchmark Snapshot**

Representative local loopback run using [`benchmarks/http_bench/run_http_bench.py`](benchmarks/http_bench/run_http_bench.py): `ab -k`, `10,000` requests per scenario, `1,000` warmup requests, concurrency `32`, peak RSS sampled from the server process.

| Target | `GET /health` | `GET /users/42/posts/7` | `POST /echo` | Peak RSS |
| ------ | -------------- | ------------------------ | ------------ | -------- |
| Walrus | `23,441 req/s`, `p95 2 ms`, `p99 2 ms` | `21,285 req/s`, `p95 2 ms`, `p99 2 ms` | `17,633 req/s`, `p95 3 ms`, `p99 5 ms` | `23.42 MiB` |
| Flask + Waitress | `5,740 req/s`, `p95 11 ms`, `p99 21 ms` | `6,806 req/s`, `p95 8 ms`, `p99 13 ms` | `6,953 req/s`, `p95 8 ms`, `p99 9 ms` | `44.23 MiB` |
| FastAPI + Uvicorn | `6,680 req/s`, `p95 6 ms`, `p99 11 ms` | `5,883 req/s`, `p95 7 ms`, `p99 13 ms` | `9,528 req/s`, `p95 4 ms`, `p99 5 ms` | `59.62 MiB` |

On this run, Walrus delivered roughly `3.5x` FastAPI/Uvicorn's throughput on `GET /health` while using under half its memory. See [`benchmarks/http_bench/README.md`](benchmarks/http_bench/README.md) for methodology and rerun instructions.

## `std/math` - Math and Random Utilities

| Function                | Description                                                   |
| ----------------------- | ------------------------------------------------------------- |
| `math.pi()`             | Returns π                                                     |
| `math.e()`              | Returns Euler's number e                                      |
| `math.tau()`            | Returns τ (2π)                                                |
| `math.inf()`            | Returns positive infinity                                     |
| `math.nan()`            | Returns NaN                                                   |
| `math.abs(x)`           | Absolute value                                                |
| `math.sign(x)`          | Sign of `x` as -1, 0, or 1                                    |
| `math.min(a, b)`        | Smaller of two numbers                                        |
| `math.max(a, b)`        | Larger of two numbers                                         |
| `math.clamp(x, lo, hi)` | Clamp value to a range                                        |
| `math.floor(x)`         | Floor                                                         |
| `math.ceil(x)`          | Ceiling                                                       |
| `math.round(x)`         | Round to nearest integer value                                |
| `math.trunc(x)`         | Truncate fractional part                                      |
| `math.fract(x)`         | Fractional part                                               |
| `math.sqrt(x)`          | Square root (`x` must be >= 0)                                |
| `math.cbrt(x)`          | Cube root                                                     |
| `math.pow(x, y)`        | `x` raised to `y`                                             |
| `math.hypot(x, y)`      | Euclidean norm `sqrt(x*x + y*y)`                              |
| `math.sin(x)`           | Sine (radians)                                                |
| `math.cos(x)`           | Cosine (radians)                                              |
| `math.tan(x)`           | Tangent (radians)                                             |
| `math.asin(x)`          | Inverse sine (`x` in [-1, 1])                                 |
| `math.acos(x)`          | Inverse cosine (`x` in [-1, 1])                               |
| `math.atan(x)`          | Inverse tangent                                               |
| `math.atan2(y, x)`      | Inverse tangent with quadrant awareness                       |
| `math.exp(x)`           | e^x                                                           |
| `math.ln(x)`            | Natural log (`x` > 0)                                         |
| `math.log2(x)`          | Base-2 log (`x` > 0)                                          |
| `math.log10(x)`         | Base-10 log (`x` > 0)                                         |
| `math.log(x, base)`     | Logarithm with custom base (`x` > 0, `base` > 0, `base` != 1) |
| `math.lerp(a, b, t)`    | Linear interpolation between `a` and `b`                      |
| `math.degrees(r)`       | Convert radians to degrees                                    |
| `math.radians(d)`       | Convert degrees to radians                                    |
| `math.is_finite(x)`     | Returns true if finite                                        |
| `math.is_nan(x)`        | Returns true if NaN                                           |
| `math.is_inf(x)`        | Returns true if infinite                                      |
| `math.seed(n)`          | Seed RNG for deterministic random sequences                   |
| `math.rand_float()`     | Random float in [0.0, 1.0)                                    |
| `math.rand_bool()`      | Random boolean (50/50)                                        |
| `math.rand_int(a, b)`   | Random integer in [a, b] (inclusive)                          |
| `math.rand_range(a, b)` | Random float in [a, b)                                        |

**Example: Math + Random**

```walrus
import "std/math";

println(math.pi());
println(math.sqrt(49));
println(math.pow(2, 10));
println(math.lerp(10, 20, 0.25)); // 12.5

math.seed(1337);
let id = math.rand_int(1000, 9999);
println(f"ID: {id}");
println(math.rand_bool());

let angle = math.radians(45);
println(math.sin(angle));
```

## `std/async` - Tasks and Channels

Calling an `async fn` returns a task; `await` suspends until it settles. These
helpers create, combine and inspect tasks. Conventionally imported as
`asyncx` (`async` is a keyword).

| Function                        | Description                                                                 |
| ------------------------------- | --------------------------------------------------------------------------- |
| `asyncx.spawn(callable, args)`  | Schedule `callable(args...)` as a task (an existing task passes through)    |
| `asyncx.sleep(ms)`              | Task that resolves after `ms` milliseconds                                  |
| `asyncx.timeout(task, ms)`      | Task that fails if `task` does not complete within `ms`                     |
| `asyncx.gather(tasks)`          | Task resolving to the list of all results                                   |
| `asyncx.race(tasks)`            | Task resolving to the first completed result                                |
| `asyncx.all_settled(tasks)`     | Task resolving to a list of `{status, value/error}` dicts                   |
| `asyncx.status(task)`           | `"pending"`, `"ready"`, `"failed"` or `"cancelled"`                          |
| `asyncx.cancel(task)`           | Request cancellation; `true` if it was applied                              |
| `asyncx.cancelled(task)`        | Whether the task was cancelled                                              |
| `asyncx.yield()`                | Let other queued tasks run, then resume                                     |
| `asyncx.channel()`              | Create a channel; returns `[sender, receiver]`                              |
| `asyncx.send(sender, value)`    | Send a value; `false` if the receiver is closed                             |
| `asyncx.recv(receiver)`         | Task resolving to the next value (`void` once the channel is closed)        |
| `asyncx.close(endpoint)`        | Close a sender or receiver                                                  |

Channel ends are opaque `sender` / `receiver` values. Values waiting in a
channel stay alive until they are received.

```walrus
import "std/async" as asyncx;

async fn produce : tx {
    for i in 0..3 {
        asyncx.send(tx, i * i);
    }
    asyncx.close(tx);
}

let ends = asyncx.channel();
let task = asyncx.spawn(produce, [ends[0]]);
let value = await asyncx.recv(ends[1]);
while value != void {
    println(value);
    value = await asyncx.recv(ends[1]);
}
await task;
```
