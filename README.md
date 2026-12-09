<div align="center">
    <img src=".github/logo_alt.png" alt="Walrus Logo" width="200">
    <h1>🦭 Walrus Programming Language</h1>
    <p>
        <a href="https://github.com/sb2bg/walrus/actions/workflows/build.yml"><img src="https://github.com/sb2bg/walrus/actions/workflows/build.yml/badge.svg?branch=master" alt="Build"></a>
        <a href="https://github.com/sb2bg/walrus/actions/workflows/test.yml"><img src="https://github.com/sb2bg/walrus/actions/workflows/test.yml/badge.svg?branch=master" alt="Test"></a>
    </p>
</div>

A fast, expressive programming language with a clean syntax and powerful features, built in Rust.

Walrus is a dynamically typed language with a small, clean syntax. Programs
compile to bytecode and run on a stack-based virtual machine with a precise
garbage collector, cooperative async tasks, and an optional Cranelift JIT that
compiles hot functions to native code.

**[Try it in your browser in the Walrus Playground](https://sb2bg.github.io/walrus/)**,
which runs the interpreter as WebAssembly, with highlighting, hover and
diagnostics from the language server.

```walrus
fn fib : n {
    if n <= 1 {
        return n;
    }
    return fib(n - 1) + fib(n - 2);
}

println(f"fib(25) = {fib(25)}");
```

## Features

- **Values**: integers, floats, booleans, strings, lists, tuples, dicts, ranges and `void`
- **Functions**: first-class functions, closures over mutable variables, anonymous functions, tail calls
- **Structs** with declared fields, instance and static methods, and operator methods
- **Control flow**: `if`/`else`, `match`, `while`, `for … in` over ranges and iterables, `break`/`continue`
- **Errors**: `try`/`catch`/`throw`; runtime errors (including integer overflow and runaway recursion) are catchable
- **Async**: `async fn`, `await`, tasks and channels (`std/async`)
- **Modules and packages**: `import "file.walrus"`, `import @package`, and a standard library for files, paths, processes, time, regular expressions, the terminal, TCP, HTTP, math and testing
- **Tooling**: a REPL, a formatter (`walrus fmt`), bytecode disassembler, interactive debugger, and a language server with a VS Code extension

## Installation

Walrus builds with the latest stable [Rust](https://www.rust-lang.org/tools/install):

```bash
git clone https://github.com/sb2bg/walrus.git
cd walrus
cargo build --release
```

Prebuilt binaries are attached to each [GitHub release](https://github.com/sb2bg/walrus/releases).

## Usage

```bash
walrus                       # start the REPL
walrus program.walrus        # run a file
walrus program.walrus a b    # run it with arguments (sys.args() is [program.walrus, a, b])
walrus --disassemble file    # print the bytecode instead of running
walrus --debugger file       # run under the interactive debugger
walrus fmt [paths]           # format .walrus files in place (--check to only report)
walrus build program.walrus  # bundle a program into one executable (-o to name it)
walrus --help                # all options
```

From a checkout, use `cargo run --release -- <args>` in place of `walrus`.

In the REPL, definitions carry over from one input to the next, the value
of an expression is printed, and the final `;` may be left off. `.exit`
(or end of input) leaves.

`walrus fmt` indents four spaces per nesting level, normalizes spacing
around brackets, commas and semicolons, and trims trailing whitespace and
extra blank lines. It changes only whitespace outside strings and
comments, and it checks that the formatted file parses to the same program
before writing it.

### Single executables

`walrus build main.walrus` writes an executable that runs the program on
machines without Walrus. It holds a copy of the runtime and the source of
every file the program imports (the standard library is built in), so it is
about the size of `walrus` itself: around 12 MB. Every argument goes to the
program, and `sys.args()[0]` is the executable. The executable is named after
the program (after its directory, for a `main.walrus`), and `-o` names it.

The executable is for the system that built it, with the JIT if the `walrus`
that built it has one. Files the program opens while it runs, such as images
or data, are not bundled. On macOS the executable is signed ad hoc with
`codesign`.

### JIT

Hot functions are compiled to native code on background threads while the
interpreter keeps running them. `--no-jit` runs everything in the interpreter,
and `--jit-stats` reports what was compiled:

```bash
walrus --jit-stats program.walrus
walrus --no-jit program.walrus
```

For a binary without the JIT (and without its Cranelift dependencies), build
with `cargo build --release --no-default-features`.

See [ARCHITECTURE.md](ARCHITECTURE.md#profiling-and-the-jit) for how it works.

### Editor support

`walrus-lsp` (built with the project) is a language server providing
diagnostics, completion, hover, go-to-definition, references and rename. The
VS Code extension in [`vscode/`](vscode/) adds syntax highlighting and starts
the server.

## Language Tour

### Hello World

```walrus
println("Hello, World!");
```

### Comments

Walrus supports both single-line and multi-line comments:

```walrus
// This is a single-line comment

/* This is a multi-line comment
     that can span multiple lines */

let x = 42; // Comments can appear after code

/* Multi-line comments can also be inline */ let y = 84;
```

### Variables & Types

```walrus
let number = 42;
let pi = 3.14159;
let name = "Walrus";
let active = true;
let items = [1, 2, 3, 4, 5];
let pair = ("key", 42);
let data = {"key": "value", "count": 10};
```

Integers can be written in hex, octal or binary (`0xFF`, `0o17`, `0b1010`),
and the bitwise operators `&`, `|`, `^`, `~`, `<<` and `>>` work on them.
As in Python, they bind tighter than comparisons, so `flags & 0x80 == 0`
tests the bit. `>>` keeps the sign, and a `<<` that loses bits raises an
overflow error, like other integer arithmetic.

Compound assignment (`+=`, `-=`, `*=`, `/=`, `%=`, `**=`, `&=`, `|=`, `^=`,
`<<=`, `>>=`, `or=`, `and=`) works on variables, fields and indices:
`point.x += 1`, `counts[k] *= 2`.

One-element tuples require a trailing comma: `(value,)`. Dictionary iteration yields
`(key, value)` tuples. Dictionary keys are limited to immutable primitive values.

### Truthiness

Walrus conditions and short-circuit logic are truthiness-based.

Falsy values:

- `false`
- `void`
- `0` and `0.0`
- Empty string/list/dict/module/tuple/range

Truthy values:

- Everything else

`and`/`or` short-circuit and return operand values. `not` returns a boolean.

### Format Strings

```walrus
let name = "Alice";
let age = 30;
let score = 95.5;

// Basic interpolation
println(f"Hello, {name}!");

// Multiple expressions
println(f"User: {name}, Age: {age}");

// Arithmetic expressions
println(f"Next year you'll be {age + 1}");

// Complex expressions
let items = [1, 2, 3];
println(f"List has {core.len(items)} items: {items}");
println(f"Score: {score * 100 / 100}%");
```

Raw strings keep backslashes as written, which suits regular expressions
and Windows paths; `r#"..."#` may also contain `"`:

```walrus
println(r"C:\new\table");         // C:\new\table
println(r#"say "hi""#);          // say "hi"
```

### Functions

```walrus
fn factorial : n {
    if n <= 1 {
        return 1;
    }
    return n * factorial(n - 1);
}

fn greet {  // no parameters: no `:`
    return "hello";
}

let result = factorial(5);  // 120
```

A function without a `return`, or with a bare `return;`, returns `void`.

### Anonymous Functions

```walrus
let square = : x {
    return x * x;
};

let result = square(7);  // 49
```

Nested named and anonymous functions close over lexical variables by reference. Captures
remain alive after the defining function returns and can be mutated by sibling closures:

```walrus
fn make_counter : initial {
    let value = initial;
    return : {
            value += 1;
            return value;
    };
}

let next = make_counter(10);
println(next()); // 11
println(next()); // 12
```

Extracting an instance method also preserves its receiver, so `let callback = value.method;`
can be passed around and called later without supplying `self` explicitly.

### Structs

```walrus
// Declared fields are the constructor's arguments, in order.
struct Point : x, y {
    fn distance : self, other {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        return (dx * dx + dy * dy) ** 0.5;
    }

    // A static method: no `self`.
    fn origin {
        return Point(0, 0);
    }
}

let p = Point(3, 4);
println(p.distance(Point.origin())); // 5

// `init` runs after the declared fields are set, and can add more.
struct Circle : center, radius {
    fn init : self {
        self.area = 3.14159 * radius * radius;
    }
}
```

A struct can define `+`, `-`, `*`, `/` and `%` for an instance on the left
of the operator. `a + b` then calls `a`'s method `+` with `b`:

```walrus
struct Vec : x, y {
    fn + : self, o {
        return Vec(self.x + o.x, self.y + o.y);
    }

    fn * : self, s {
        return Vec(self.x * s, self.y * s);
    }
}

let v = Vec(1, 2) + Vec(3, 4) * 2; // Vec(7, 10)
v += Vec(1, 1);
```

So that an overloaded operator never hides in plain sight, the language
server marks every operator that may call a method, and hover and
go-to-definition lead to it (see [`vscode/walrus`](vscode/walrus/README.md)).

### Control Flow

```walrus
// Conditionals
let score = 85;
if score >= 90 {
    println("A");
} else if score >= 80 {
    println("B");
} else {
    println("C");
}

// Conditional expression: `value if condition else other`
let grade = "pass" if score >= 60 else "fail";

// Match: the first arm with a matching pattern runs
match score / 10 {
    10, 9 => println("A"),
    5..9 => {
        let margin = score - 50;
        println(f"passed by {margin}");
    }
    _ => println("failed"),
}

// A match is also an expression
let letter = match score / 10 {
    10, 9 => "A",
    8 => "B",
    _ => "C",
};

// While loop
let i = 0;
while i < 5 {
    println(i);
    i = i + 1;
}

// For loop with range
for x in 0..10 {
    println(x);
}

// For loop with list
for item in [1, 2, 3, 4, 5] {
    println(item);
}
```

A `match` pattern is a value to compare with `==` (a literal, a variable or
any other expression), a range `a..b` or `..b`, or `_`, which matches
anything. An arm may list several patterns, separated by commas. The value
is evaluated once.

After `=>` comes a block, or an expression followed by `,` (optional after
the last arm). In a `match` statement it can also be a simple statement:
an assignment, `return`, `break`, `continue`, `throw` or `print`. If no arm
matches, nothing runs. `break` and `continue` in an arm act on the
enclosing loop.

Used as a value, a `match` gives the value of the arm that matched, or
`void` if none did, and every arm must be an expression. A `{` after `=>`
always starts a block, so an arm that gives a dict puts it in parentheses:
`1 => ({"a": 1}),`.

### FizzBuzz Example

```walrus
for n in 1..101 {
    let result = "";

    if n % 3 == 0 {
            result += "Fizz";
    }

    if n % 5 == 0 {
            result += "Buzz";
    }

    if result == "" {
            result = n;
    }

    println(result);
}
```

### Quicksort Example

```walrus
fn quicksort : arr {
    if core.len(arr) <= 1 {
            return arr;
    }

    let pivot = arr[0];
    let less = [];
    let equal = [];
    let greater = [];

    for x in arr {
            if x < pivot {
                    less.push(x);
            } else if x == pivot {
                    equal.push(x);
            } else {
                    greater.push(x);
            }
    }

    return quicksort(less) + equal + quicksort(greater);
}

let sorted = quicksort([64, 34, 25, 12, 22, 11, 90, 88]);
```

## Standard Library

`std/core` is imported automatically in every file as `core`:

| Function               | Description                                        |
| ---------------------- | -------------------------------------------------- |
| `core.len(x)`          | Length of a string, list, tuple, dict or module    |
| `core.str(x)`          | Convert a value to a string                        |
| `core.type(x)`         | Type name of a value                               |
| `core.chr(n)`          | The character with code point `n`                  |
| `core.ord(c)`          | The code point of a one-character string           |
| `core.iter(x)`         | Iterator over an iterable value                    |
| `core.input(prompt)`   | Read a line from stdin                             |
| `core.gc()`            | Run the garbage collector                          |
| `core.heap_stats()`    | Heap statistics as a dict                          |
| `core.gc_threshold(n)` | Set the allocation count that triggers collection  |

Other modules are imported explicitly:

| Module      | Contents                                  |
| ----------- | ----------------------------------------- |
| `std/io`    | Files                                     |
| `std/sys`   | Environment, arguments, working directory |
| `std/math`  | Math functions and random numbers         |
| `std/async` | Tasks and channels                        |
| `std/net`   | TCP sockets                               |
| `std/http`  | HTTP request parsing and responses        |
| `std/time`  | Clocks, UTC dates and ISO timestamps      |
| `std/fs`    | Directories and file metadata             |
| `std/path`  | Joining and splitting path strings        |
| `std/process` | Running other programs                  |
| `std/regex` | Regular expressions                       |
| `std/term`  | Raw keyboard input and terminal drawing   |
| `std/test`  | Assertions and a test runner              |

Lists, strings and dicts have built-in methods (`map`, `filter`,
`sort_by`, `join`, `find`, `items`, ...): see
[docs/methods.md](docs/methods.md).

See [docs/stdlib.md](docs/stdlib.md) for the full reference and
[docs/packages.md](docs/packages.md) for `import @package` and `Walrus.toml`.

## Examples

- [`examples/json_parser/`](examples/json_parser/): a recursive-descent JSON parser
- [`examples/pathfinding_visualizer/`](examples/pathfinding_visualizer/): A* maze search with ASCII snapshots
- [`examples/terminal_roguelike/`](examples/terminal_roguelike/): an ASCII roguelike simulation using structs, RNG, file I/O and `try`/`catch`
- [`examples/http_router_sim/`](examples/http_router_sim/): a small HTTP router
- [`examples/raytracer/`](examples/raytracer/): a ray tracer with shadows, mirrors and refracting glass, with Python, JavaScript and Lua ports for comparison
- [`examples/gameboy/`](examples/gameboy/): a Game Boy emulator that plays games at full speed in the terminal

## Development

```bash
cargo test                                         # unit tests; fixtures with and without the JIT
cargo test --no-default-features                   # the interpreter-only build
cargo test --test language_suite -- pass/async     # only fixtures matching a filter
cargo clippy --all-targets -- -D warnings
```

Language tests are programs in [`tests/fixtures`](tests/fixtures/) with their
expected output; see [tests/README.md](tests/README.md). Benchmarks comparing
Walrus with Python live in [`benchmarks/`](benchmarks/):

```bash
cargo build --release
python3 benchmarks/run_benchmarks.py
```

To profile heap usage with [dhat](https://docs.rs/dhat), build with
`--features dhat-heap`. For a debugger or a profiler that shows source lines,
build with `cargo build --profile profiling` (the release build with full debug
info, in `target/profiling/`). Release binaries are built with `--profile dist`,
the release build stripped of symbols.

[ARCHITECTURE.md](ARCHITECTURE.md) explains how the compiler, VM, garbage
collector, modules, async runtime and JIT fit together.

## Contributing

Contributions are welcome — see the [issue tracker](https://github.com/sb2bg/walrus/issues).
Please run the tests and clippy before opening a pull request.

## License

Walrus is licensed under the MIT License. See [LICENSE](LICENSE) for details.
