# Walrus Architecture

This document describes how Walrus runs a program, for people working on the
implementation. For the language itself, see the [README](README.md).

```
source ──► parser (LALRPOP) ──► AST ──► bytecode compiler ──► VM ──► (optional) JIT
                                              │                 │
                                              └──── heap ◄──────┘
```

## Source layout

| Path                      | Contents                                                        |
| ------------------------- | --------------------------------------------------------------- |
| `src/grammar.lalrpop`     | Grammar; LALRPOP generates the parser at build time             |
| `src/ast.rs`              | Syntax tree                                                     |
| `src/program.rs`          | Running a file, an imported module, or the REPL                 |
| `src/bundle.rs`           | Programs bundled into an executable (`walrus build`)            |
| `src/vm/compiler.rs`      | AST → bytecode (`BytecodeEmitter`)                              |
| `src/vm/optimize.rs`      | Compile-time constant folding                                   |
| `src/vm/opcode.rs`        | The instruction set                                             |
| `src/vm/peephole.rs`      | Instruction fusion and loop rotation                            |
| `src/vm/mod.rs`           | VM state and the dispatch loop (`dispatch`)                     |
| `src/vm/calls.rs`         | Calls, returns, method dispatch, member access                  |
| `src/vm/ops.rs`           | Arithmetic, comparison, indexing                                |
| `src/vm/state.rs`         | Stack and locals, closures, GC roots, exceptions, diagnostics   |
| `src/vm/modules.rs`       | Globals, module bindings, `import`                              |
| `src/vm/scheduler.rs`     | Async tasks, `await`, channels, I/O wakeups                     |
| `src/arenas.rs`           | The heap (`ValueHolder`) and the mark-and-sweep collector       |
| `src/string_table.rs`     | Interned string storage                                         |
| `src/gc.rs`               | Collection policy (when to collect) and size estimates          |
| `src/value.rs`            | `Value`, the VM's value representation                          |
| `src/native_registry/`    | Native functions (the standard library) and their dispatch      |
| `src/jit/`                | Profiling, and the Cranelift JIT compiler for hot functions     |
| `src/lsp_support.rs`      | Analysis used by the `walrus-lsp` language server               |
| `src/lsp_types.rs`        | Type inference that finds operators calling struct methods      |

## Values and the heap

`Value` is a 16-byte `Copy` enum: a tag and one 64-bit payload (checked at
compile time). Integers, floats, booleans and `void` are stored inline.
Everything else is a generation-checked slotmap key into the heap. Keys are
typed (`ListKey`, `DictKey`, …), so a list key can never be read as a dict,
and a stale key is caught by its generation rather than reading reused
memory. Every payload is a single word (floats as their bits, booleans and
keys widened to a word), so the compiler passes a `Value` in two registers
instead of copying it as an opaque 16-byte aggregate, whose vector loads
stall on the narrower stores that just wrote it. Keys are stored as
`NonZeroU64`, so an `Option` of a key is one word.

The heap, `ValueHolder`, has one arena per kind of object. Ranges are
interned in the heap, which keeps `Value` at one payload word. All strings
are interned (`string_table.rs`): equal strings share one key, so string
equality and hashing compare keys. Each stored string keeps a polynomial hash
of its bytes, from which the hash of a concatenation follows without reading
the result, and its length in characters. Long concatenations (1 KiB and up)
share an append-only buffer: each string is a prefix of its buffer, and
appending to the string that ends the buffer writes only the new bytes past
it, so `s += x` in a loop is linear rather than quadratic, wherever `s` lives.
No string's bytes ever change, so aliases are unaffected; appending to an
older prefix copies. A collection gives a surviving string bytes of its own
when its buffer is more than twice its length (unless it ends the buffer),
so a short string that outlives the long ones built from it does not keep
their bytes alive. Allocation counts only the bytes each string added;
marking counts a string's whole length, which it keeps alive.

Struct definitions keep their methods in a small vector searched linearly
by interned name: for the handful of methods a struct has, comparing a few
one-word keys beats hashing.

Struct instances use hidden classes (`structs.rs`). An instance holds a
pointer to its `Shape`, the ordered list of its field names, and a vector
of values in that order. Shapes form a tree: adding a field follows (or
makes) the transition from the current shape for that name, so instances
whose fields were added in the same order share one shape and pay for the
names once. Shapes are never freed; there are at most 65,536 of them, of at
most 64 fields. An instance that would pass either limit switches to
dictionary mode: it keeps its own names next to its values, under a shared
`DICTIONARY` shape that no cache ever matches. Native code caches the
slot a field had for a shape at each field access (`FieldCache` in
`jit/native.rs`): when the instance's shape is the cached one, a field read
or write is a compare and a load; otherwise it calls a function
(`find_field` in `jit/codegen.rs`) that scans the shape's names and fills
the cache. The scan runs once per shape an access sees, so it is kept out of
line, where it costs no compile time.

A program owns exactly one heap. The compiler interns constants into it, the
VM takes it over to run, and imported modules run on it too. There are no
thread-local heaps and no raw pointers into the heap.

## The bytecode compiler

`BytecodeEmitter` walks the AST and produces an `InstructionSet` per code unit
(the program and every function body). Each `InstructionSet` holds:

- the opcodes, with a parallel array of source spans for error messages;
- operand spans for instructions whose errors point at their operands
  (`a + b`, `x[i]`, …), kept in a side table so the operand stack stays plain
  values;
- the constant pool;
- a process-unique `CodeId`, which identifies the unit to the profiler and JIT.

The compiler resolves names statically: locals become frame slots, globals
become indices, and captured variables become upvalue indices. Captured locals
are boxed in heap cells so closures and their defining frame share them.
`return f(x)` compiles to `TailCall`, which reuses the current frame.

Frames have a fixed size, the most locals a code unit has live at once, and
all its slots exist while it runs. `let` compiles to `Define(slot)`, which
starts a fresh variable even in a slot that held a captured cell; for slots
no closure captures it is lowered to a plain store. Leaving a scope emits
nothing.

`peephole.rs` then fuses common sequences into single instructions: operands
read straight from locals and constants (`BinaryLL`, `BinaryLK`), results
written straight to a local (`BinaryLLTo`), compare-and-branch
(`JumpUnlessLL`), and calls of globals. It never fuses across a jump target.
Finally it rotates loops: the backward jump to a loop's header becomes the
header's test (`ForRangeLoop`, `JumpIfLL`), so each iteration runs one
branch instead of two.

`optimize.rs` folds constant expressions. Folding never changes behaviour: an
operation that would overflow or divide by zero is left for the VM, which
reports it with the right source location.

## The VM

The VM is a stack machine. Its state is:

- one value **stack** shared by all frames. A frame's locals are the
  fixed-size slice that starts at its frame pointer, and its operands go
  above them;
- a **call stack** of `CallFrame`s. A frame holds an `Rc` of the function it
  runs (bytecode, name, upvalues and module binding), its return address,
  frame pointer, the stack height to restore on return, and where its
  result goes: pushed, or into one of the caller's locals;
- **exception handlers** for active `try` blocks.

`dispatch` is the dispatch loop: one `match` over the opcode. It keeps the
current frame's code and frame pointer in local variables and reloads them
only when an instruction changes frames. Each arm is short and delegates to
helpers in `calls.rs`, `ops.rs`, `state.rs` and `modules.rs`. Common cases
have inline fast paths: integer arithmetic and comparison, boolean
conditions, global reads, and calls of plain bytecode functions.

### Calls

A call checks arity and then either enters a new frame (bytecode functions,
struct constructors running `init`) or produces its result directly (native
functions, `async fn`s, which return a task). As in Lua, the arguments are
already where the callee's first locals go: entering a frame copies nothing,
it only extends the stack by the callee's remaining locals. A method call on
an instance uses the instance's own stack slot as `self`. Returning truncates
the stack to the caller's height and pushes the result. Native functions read
their arguments in place on the stack, so they stay rooted if the native
re-enters the VM.

Built-in methods of lists, strings and dicts (`vm/methods.rs`) that run no
program code are Rust. Those that take a function (`map`, `filter`,
`sort_by`, ...) are written in Walrus (`vm/methods.walrus`): the module is
compiled and run on the heap the first time one of them is called, and
`list.map(f)` then calls its `list_map` with the list as the first
argument, an ordinary call, so the native code never has to re-enter the
VM from Rust and the JIT compiles these methods like any other function.

A struct's declared fields (`struct Vec : x, y, z`) compile to an `init`
that takes them as arguments and sets them, followed by the body of the
struct's own `init : self`, if any. Without one, the definition records the
fields, and construction sets them on the new instance with no frame at
all, natively too.

An arithmetic instruction whose left operand is a struct instance calls the
struct's operator method (`fn + : self, other`) as a method call with one
argument. A superinstruction that writes its result to a local
(`BinaryLLTo`, `IncrementLocal`, ...) has the method's frame write it there
on return instead of pushing it, so the instruction completes when the frame
returns, as it would have in place.

The call stack is limited to `MAX_CALL_DEPTH` (100,000) frames. Exceeding it
raises a catchable `StackOverflow` error instead of overflowing the native
stack.

### Arithmetic

Integer arithmetic is checked. Overflow raises a catchable `IntegerOverflow`
error rather than wrapping. That includes `<<` when bits would be lost;
`>>` is an arithmetic shift, and a negative shift count is an error. `%` takes the sign of the dividend, and
`i64::MIN % -1` is 0. Integers raised to a negative power produce a float.

### Errors and exceptions

Fallible operations return `WalrusResult<T>`, whose error is a boxed
`WalrusError`. Errors are rare, and a one-pointer `Err` keeps every fallible
call cheap on the success path.

`throw` and runtime errors inside a `try` unwind to the innermost live
handler. A runtime error becomes its message string. Without a handler, the
error propagates out of the VM with a stack trace (long traces are elided in
the middle).

## Garbage collection

The collector is a precise, non-moving, generational mark-and-sweep over
the arenas.

**Generations without moving.** Each arena entry has a mark state that
stays set after a collection ("sticky" mark bits): an object that survived
a collection is old. Each arena also lists the objects allocated since the
last collection. Most collections are young: they mark from the roots, stop
at objects that are already marked (old), and sweep only the young list, so
their cost follows what was allocated and what survived, not the size of
the heap. Once the old generation has doubled since the last full
collection, the next collection is full: it clears every mark first and
sweeps every arena.

**Write barrier.** An old object that comes to refer to a young one must
keep it alive. Every change to a heap object goes through `Arena::get_mut`,
which adds an old object to the arena's remembered list the first time it
changes after a collection (its state says so, so it is listed once). A
young collection marks the young objects that remembered objects refer to,
then forgets them. Native code stores list elements, pushes and struct
fields in place only into young or already remembered objects; an old one
it leaves to the runtime, which remembers it (`check_writable` in
`jit/codegen.rs`). A young collection reads every value of each remembered
object, so one large list that changes all the time would make each one
cost as much as its length: the next young collection is put off until as
many objects have been allocated, which bounds the work per allocation.

**Roots are explicit.** `VM::collect_roots` gathers everything the VM can
reach:

- the stack (locals and operands) and call frames (each frame's constants, upvalues,
  module binding and pending return value) of the running context;
- contexts parked while a nested run is in progress (`saved_contexts`), the
  suspended main program, suspended tasks and their waiters, and the task
  queue;
- globals;
- `inherited_roots`: when a module is imported, the importing VM's roots,
  which must survive collections that happen while the module runs.

The module cache lives in the heap and is always marked.

**Collection only happens at safepoints**: backward jumps (once per loop
iteration) and after entering a call frame. Native functions and VM helpers
can therefore hold `Value`s in Rust locals between safepoints without rooting
them. Code that runs the VM re-entrantly (`asyncx.yield`, awaiting a task)
first parks the current context in `saved_contexts` so its values stay rooted.

**Marking is iterative**, using an explicit work list, so deeply nested data
cannot overflow the native stack. Channels mark the values buffered in them.

**When to collect** is decided by `gc.rs`: a young collection after 4,096
allocations or an estimated 4 MiB, whichever comes first; a full one when
the old generation has doubled. `core.gc()` forces a full collection,
`core.gc_threshold(n)` sets the allocation threshold, and
`core.heap_stats()` reports counts. For testing the collector,
`WALRUS_GC_THRESHOLD=n` sets the threshold a program starts with, and
`WALRUS_GC_VERIFY=1` checks after each collection that no object refers to a
freed one, which is what a missing write barrier causes.

## Modules

`import "std/name"` builds a module from the native functions registered for
that module. `import "path"` and `import @package` resolve to a file (see
`program::resolve_module_path` and [docs/packages.md](docs/packages.md)) that
runs in a **nested VM on the same heap**. The importing VM hands its heap and
roots to the nested VM and takes the heap back afterwards. The module's
globals are exported as a `module` value: a dict that maps each exported name
to a slot, plus a list of the module's values, one slot per global in the
order the compiler numbered them (a hidden key holds the list). Functions it
defines carry a module binding that names the list, so they keep reading and
writing that module's globals, by index, when called from elsewhere, and an
importer reading `lib.name` sees the current value. Modules compare by
identity. Every module is cached by path and runs once per program. Circular
imports are reported as errors.

Every file implicitly starts with `import "std/core" as core`. A module does
not re-export that implicit import.

`walrus build` (`bundle.rs`) appends a program's sources to a copy of the
running executable, followed by a footer that gives their offset and length.
Every import is a string literal, so the build finds the files a program can
import by walking each file's syntax tree. It resolves each import as the VM
would, and records the importing file, the name and the file imported. At
startup `main` looks for the footer before reading its arguments. When it
finds one, it installs the bundle, and `resolve_module_path` and the source
reader answer from that record instead of the file system. Files are named
relative to the directory that holds them all, so errors show
`lib/util.walrus` and not the path where the program was built. On macOS the
build removes the runtime's signature, appends the bundle, and grows the
`__LINKEDIT` segment over it. It then signs the file ad hoc, which puts the
new signature after the footer. The code-signature load command says where
the signature starts, so the runtime looks for the footer there.

## Async

`async fn` calls create tasks; tasks are scheduled cooperatively on one
thread. `await` on a pending task suspends the current context (stack,
frames, handlers) and runs other work until the task settles. Channels
created by `asyncx.channel()` are heap objects; their ends are opaque
`Sender` / `Receiver` values.

Sockets run on an event loop (`stdlib/net.rs`): every socket is
non-blocking and registered with one `mio` poller per thread. A socket
operation (accept, read, read a line, read an HTTP request, write) is tried
at once on the VM thread and returns a settled task when the data is
already there. Otherwise it is parked on its socket, in order, as a
`Socket` task, and when nothing else can run the scheduler waits in the
poller and retries the parked operations of the sockets that became ready.
Read and write timeouts are deadlines on parked operations. Connecting
(which resolves host names) and file I/O run on a thread pool
(`vm/io_pool.rs`) that grows when every thread is blocked and wakes the
poller when a job finishes.

The scheduler polls only the awaited tasks that settle without telling it
(sleeps, timeouts, pool jobs, channel receives and the combinators); a
finished task or socket operation wakes its waiters itself, so a server
with thousands of idle connections does no work for them.

## Profiling and the JIT

With `--jit-stats`, the VM counts loop iterations at backward jumps and calls
per function, and records operand types at additions and call sites. Every
count is keyed by `CodeLocation`, a code unit's `CodeId` plus an instruction
offset. Offsets alone would be ambiguous, since every function's code starts
at 0.

Unless `--no-jit` is given (or the binary was built without the default `jit`
feature), whole functions are compiled to native code with Cranelift (`src/jit/`, driven by `vm/jit_support.rs`):

- **When.** A code unit counts its entries and loop iterations; at 1,000
  (`WALRUS_JIT_THRESHOLD` overrides it) it is analysed and queued for the
  compiler threads (`jit/worker.rs`): one per core the interpreter leaves
  free, up to four, so code units that become hot together are compiled
  together. Each has its own Cranelift module and code memory, and results
  install in whatever order they finish. The interpreter keeps running it
  meanwhile and installs the code once it is ready. A threshold of 0
  compiles everything at first sight and waits for it, for testing. The
  types of a function's locals on entry are profiled for the last 100
  entries before compiling, as are the types of the values its field,
  element, method and global reads produce. Calls made from native code
  count towards compiling the callee, as calls in the interpreter do.
- **Analysis** (`jit/analysis.rs`). A forward type inference gives every
  local and operand slot a type at every instruction (int, float, bool,
  void or any), starting from the profiled entry types. A read whose
  profile saw only ints, only floats or only bools is assumed to produce
  that type (`speculated` in `analysis.rs`). It also finds the
  resume points, where native code can be entered from the interpreter:
  the start and every loop header.
- **Code** (`jit/codegen.rs`). Every local and operand is a pair of
  Cranelift variables (tag and payload), so values live in registers.
  Integer and float arithmetic, comparisons and branches whose types are
  known run inline; integer overflow and division by zero are checked.
  Everything else calls a runtime helper (`Helper` in `jit/native.rs`).
  Native code checks the types it assumed where it is entered, and checks
  the tag of every speculated read; a failed check exits before the
  instruction, which the interpreter then runs. After 64 failed checks the
  code is recompiled without the profiled types.
  Operands whose type is not known statically take an inline integer path,
  then a float path, before any helper.
- **Objects.** List and tuple elements, list `len()` and `push()` (when the
  list has room), and struct instance fields are read and written in place.
  The heap arenas (`src/arena.rs`) have a fixed layout that native code
  reads: an entry is a version, a mark bit and the value, so a key's index
  and version find and validate an object with two loads. The layouts of
  `Vec` and of struct instances and shapes (`structs::layout`) are probed
  at startup; field accesses go through per-instruction field caches.
  Calling a struct definition with no `init`, or with only declared
  fields, allocates the instance in a helper, sized for the fields its
  instances ended up with before, and sets the declared fields from the
  arguments. A store
  that adds a field takes the cached shape transition in place when the
  instance has room. Loads and stores carry Cranelift alias regions
  (object memory, arena tables, field caches), so a store into an object
  does not force the arena table or cache loads around it to be repeated.
- **Bounds.** The analysis remembers compare-and-branch facts such as
  `i < n` on integer locals until either side is stored to. A `+ 1` or
  `- 1` on a local known to be below (or above) another value cannot
  overflow, so it is generated without the overflow check. Native code
  entered at a resume point checks the facts it relies on there.
- **Inlining** (`jit/inline.rs`). Small leaf functions (up to 48
  instructions, no calls, loops, closures or globals) called through a
  global, or as the method of the one struct among the globals that
  defines it, are generated in place in the caller. A guard checks that
  the global holds the same function, or that the receiver has the same
  struct definition, and makes the call as usual otherwise. Inlined code
  does no helper calls: anything it cannot do in place writes the caller's
  frame as it was at the call, writes a frame for the callee with a pending
  frame record, and exits, so the interpreter carries on inside the callee
  as if the call had been made.
- **Exits.** Anything native code does not handle (`await`, `throw`,
  imports, a helper that fails) writes the frame back to the VM stack and
  hands the instruction to the interpreter, which runs it (and raises the
  error, if there is one). The interpreter re-enters native code at the
  next loop header. Entering and leaving a `try` block is a helper call
  that gives the frame its `CallFrame` and installs or removes the
  handler; since every throw and error is raised in the interpreter after
  an exit, the handler finds the frame's stack written back, and the catch
  block runs in the interpreter.
- **Calls.** Each call site has a cache of the compiled function it last
  called: plain functions, struct methods keyed by the receiver's
  definition (an inline cache), and a module's functions, `lib.f(x)`,
  keyed by the module and the slot of its values that held the function
  (the hit checks that the slot still holds it). A callee from another
  module gets that module's values list with its native code, and reads
  and writes its globals there. An arithmetic instruction whose left
  operand is a struct instance calls the struct's operator method the
  same way, through a cache of its own. A hit calls the callee's native code
  directly, with no `CallFrame`: the caller records the frame in a pending
  list in the `JitContext` (`PendingFrame`), and the runtime turns pending
  frames into `CallFrame`s only when something needs them (a call through
  the runtime, a collection, an error, an exit). A function calling itself
  in tail position loops instead. A tail call to another function is an
  ordinary native call followed by a return, until the native stack is
  deep (`TAIL_CALL_STACK_LIMIT` slots); deeper than that it exits, and the
  interpreter's `TailCall` reuses the frame, so mutual recursion in tail
  position runs in constant space. Closures are called directly like any
  function: their captured cells are found through the running frame,
  pending or not. A call site that keeps seeing new closures of the same
  code refills its cache in place instead of giving up on caching. List,
  string and dict methods (unless a dict entry of the same name shadows
  the method), and native module functions such as `std/math`'s, are
  called without frames at all; native module functions are found through
  a small cache keyed by module and name.
- **Collection.** Native code polls the collector's counters inline at
  function entry and loop back edges, and writes its state back to the
  stack before collecting, so the roots are exact as in the interpreter.

Code memory is never freed. Code that cannot be compiled (too large, or
an analysis failure) stays interpreted. A panic in the compiler fails that
one code unit, which stays interpreted, and the compiler thread carries on.
`--jit-stats` reports how many code units were compiled, how many call
sites were inlined and the time spent compiling; `WALRUS_JIT_DUMP=1` prints each unit's machine code to
stderr.

## Testing

`tests/language_suite.rs` runs every program under `tests/fixtures`:

- `pass/**.walrus` must succeed and print exactly the companion `.stdout`;
- `fail/**.walrus` must fail with stderr containing the companion `.stderr`.

Optional `.stdin`, `.env` and `.exitcode` files configure a run, and
`WALRUS_TEST_TMP` names a private scratch directory for files. Each fixture
is a separate test, so `cargo test --test language_suite -- pass/async` runs a
subset. With the `jit` feature (the default), each pass fixture runs twice,
with the JIT and with `--no-jit`, and both must produce the same output; set `WALRUS_JIT_THRESHOLD=0` to compile every
function they run. CI also runs the suite with `WALRUS_GC_THRESHOLD=64
WALRUS_GC_VERIFY=1`, which collects often and checks the heap each time.

`tests/repl.rs` drives the REPL through stdin. `tests/format.rs` formats
every program in the repository and checks that each keeps its syntax tree
and that formatting again changes nothing; CI also runs `walrus fmt
--check` on them.

## Formatter

`src/format.rs` classifies each character as code, string or comment with
the lexer's rules (f-string interpolations included), then rewrites
whitespace in code only: indentation from a stack of open brackets (each
remembering the indent of the line that opened it, so `xs.map(: x {`
indents its body once), one extra level for a continued expression, and
spacing around brackets and separators. `format_checked` parses the file
before and after and refuses to write a result whose syntax tree, spans
aside, differs.

## Language server

`walrus-lsp` (`src/bin/walrus-lsp.rs`) serves diagnostics, symbols, hover,
signature help, go-to-definition, references, highlights, rename,
completion and formatting from the analysis in `lsp_support.rs`.

Because `a + b` can call a method, the server marks every arithmetic
operator that may do so with a semantic token, and hover and
go-to-definition on the operator lead to the method. `lsp_types.rs` decides
which operators those are with a flow-insensitive type inference over the
whole file: each variable, parameter, field (per struct), function result
and method result gets one type, joined over every assignment and
iterated to a fixed point. Values the program has not given a type yet
start as unknown-but-optimistic, so a field set later in `init` does not
make every use of it unknown. An operator whose left operand is an
instance of a struct that defines it is `overloaded`; one whose left
operand could be any value, in a file where some struct defines that
operator, is `possiblyOverloaded`, and lists every candidate. Operators on
numbers, strings, lists and the other built-in types are not marked.
