# Walrus VS Code Extension

This extension provides:

- Syntax highlighting for `.walrus` files
- Language Server Protocol (LSP) support powered by `walrus-lsp`
- Hover docs, scoped completion, signature help
- Go to definition, find references, rename symbol
- Document symbols and document highlights
- Operators that call a struct's operator method marked in the code (see below)

## Operator methods

A struct can define `+ - * / %` for itself (`fn + : self, other`), so
`a + b` may call a method instead of doing arithmetic. The language server
infers types to tell them apart, and the extension shows:

- **bold underlined** operators: they call a struct's method, because
  their left operand is an instance of that struct;
- *italic underlined* operators: their left operand's type could not be
  worked out, and some struct defines the operator, so they may call its
  method;
- plain operators: arithmetic (or string and list `+`).

Hover over a marked operator to see which method it calls, and go to
definition to jump to it. The styles are default settings
(`editor.semanticTokenColorCustomizations`), which your own settings or
theme can change: the token type is `operator`, with the modifier
`overloaded` or `possiblyOverloaded`.

## Setup

1. Build the language server from the repository root:

   ```bash
   cargo build --release --bin walrus-lsp
   ```

2. Install extension dependencies:

   ```bash
   cd vscode/walrus
   npm install
   ```

3. Launch the extension in VS Code:

   - Open `vscode/walrus` in VS Code.
   - Press `F5` to start an Extension Development Host.
   - Open a `.walrus` file.

## Settings

- `walrus.languageServer.path`: Executable path (default: `walrus-lsp`)
- `walrus.languageServer.args`: Extra args for the server

If `walrus-lsp` is not in your `PATH`, point `walrus.languageServer.path` to:

`/absolute/path/to/walrus/target/release/walrus-lsp`
