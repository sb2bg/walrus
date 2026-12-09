use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{backtrace, panic};

use clap::{Parser as ClapParser, Subcommand};
use log::{LevelFilter, trace};
use simplelog::SimpleLogger;

use walrus::WalrusResult;
use walrus::error::WalrusError;
use walrus::program::{JitOpts, Opts, Program};
use walrus::{bundle, package};

mod fmt;

#[cfg(not(feature = "dhat-heap"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// profile heap usage with dhat
#[cfg(feature = "dhat-heap")]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

#[derive(ClapParser, Debug)]
#[clap(
    author,
    version,
    about,
    long_about = None,
    args_conflicts_with_subcommands = true,
    trailing_var_arg = true
)]
struct Args {
    #[clap(subcommand)]
    command: Option<Command>,

    /// The script to run, then its arguments (`sys.args()` returns them);
    /// everything after the script's path is passed to it
    #[clap(value_name = "FILE [ARGS]", index = 1, allow_hyphen_values = true)]
    script: Vec<String>,

    #[clap(long = "disassemble", help = "Print the bytecode disassembly")]
    disassemble: bool,

    #[clap(short = 'd', long = "debug", help = "Log debug output")]
    debug: bool,

    #[clap(long = "debugger", help = "Enable interactive debugger")]
    debugger: bool,

    #[clap(short = 't', long = "trace", help = "Log trace output")]
    trace: bool,

    #[clap(
        long = "jit-stats",
        help = "Show JIT profiling statistics after execution"
    )]
    jit_stats: bool,

    #[clap(
        long = "no-jit-profile",
        help = "Disable JIT profiling (for benchmarking baseline)"
    )]
    no_jit_profile: bool,

    #[clap(
        long = "no-jit",
        help = "Run everything in the interpreter instead of compiling hot code to native code"
    )]
    no_jit: bool,

    /// Compiling hot code is the default; the flag stays accepted for older
    /// scripts and tools.
    #[clap(long = "jit", hide = true, conflicts_with = "no_jit")]
    jit: bool,

    #[clap(
        long = "sync-lock",
        help = "Generate or update Walrus.lock from path dependencies in Walrus.toml"
    )]
    sync_lock: bool,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Format Walrus source files in place
    Fmt {
        /// Files or directories (searched for .walrus files); the current
        /// directory if none
        paths: Vec<PathBuf>,

        /// Change nothing; list the files that are not formatted and fail if
        /// there are any
        #[clap(long)]
        check: bool,
    },
    /// Bundle a program, and every file it imports, into a single executable
    /// that runs it on machines without Walrus
    Build {
        /// The file the program starts in
        file: PathBuf,

        /// Where to write the executable; by default named after the program,
        /// in the current directory
        #[clap(short, long, value_name = "PATH")]
        output: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    panic::set_hook(Box::new(|err| {
        eprintln!(
            "{}",
            WalrusError::UnknownError {
                message: err.to_string(),
            }
        );

        trace!("Backtrace -> {}", backtrace::Backtrace::capture());
    }));

    #[cfg(feature = "dhat-heap")]
    let _profiler = dhat::Profiler::new_heap();

    // An executable made by `walrus build` runs its program, with every
    // argument passed to it.
    match bundle::embedded() {
        Ok(Some(program)) => return report(run_bundle(program)),
        Ok(None) => {}
        Err(err) => {
            eprintln!("error: cannot read the program bundled into this executable: {err}");
            return ExitCode::FAILURE;
        }
    }

    let mut args = Args::parse();
    match args.command.take() {
        Some(Command::Fmt { paths, check }) => fmt::run(paths, check),
        Some(Command::Build { file, output }) => report(build(&file, output.as_deref())),
        None => report(try_main(args)),
    }
}

fn report(result: WalrusResult<()>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!();
            err.write_cli(std::io::stderr().lock())
                .unwrap_or_else(|_| eprintln!("[ERROR] Fatal exception during execution -> {err}"));
            eprintln!();
            ExitCode::FAILURE
        }
    }
}

fn run_bundle(program: bundle::Bundle) -> WalrusResult<()> {
    walrus::set_script_args(std::env::args().collect());
    let program = bundle::install(program);
    let entry = PathBuf::from(program.entry());
    Program::new_with_jit_opts(Some(entry), None, Opts::Compile, JitOpts::default())?.execute()?;
    Ok(())
}

fn build(file: &Path, output: Option<&Path>) -> WalrusResult<()> {
    let built = bundle::build(file, output)?;
    println!(
        "Built {} ({} {}, {:.1} MB)",
        built.path.display(),
        built.files,
        if built.files == 1 { "file" } else { "files" },
        built.size as f64 / 1_000_000.0
    );
    Ok(())
}

fn try_main(args: Args) -> WalrusResult<()> {
    if args.sync_lock {
        let cwd =
            std::env::current_dir().map_err(|source| Box::new(WalrusError::IOError { source }))?;
        let lock_path = package::sync_lock_from(&cwd)?;
        println!("Updated {}", lock_path.display());
        return Ok(());
    }

    setup_logger(if args.trace {
        LevelFilter::Trace
    } else if args.debug {
        LevelFilter::Debug
    } else {
        LevelFilter::Warn
    })?;

    let opts = if args.disassemble {
        Opts::Disassemble
    } else {
        Opts::Compile
    };

    if args.jit && !cfg!(feature = "jit") {
        eprintln!("warning: --jit has no effect: walrus was built without the `jit` feature");
    }

    let jit_opts = JitOpts {
        show_stats: args.jit_stats,
        disable_profiling: args.no_jit_profile,
        enable_jit: !args.no_jit,
        enable_debugger: args.debugger,
    };

    let file = args.script.first().map(PathBuf::from);
    if !args.script.is_empty() {
        walrus::set_script_args(args.script);
    }

    create_shell(file, opts, jit_opts)?;
    Ok(())
}

fn create_shell(file: Option<PathBuf>, opts: Opts, jit_opts: JitOpts) -> WalrusResult<()> {
    Program::new_with_jit_opts(file, None, opts, jit_opts)?.execute()?;
    Ok(())
}

fn setup_logger(level: LevelFilter) -> WalrusResult<()> {
    match SimpleLogger::init(level, simplelog::Config::default()) {
        Ok(_) => Ok(()),
        Err(err) => Err(Box::new(WalrusError::UnknownError {
            message: err.to_string(),
        })),
    }
}
