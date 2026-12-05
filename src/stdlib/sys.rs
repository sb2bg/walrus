pub fn env_get(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

static SCRIPT_ARGS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// Set what `sys.args()` returns: the script's path, then its own
/// arguments. The interpreter's options are not among them.
pub fn set_script_args(args: Vec<String>) {
    let _ = SCRIPT_ARGS.set(args);
}

/// The script's path and arguments (the process's arguments if the script
/// was not started by the `walrus` command).
pub fn args() -> Vec<String> {
    match SCRIPT_ARGS.get() {
        Some(args) => args.clone(),
        None => std::env::args().collect(),
    }
}

/// Get current working directory
pub fn cwd() -> Option<String> {
    std::env::current_dir()
        .ok()
        .map(|p| p.to_string_lossy().to_string())
}
