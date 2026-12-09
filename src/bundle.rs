//! Programs bundled into a copy of the `walrus` executable (`walrus build`).
//!
//! A bundle is a program's source files, the ones it imports included,
//! appended to a copy of the runtime, then a footer that says where they
//! are. When an executable finds a bundle in itself it runs that program
//! instead of reading its command line. Imports are resolved once, when the
//! bundle is built, and the bundle records each answer, so a bundled
//! program never looks at the file system for its modules.
//!
//! macOS needs more: a Mach-O executable must be signed, and its signature
//! covers the whole file up to the signature. Building there removes the
//! runtime's signature, appends the bundle, grows the `__LINKEDIT` segment to
//! the end of the file so the bundle is part of the image, and signs the
//! result again (ad hoc). The new signature then follows the footer, which
//! the code signature's load command finds.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use crate::WalrusResult;
use crate::error::WalrusError;

/// Ends every bundle.
const MAGIC: &[u8; 8] = b"WLRSBNDL";
/// The payload's offset and length, then [`MAGIC`].
const FOOTER_LEN: u64 = 24;
/// Changes whenever the payload's layout does.
const FORMAT: u32 = 1;

/// A program's source files and how its imports resolve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bundle {
    /// Each file's name and source; the program's entry first. Names are
    /// relative to the directory holding every file, with `/` separators.
    files: Vec<(String, String)>,
    /// The importing file's name and the name it imports, to the name of
    /// the imported file.
    links: HashMap<(String, String), String>,
}

static ACTIVE: OnceLock<Bundle> = OnceLock::new();

impl Bundle {
    /// The name of the file the program starts in.
    pub fn entry(&self) -> &str {
        &self.files[0].0
    }

    pub(crate) fn source(&self, name: &str) -> Option<&str> {
        self.files
            .iter()
            .find(|(file, _)| file == name)
            .map(|(_, source)| source.as_str())
    }

    pub(crate) fn resolve(&self, importer: &str, module: &str) -> Option<&str> {
        self.links
            .get(&(importer.to_string(), module.to_string()))
            .map(String::as_str)
    }

    fn encode(&self) -> Vec<u8> {
        fn put(out: &mut Vec<u8>, text: &str) {
            out.extend_from_slice(&(text.len() as u64).to_le_bytes());
            out.extend_from_slice(text.as_bytes());
        }
        let mut out = Vec::new();
        out.extend_from_slice(&FORMAT.to_le_bytes());
        out.extend_from_slice(&(self.files.len() as u64).to_le_bytes());
        for (name, source) in &self.files {
            put(&mut out, name);
            put(&mut out, source);
        }
        // Sorted, so building the same program twice gives the same bytes.
        let mut links: Vec<_> = self.links.iter().collect();
        links.sort();
        out.extend_from_slice(&(links.len() as u64).to_le_bytes());
        for ((importer, module), target) in links {
            put(&mut out, importer);
            put(&mut out, module);
            put(&mut out, target);
        }
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        struct Reader<'a>(&'a [u8]);
        impl<'a> Reader<'a> {
            fn take(&mut self, len: u64) -> Result<&'a [u8], String> {
                let len = usize::try_from(len).map_err(|_| "a length is too large")?;
                if len > self.0.len() {
                    return Err("it ends early".into());
                }
                let (taken, rest) = self.0.split_at(len);
                self.0 = rest;
                Ok(taken)
            }
            fn u64(&mut self) -> Result<u64, String> {
                Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
            fn text(&mut self) -> Result<String, String> {
                let len = self.u64()?;
                String::from_utf8(self.take(len)?.to_vec())
                    .map_err(|_| "a file is not UTF-8".into())
            }
        }

        let mut reader = Reader(bytes);
        let format = u32::from_le_bytes(reader.take(4)?.try_into().unwrap());
        if format != FORMAT {
            return Err(format!(
                "it was built by a version of Walrus that writes bundles differently (format {format}, expected {FORMAT})"
            ));
        }
        let mut files = Vec::new();
        for _ in 0..reader.u64()? {
            files.push((reader.text()?, reader.text()?));
        }
        if files.is_empty() {
            return Err("it holds no files".into());
        }
        let mut links = HashMap::new();
        for _ in 0..reader.u64()? {
            let key = (reader.text()?, reader.text()?);
            links.insert(key, reader.text()?);
        }
        Ok(Self { files, links })
    }
}

/// Make `bundle` the program's source: from now on modules are read from it,
/// not from the file system.
pub fn install(bundle: Bundle) -> &'static Bundle {
    ACTIVE.get_or_init(|| bundle)
}

/// The bundle the running program comes from, if it is bundled.
pub(crate) fn active() -> Option<&'static Bundle> {
    ACTIVE.get()
}

/// The bundle appended to the running executable, if there is one.
pub fn embedded() -> io::Result<Option<Bundle>> {
    let mut file = File::open(std::env::current_exe()?)?;
    let Some((offset, len)) = locate(&mut file)? else {
        return Ok(None);
    };
    let mut payload = vec![0; usize::try_from(len).map_err(io::Error::other)?];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut payload)?;
    Bundle::decode(&payload)
        .map(Some)
        .map_err(|reason| io::Error::new(io::ErrorKind::InvalidData, reason))
}

/// The offset and length of the bundle in `file`, if it holds one.
fn locate(file: &mut File) -> io::Result<Option<(u64, u64)>> {
    let size = file.metadata()?.len();
    if let Some(found) = footer_ending_at(file, size)? {
        return Ok(Some(found));
    }

    // A signed Mach-O executable ends with its signature, which follows the
    // footer, perhaps after some padding. Whatever goes wrong looking there,
    // the executable holds no bundle.
    Ok(before_signature(file, size).ok().flatten())
}

fn before_signature(file: &mut File, size: u64) -> io::Result<Option<(u64, u64)>> {
    let mut header = vec![0; 32];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut header)?;
    if !macho::is_macho(&header) {
        return Ok(None);
    }
    let commands_len = u64::from(macho::read_u32(&header, 20));
    if 32 + commands_len > size.min(1 << 20) {
        return Ok(None);
    }
    header.resize(32 + commands_len as usize, 0);
    file.read_exact(&mut header[32..])?;
    let Some((signature, _)) = macho::code_signature(&header) else {
        return Ok(None);
    };
    let signature = u64::from(signature).min(size);
    let window = signature.min(4096);
    let mut before = vec![0; window as usize];
    file.seek(SeekFrom::Start(signature - window))?;
    file.read_exact(&mut before)?;
    let padding = before.iter().rev().take_while(|&&byte| byte == 0).count() as u64;
    footer_ending_at(file, signature - padding)
}

fn footer_ending_at(file: &mut File, end: u64) -> io::Result<Option<(u64, u64)>> {
    if end < FOOTER_LEN {
        return Ok(None);
    }
    let mut footer = [0; FOOTER_LEN as usize];
    file.seek(SeekFrom::Start(end - FOOTER_LEN))?;
    file.read_exact(&mut footer)?;
    if &footer[16..] != MAGIC {
        return Ok(None);
    }
    let offset = u64::from_le_bytes(footer[..8].try_into().unwrap());
    let len = u64::from_le_bytes(footer[8..16].try_into().unwrap());
    if offset
        .checked_add(len)
        .is_none_or(|payload_end| payload_end > end - FOOTER_LEN)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the bundle's footer points outside the file",
        ));
    }
    Ok(Some((offset, len)))
}

/// What [`build`] made.
pub struct Built {
    pub path: PathBuf,
    /// The source files bundled, the entry included.
    pub files: usize,
    /// The executable's size in bytes.
    pub size: u64,
}

/// Bundle the program that starts in `entry` into a copy of the running
/// executable, written to `output` (by default named after the program).
pub fn build(entry: &Path, output: Option<&Path>) -> WalrusResult<Built> {
    let bundle = collect(entry)?;
    let output = match output {
        Some(output) => output.to_path_buf(),
        None => default_output(entry)?,
    };
    if output.is_dir() {
        return Err(generic(format!(
            "cannot write the executable to '{}', which is a directory; choose another path with --output",
            output.display()
        )));
    }

    let runtime_path = std::env::current_exe().map_err(io_error)?;
    let cannot_read = |err| {
        generic(format!(
            "cannot read the runtime '{}': {err}",
            runtime_path.display()
        ))
    };
    let mut runtime = fs::read(&runtime_path).map_err(cannot_read)?;
    {
        let mut file = File::open(&runtime_path).map_err(cannot_read)?;
        if let Some((offset, _)) = locate(&mut file).map_err(cannot_read)? {
            // This executable is a bundle itself: build from the runtime.
            runtime.truncate(offset as usize);
        }
    }

    let payload = bundle.encode();
    let image = if macho::is_macho(&runtime) {
        build_macho(runtime, &payload, &output)?
    } else {
        append(runtime, &payload)
    };
    fs::write(&output, &image).map_err(|err| cannot_write(&output, err))?;
    if macho::is_macho(&image) {
        codesign(&["--force", "--sign", "-"], &output)?;
    }
    make_executable(&output)?;

    let size = image.len() as u64;
    Ok(Built {
        path: output,
        files: bundle.files.len(),
        size,
    })
}

/// `runtime`, then `payload` and its footer, padded so the footer ends at a
/// multiple of 16 bytes (where `codesign` puts a signature).
fn append(mut image: Vec<u8>, payload: &[u8]) -> Vec<u8> {
    image.resize(image.len().next_multiple_of(16), 0);
    let offset = image.len() as u64;
    image.extend_from_slice(payload);
    let footer_start = (image.len() as u64 + FOOTER_LEN).next_multiple_of(16) - FOOTER_LEN;
    image.resize(footer_start as usize, 0);
    image.extend_from_slice(&offset.to_le_bytes());
    image.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    image.extend_from_slice(MAGIC);
    image
}

/// The image of a Mach-O bundle, before it is signed: the runtime without its
/// signature, then the bundle, inside the `__LINKEDIT` segment.
fn build_macho(runtime: Vec<u8>, payload: &[u8], output: &Path) -> WalrusResult<Vec<u8>> {
    let runtime = if macho::code_signature(&runtime).is_some() {
        fs::write(output, &runtime).map_err(|err| cannot_write(output, err))?;
        codesign(&["--remove-signature"], output)?;
        fs::read(output).map_err(|err| cannot_write(output, err))?
    } else {
        runtime
    };
    let mut image = append(runtime, payload);
    let len = image.len() as u64;
    macho::extend_linkedit(&mut image, len)
        .map_err(|reason| generic(format!("cannot bundle into this executable: {reason}")))?;
    Ok(image)
}

fn codesign(args: &[&str], file: &Path) -> WalrusResult<()> {
    let status = std::process::Command::new("codesign")
        .args(args)
        .arg(file)
        .status()
        .map_err(|err| {
            generic(format!(
                "cannot run codesign, which macOS needs to sign the executable: {err}"
            ))
        })?;
    if status.success() {
        Ok(())
    } else {
        Err(generic(format!(
            "codesign {} failed ({status})",
            args.join(" ")
        )))
    }
}

#[cfg(unix)]
fn make_executable(file: &Path) -> WalrusResult<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(file, fs::Permissions::from_mode(0o755))
        .map_err(|err| cannot_write(file, err))
}

#[cfg(not(unix))]
fn make_executable(_file: &Path) -> WalrusResult<()> {
    Ok(())
}

/// Named after the entry file, or after its directory when it is a
/// `main.walrus`; in the current directory.
fn default_output(entry: &Path) -> WalrusResult<PathBuf> {
    let entry = entry.canonicalize().map_err(|_| not_found(entry))?;
    let stem = entry.file_stem().unwrap_or_default();
    let name = if stem == "main" {
        entry.parent().and_then(Path::file_name).unwrap_or(stem)
    } else {
        stem
    };
    let mut output = PathBuf::from(name);
    if cfg!(windows) {
        output.set_extension("exe");
    }
    Ok(output)
}

/// Read the program that starts in `entry` and every file it imports,
/// checking that each compiles.
fn collect(entry: &Path) -> WalrusResult<Bundle> {
    let entry = entry.canonicalize().map_err(|_| not_found(entry))?;
    let mut sources: Vec<(PathBuf, String)> = Vec::new();
    let mut seen = HashSet::new();
    let mut links: Vec<(PathBuf, String, PathBuf)> = Vec::new();
    let mut queue = VecDeque::from([entry.clone()]);
    seen.insert(entry);

    while let Some(path) = queue.pop_front() {
        let filename = path.to_string_lossy().into_owned();
        let source = fs::read_to_string(&path).map_err(|_| not_found(&path))?;
        crate::program::check_source(&filename, &source)?;
        for module in crate::program::imports_of(&filename, &source)? {
            if is_builtin_module(&module) {
                continue;
            }
            let target = crate::program::resolve_module_path(&module, &filename)?;
            if seen.insert(target.clone()) {
                queue.push_back(target.clone());
            }
            links.push((path.clone(), module, target));
        }
        sources.push((path, source));
    }

    let root = common_directory(sources.iter().map(|(path, _)| path.as_path()));
    let name = |path: &Path| -> String {
        let relative = path.strip_prefix(&root).unwrap_or(path);
        relative
            .components()
            .filter_map(|component| match component {
                Component::Normal(part) => Some(part.to_string_lossy()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/")
    };
    Ok(Bundle {
        files: sources
            .iter()
            .map(|(path, source)| (name(path), source.clone()))
            .collect(),
        links: links
            .iter()
            .map(|(importer, module, target)| ((name(importer), module.clone()), name(target)))
            .collect(),
    })
}

/// Modules built into the runtime, which a bundle needs no copy of.
fn is_builtin_module(name: &str) -> bool {
    name.starts_with("std/")
        || crate::native_registry::module_functions(name).is_some()
        || crate::stdlib::walrus_module(name).is_some()
}

/// The deepest directory holding every one of `files`.
fn common_directory<'a>(mut files: impl Iterator<Item = &'a Path>) -> PathBuf {
    let Some(first) = files.next() else {
        return PathBuf::new();
    };
    let mut common = first.parent().unwrap_or(first).to_path_buf();
    for file in files {
        while !file.starts_with(&common) {
            if !common.pop() {
                return PathBuf::new();
            }
        }
    }
    common
}

fn io_error(source: io::Error) -> Box<WalrusError> {
    Box::new(WalrusError::IOError { source })
}

fn cannot_write(path: &Path, err: io::Error) -> Box<WalrusError> {
    generic(format!("cannot write '{}': {err}", path.display()))
}

fn generic(message: String) -> Box<WalrusError> {
    Box::new(WalrusError::GenericError { message })
}

fn not_found(path: &Path) -> Box<WalrusError> {
    Box::new(WalrusError::FileNotFound {
        filename: path.to_string_lossy().into_owned(),
    })
}

/// Just enough of the Mach-O format (64-bit, little-endian) to bundle into
/// an executable and find the bundle again.
mod macho {
    const MAGIC_64: u32 = 0xfeed_facf;
    const LC_SEGMENT_64: u32 = 0x19;
    const LC_CODE_SIGNATURE: u32 = 0x1d;
    const HEADER_LEN: usize = 32;
    /// The page size of arm64 macOS, which segment sizes are rounded to.
    const PAGE: u64 = 0x4000;

    pub fn read_u32(bytes: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    fn read_u64(bytes: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    }

    fn write_u64(bytes: &mut [u8], at: usize, value: u64) {
        bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    pub fn is_macho(bytes: &[u8]) -> bool {
        bytes.len() >= HEADER_LEN && read_u32(bytes, 0) == MAGIC_64
    }

    /// Each load command's kind and where it starts.
    fn commands(bytes: &[u8]) -> Vec<(u32, usize)> {
        let count = read_u32(bytes, 16) as usize;
        let end = (HEADER_LEN + read_u32(bytes, 20) as usize).min(bytes.len());
        let mut found = Vec::with_capacity(count);
        let mut at = HEADER_LEN;
        for _ in 0..count {
            if at + 8 > end {
                break;
            }
            let size = read_u32(bytes, at + 4) as usize;
            found.push((read_u32(bytes, at), at));
            if size < 8 {
                break;
            }
            at += size;
        }
        found
    }

    /// The offset and size of the code signature, if the executable is
    /// signed. `bytes` must hold the header and the load commands.
    pub fn code_signature(bytes: &[u8]) -> Option<(u32, u32)> {
        if !is_macho(bytes) {
            return None;
        }
        commands(bytes)
            .into_iter()
            .find(|&(kind, at)| kind == LC_CODE_SIGNATURE && at + 16 <= bytes.len())
            .map(|(_, at)| (read_u32(bytes, at + 8), read_u32(bytes, at + 12)))
    }

    /// Grow the `__LINKEDIT` segment, which must be the last in the file, to
    /// end at `file_len`.
    pub fn extend_linkedit(bytes: &mut [u8], file_len: u64) -> Result<(), String> {
        if code_signature(bytes).is_some() {
            return Err("it is still signed".into());
        }
        let segment = commands(bytes)
            .into_iter()
            .find(|&(kind, at)| {
                kind == LC_SEGMENT_64 && at + 72 <= bytes.len() && {
                    let name = &bytes[at + 8..at + 24];
                    name.starts_with(b"__LINKEDIT\0")
                }
            })
            .map(|(_, at)| at)
            .ok_or("it has no __LINKEDIT segment")?;
        let file_offset = read_u64(bytes, segment + 40);
        let file_size = read_u64(bytes, segment + 48);
        if file_offset + file_size > file_len {
            return Err("its __LINKEDIT segment is not at its end".into());
        }
        let file_size = file_len - file_offset;
        write_u64(bytes, segment + 32, file_size.next_multiple_of(PAGE));
        write_u64(bytes, segment + 48, file_size);
        Ok(())
    }

    #[cfg(test)]
    pub mod tests {
        use super::*;

        /// A header with a `__TEXT` and a `__LINKEDIT` segment, and a code
        /// signature if `signature` is given.
        pub fn executable(linkedit: (u64, u64), signature: Option<(u32, u32)>) -> Vec<u8> {
            let mut commands = Vec::new();
            for (name, offset, size) in [
                (&b"__TEXT"[..], 0, 0x4000),
                (b"__LINKEDIT", linkedit.0, linkedit.1),
            ] {
                let mut command = vec![0; 72];
                command[..4].copy_from_slice(&LC_SEGMENT_64.to_le_bytes());
                command[4..8].copy_from_slice(&72u32.to_le_bytes());
                command[8..8 + name.len()].copy_from_slice(name);
                command[32..40].copy_from_slice(&size.next_multiple_of(PAGE).to_le_bytes());
                command[40..48].copy_from_slice(&offset.to_le_bytes());
                command[48..56].copy_from_slice(&size.to_le_bytes());
                commands.push(command);
            }
            if let Some((offset, size)) = signature {
                let mut command = vec![0; 16];
                command[..4].copy_from_slice(&LC_CODE_SIGNATURE.to_le_bytes());
                command[4..8].copy_from_slice(&16u32.to_le_bytes());
                command[8..12].copy_from_slice(&offset.to_le_bytes());
                command[12..16].copy_from_slice(&size.to_le_bytes());
                commands.push(command);
            }
            let mut bytes = vec![0; HEADER_LEN];
            bytes[..4].copy_from_slice(&MAGIC_64.to_le_bytes());
            bytes[16..20].copy_from_slice(&(commands.len() as u32).to_le_bytes());
            let commands = commands.concat();
            bytes[20..24].copy_from_slice(&(commands.len() as u32).to_le_bytes());
            bytes.extend(commands);
            bytes.resize((linkedit.0 + linkedit.1) as usize, 0xAB);
            bytes
        }

        #[test]
        fn linkedit_grows_to_the_end_of_the_file() {
            let mut bytes = executable((0x4000, 0x100), None);
            extend_linkedit(&mut bytes, 0x4000 + 0x5000).unwrap();
            let linkedit = commands(&bytes)[1].1;
            assert_eq!(read_u64(&bytes, linkedit + 48), 0x5000);
            assert_eq!(read_u64(&bytes, linkedit + 32), 0x8000);
        }

        #[test]
        fn a_signed_executable_is_refused() {
            let mut bytes = executable((0x4000, 0x200), Some((0x4100, 0x100)));
            assert_eq!(code_signature(&bytes), Some((0x4100, 0x100)));
            assert!(extend_linkedit(&mut bytes, 0x5000).is_err());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn sample() -> Bundle {
        Bundle {
            files: vec![
                (
                    "app/main.walrus".into(),
                    "import \"lib\";\nprintln(lib.x);\n".into(),
                ),
                ("app/lib.walrus".into(), "let x = \"é\";\n".into()),
            ],
            links: HashMap::from([(
                ("app/main.walrus".into(), "lib".into()),
                "app/lib.walrus".into(),
            )]),
        }
    }

    fn temp_file(name: &str, bytes: &[u8]) -> File {
        let path =
            std::env::temp_dir().join(format!("walrus-bundle-{}-{name}", std::process::id()));
        let mut file = File::create(&path).unwrap();
        file.write_all(bytes).unwrap();
        drop(file);
        let file = File::open(&path).unwrap();
        fs::remove_file(&path).unwrap();
        file
    }

    #[test]
    fn a_bundle_survives_encoding() {
        let bundle = sample();
        assert_eq!(Bundle::decode(&bundle.encode()).unwrap(), bundle);
        assert_eq!(bundle.entry(), "app/main.walrus");
        assert_eq!(
            bundle.resolve("app/main.walrus", "lib"),
            Some("app/lib.walrus")
        );
        assert_eq!(bundle.resolve("app/lib.walrus", "lib"), None);
        assert_eq!(bundle.source("app/lib.walrus"), Some("let x = \"é\";\n"));
    }

    #[test]
    fn a_damaged_bundle_is_an_error() {
        let encoded = sample().encode();
        assert!(Bundle::decode(&encoded[..encoded.len() - 3]).is_err());
        let mut other_format = encoded.clone();
        other_format[0] = 9;
        assert!(Bundle::decode(&other_format).is_err());
    }

    #[test]
    fn an_appended_bundle_is_found() {
        let payload = sample().encode();
        let image = append(b"runtime".repeat(5), &payload);
        assert_eq!(image.len() % 16, 0);
        let (offset, len) = locate(&mut temp_file("plain", &image)).unwrap().unwrap();
        let found = &image[offset as usize..(offset + len) as usize];
        assert_eq!(Bundle::decode(found).unwrap(), sample());

        assert_eq!(
            locate(&mut temp_file("none", b"just a runtime")).unwrap(),
            None
        );
    }

    #[test]
    fn a_bundle_before_a_mach_o_signature_is_found() {
        let runtime = macho::tests::executable((0x4000, 0x100), None);
        let mut image = append(runtime, &sample().encode());
        let len = image.len() as u64;
        macho::extend_linkedit(&mut image, len).unwrap();

        // What signing does: a signature after the bundle, after padding,
        // recorded in a load command that the runtime's header had room for.
        let signature = (image.len() + 32) as u32;
        let signed = macho::tests::executable(
            (0x4000, u64::from(signature) + 64 - 0x4000),
            Some((signature, 64)),
        );
        let commands_len = 32 + macho::read_u32(&signed, 20) as usize;
        image[..commands_len].copy_from_slice(&signed[..commands_len]);
        image.resize(signature as usize, 0);
        image.extend([0xCD; 64]);

        let (offset, len) = locate(&mut temp_file("macho", &image)).unwrap().unwrap();
        let found = &image[offset as usize..(offset + len) as usize];
        assert_eq!(Bundle::decode(found).unwrap(), sample());
    }

    #[test]
    fn files_are_named_from_the_directory_holding_them_all() {
        let paths = [
            Path::new("/work/app/main.walrus"),
            Path::new("/work/app/lib/a.walrus"),
            Path::new("/work/shared/b.walrus"),
        ];
        assert_eq!(common_directory(paths.into_iter()), Path::new("/work"));
        assert_eq!(
            common_directory([Path::new("/work/app/main.walrus")].into_iter()),
            Path::new("/work/app")
        );
    }
}
