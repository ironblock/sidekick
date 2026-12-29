//! Finding and loading `libonnxruntime`, once per process (D40).

use std::path::Path;

/// The loaded ONNX Runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeInfo {
    /// The version the library reports.
    pub version: String,
    /// Where it was loaded from.
    pub library: std::path::PathBuf,
    /// Who named it.
    pub source: RuntimeSource,
    /// Set when the loaded version isn't [`PINNED_VERSION`](crate::PINNED_VERSION)'s minor.
    pub warning: Option<String>,
}

/// Who named the runtime library, in the order sidekick looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeSource {
    /// The daemon config's `onnx_runtime`.
    Config,
    /// The `ORT_DYLIB_PATH` environment variable.
    Env,
    /// Beside the executable, where release archives put it.
    BesideExecutable,
    /// Homebrew's `onnxruntime` formula, at Homebrew's default prefix.
    Homebrew,
}

impl RuntimeSource {
    /// As `/health` reports it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Config => "config",
            Self::Env => "ORT_DYLIB_PATH",
            Self::BesideExecutable => "beside sidekickd",
            Self::Homebrew => "Homebrew",
        }
    }
}

static RUNTIME: std::sync::OnceLock<Result<RuntimeInfo, String>> = std::sync::OnceLock::new();

/// Load ONNX Runtime, once per process: from `configured` (the daemon
/// config's `onnx_runtime`), else `ORT_DYLIB_PATH`, else beside the
/// executable, else Homebrew's `onnxruntime`. The first of these that is
/// there is the one used: if it doesn't load, that's the error, and nothing
/// after it is tried. There's no search of system library paths. Later
/// calls return the first call's result, whatever they pass.
pub fn load_runtime(configured: Option<&Path>) -> Result<RuntimeInfo, String> {
    RUNTIME.get_or_init(|| load(configured)).clone()
}

/// What [`load_runtime`] gave, or `None` if this process never loaded it
/// (no `onnx` model).
pub fn runtime_state() -> Option<Result<RuntimeInfo, String>> {
    RUNTIME.get().cloned()
}

#[cfg(not(feature = "runtime"))]
fn load(_: Option<&Path>) -> Result<RuntimeInfo, String> {
    Err("this build has no ONNX Runtime support (built without the `onnx` feature)".into())
}

#[cfg(feature = "runtime")]
use loader::load;

#[cfg(feature = "runtime")]
mod loader {
    use super::{RuntimeInfo, RuntimeSource};
    use crate::PINNED_VERSION;
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    /// The runtime library's file name on this platform.
    #[cfg(target_os = "macos")]
    const LIBRARY: &str = "libonnxruntime.dylib";
    #[cfg(not(target_os = "macos"))]
    const LIBRARY: &str = "libonnxruntime.so";

    /// Where Homebrew's `onnxruntime` formula keeps its library, on the
    /// platforms it has bottles for (Intel Macs have none). `opt` is the
    /// formula's stable link to the installed version. These are Homebrew's
    /// default prefixes, which its bottles are built for: an install under
    /// another one is named with `onnx_runtime`. `HOMEBREW_PREFIX` isn't
    /// read, so a daemon finds the same library from a shell, where
    /// `brew shellenv` sets it, as under launchd, which passes none of it.
    const HOMEBREW: Option<&str> = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Some("/opt/homebrew/opt/onnxruntime/lib")
    } else if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )) {
        Some("/home/linuxbrew/.linuxbrew/opt/onnxruntime/lib")
    } else {
        None
    };

    /// Which library to load, and who named it: `configured`, else `env`
    /// (`ORT_DYLIB_PATH`), else the one beside `exe`, else the one in
    /// `homebrew`. A named path is taken as it is, for loading it to say
    /// what is wrong with it. So is whatever is beside `exe` under the
    /// library's name, a dangling link included. Homebrew's is taken only
    /// if the file is there.
    fn find(
        configured: Option<&Path>,
        env: Option<OsString>,
        exe: std::io::Result<PathBuf>,
        homebrew: Option<&Path>,
    ) -> Result<(PathBuf, RuntimeSource), String> {
        if let Some(p) = configured {
            return Ok((p.to_path_buf(), RuntimeSource::Config));
        }
        if let Some(p) = env {
            return Ok((PathBuf::from(p), RuntimeSource::Env));
        }
        let exe = exe.map_err(|e| format!("can't find the executable: {e}"))?;
        // macOS gives the path the executable was started by, so a symlink
        // to it is followed too: the copy beside the real file comes before
        // Homebrew's.
        let real = exe.canonicalize().ok();
        for exe in std::iter::once(&exe).chain(&real) {
            let beside = exe.with_file_name(LIBRARY);
            // Not `is_file`, which would take a dangling link for no copy.
            if beside.symlink_metadata().is_ok() {
                return Ok((beside, RuntimeSource::BesideExecutable));
            }
        }
        if let Some(library) = homebrew.map(|dir| dir.join(LIBRARY)).filter(|l| l.is_file()) {
            return Ok((library, RuntimeSource::Homebrew));
        }
        // The executable's name, not its path: /health reports this.
        let name = exe.file_name().map_or("the executable".into(), |n| n.to_string_lossy().into_owned());
        let fix = match homebrew {
            Some(_) if cfg!(target_os = "linux") => {
                "there, name one, or run `brew install onnxruntime` (its Linux builds need glibc 2.38 or later)"
            }
            Some(_) => "there, name one, or run `brew install onnxruntime`",
            None => "there, or name it",
        };
        Err(format!(
            "ONNX Runtime ({LIBRARY}) isn't beside {name}, and neither `onnx_runtime` in the config nor \
             ORT_DYLIB_PATH names one; install ONNX Runtime {PINNED_VERSION} {fix}"
        ))
    }

    /// [`load_from`] with this process's environment and executable, and
    /// this platform's Homebrew.
    pub(super) fn load(configured: Option<&Path>) -> Result<RuntimeInfo, String> {
        load_from(configured, std::env::var_os("ORT_DYLIB_PATH"), std::env::current_exe(), HOMEBREW.map(Path::new))
    }

    /// Find the library ([`find`]) and load it: what loaded, or why nothing
    /// did. If the one found doesn't load, no other is tried.
    fn load_from(
        configured: Option<&Path>,
        env: Option<OsString>,
        exe: std::io::Result<PathBuf>,
        homebrew: Option<&Path>,
    ) -> Result<RuntimeInfo, String> {
        let (library, source) = find(configured, env, exe, homebrew)?;
        // Before ONNX Runtime first reads XCR0 on this thread.
        crate::avx512::enable_on_this_thread();
        let version = library_version(&library)?;
        // ort turns ONNX Runtime's telemetry on unless told otherwise, and
        // Microsoft's builds from 1.29 on carry an uploader for it (D40):
        // a local daemon sends nothing, whichever runtime it is pointed at.
        let committed = ort::init_from(&library)
            .map_err(|e| format!("can't load ONNX Runtime: {e}"))?
            .with_name("sidekick")
            .with_telemetry(false)
            .commit();
        // False only if something set up ort's environment before this
        // once-per-process load, which nothing in sidekick does.
        debug_assert!(committed, "ort's environment was set up before load_runtime");
        if !committed {
            tracing::warn!(
                "ONNX Runtime's environment was already set up, so sidekick's settings (telemetry off) may not apply"
            );
        }
        let pinned_minor = PINNED_VERSION.rsplit_once('.').map_or(PINNED_VERSION, |(m, _)| m);
        let warning = (!version.starts_with(&format!("{pinned_minor}.")))
            .then(|| format!("ONNX Runtime {version} loaded; sidekick is tested with {PINNED_VERSION}"));
        if let Some(w) = &warning {
            tracing::warn!("{w}");
        }
        tracing::info!(version = %version, library = %library.display(), source = source.name(), "ONNX Runtime loaded");
        Ok(RuntimeInfo { version, library, source, warning })
    }

    /// The version string the library reports, read before ort loads it, so
    /// a library that isn't ONNX Runtime fails with a reason, not a panic.
    fn library_version(path: &Path) -> Result<String, String> {
        type ApiBase = unsafe extern "C" fn() -> *const ort::sys::OrtApiBase;
        // SAFETY: loading a library runs its initializers; the path is
        // the operator's choice of ONNX Runtime, the bundled copy or
        // Homebrew's.
        let lib = unsafe { libloading::Library::new(path) }.map_err(|e| {
            // The loader's own reason (a glibc too old, a signature refused)
            // is long and full of paths, so it goes to the log only.
            if let Some(why) = std::error::Error::source(&e) {
                tracing::warn!("ONNX Runtime didn't load: {why}");
            }
            format!("can't load ONNX Runtime from {}: {e}", path.display())
        })?;
        // SAFETY: OrtGetApiBase has this signature in every ONNX Runtime.
        let get: libloading::Symbol<ApiBase> = unsafe { lib.get(b"OrtGetApiBase") }
            .map_err(|_| format!("{} isn't ONNX Runtime (no OrtGetApiBase)", path.display()))?;
        // SAFETY: the API base and its version string are static in the library.
        let version = unsafe {
            let base = get();
            if base.is_null() {
                return Err(format!("{}: OrtGetApiBase returned nothing", path.display()));
            }
            std::ffi::CStr::from_ptr(((*base).GetVersionString)()).to_string_lossy().into_owned()
        };
        // ort keeps its own handle; this one closes when it drops.
        Ok(version)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Directories standing in for the executable's and Homebrew's.
        /// Their libraries are empty files, which don't load.
        struct Dirs(PathBuf);

        impl Dirs {
            fn new(tag: &str) -> Self {
                let root = std::env::temp_dir().join(format!("sk-find-runtime-{tag}-{}", std::process::id()));
                for dir in ["bin", "brew"] {
                    std::fs::create_dir_all(root.join(dir)).unwrap();
                }
                Self(root)
            }

            fn exe(&self) -> PathBuf {
                self.0.join("bin/sidekickd")
            }

            fn add(&self, dir: &str) -> PathBuf {
                let library = self.0.join(dir).join(LIBRARY);
                std::fs::write(&library, "").unwrap();
                library
            }

            fn find(&self, configured: Option<&str>, env: Option<&str>) -> Result<(PathBuf, RuntimeSource), String> {
                find(configured.map(Path::new), env.map(Into::into), Ok(self.exe()), Some(&self.0.join("brew")))
            }
        }

        impl Drop for Dirs {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        #[test]
        fn the_config_then_the_environment_then_beside_then_homebrew() {
            let dirs = Dirs::new("order");
            let brew = dirs.add("brew");
            assert_eq!(dirs.find(None, None), Ok((brew, RuntimeSource::Homebrew)));
            let beside = dirs.add("bin");
            assert_eq!(dirs.find(None, None), Ok((beside, RuntimeSource::BesideExecutable)));
            assert_eq!(dirs.find(None, Some("/env")), Ok(("/env".into(), RuntimeSource::Env)));
            assert_eq!(dirs.find(Some("/config"), Some("/env")), Ok(("/config".into(), RuntimeSource::Config)));
        }

        /// A named library that isn't there is still the answer, so loading
        /// it fails; it never falls through to a copy that works.
        #[test]
        fn a_named_library_is_never_passed_over() {
            let dirs = Dirs::new("named");
            dirs.add("bin");
            dirs.add("brew");
            let missing = dirs.0.join("missing").join(LIBRARY);
            let name = missing.to_str();
            assert_eq!(dirs.find(name, None), Ok((missing.clone(), RuntimeSource::Config)));
            assert_eq!(dirs.find(None, name), Ok((missing.clone(), RuntimeSource::Env)));
            assert!(library_version(&missing).unwrap_err().contains("can't load ONNX Runtime from"));
            // It doesn't need the executable's path either.
            let unknown = Err(std::io::Error::other("no /proc"));
            assert_eq!(find(Some(&missing), None, unknown, None), Ok((missing, RuntimeSource::Config)));
        }

        #[cfg(unix)]
        #[test]
        fn the_copy_beside_a_symlinked_executable_comes_before_homebrews() {
            let dirs = Dirs::new("symlink");
            dirs.add("brew");
            dirs.add("bin");
            std::fs::write(dirs.exe(), "").unwrap();
            let link = dirs.0.join("sidekickd");
            std::os::unix::fs::symlink(dirs.exe(), &link).unwrap();
            let (library, source) = find(None, None, Ok(link), Some(&dirs.0.join("brew"))).unwrap();
            assert_eq!(source, RuntimeSource::BesideExecutable);
            assert_eq!(library, dirs.exe().canonicalize().unwrap().with_file_name(LIBRARY));
        }

        /// A link beside the executable whose target is gone is still the
        /// bundled copy, so loading it reports the problem.
        #[cfg(unix)]
        #[test]
        fn a_dangling_link_beside_the_executable_comes_before_homebrews() {
            let dirs = Dirs::new("dangling");
            dirs.add("brew");
            let beside = dirs.0.join("bin").join(LIBRARY);
            std::os::unix::fs::symlink(dirs.0.join("gone"), &beside).unwrap();
            assert_eq!(dirs.find(None, None), Ok((beside.clone(), RuntimeSource::BesideExecutable)));
            // Beside the real executable too, when a link to it is run.
            std::fs::write(dirs.exe(), "").unwrap();
            let link = dirs.0.join("sidekickd");
            std::os::unix::fs::symlink(dirs.exe(), &link).unwrap();
            let homebrew = dirs.0.join("brew");
            let (_, source) = find(None, None, Ok(link.clone()), Some(&homebrew)).unwrap();
            assert_eq!(source, RuntimeSource::BesideExecutable);
            let error = load_from(None, None, Ok(link), Some(&homebrew)).unwrap_err();
            assert!(error.contains("can't load ONNX Runtime from") && !error.contains("brew"), "{error}");
        }

        /// A library that is found and doesn't load is the error, though
        /// Homebrew's would load. With ORT_DYLIB_PATH set, as in CI,
        /// Homebrew's is a real ONNX Runtime, so a retry would succeed;
        /// without it, only a retry that reports its own error is caught.
        #[cfg(unix)]
        #[test]
        fn a_library_that_does_not_load_is_not_replaced_by_homebrews() {
            let dirs = Dirs::new("no-retry");
            let homebrew = dirs.0.join("brew");
            if let Some(real) = std::env::var_os("ORT_DYLIB_PATH") {
                let library = homebrew.join(LIBRARY);
                std::os::unix::fs::symlink(Path::new(&real).canonicalize().unwrap(), &library).unwrap();
                library_version(&library).expect("Homebrew's stand-in loads");
            } else {
                let required = std::env::var("SIDEKICK_REQUIRE_ONNX").as_deref() == Ok("1");
                assert!(!required, "SIDEKICK_REQUIRE_ONNX=1 but ORT_DYLIB_PATH isn't set");
                dirs.add("brew");
            }
            let junk = dirs.0.join("junk");
            std::fs::write(&junk, "junk").unwrap();
            let refused = |configured: Option<&Path>, env: Option<&Path>, chosen: &Path| {
                let env = env.map(|p| p.as_os_str().to_owned());
                let error = load_from(configured, env, Ok(dirs.exe()), Some(&homebrew)).unwrap_err();
                assert!(error.contains(&format!("can't load ONNX Runtime from {}", chosen.display())), "{error}");
            };
            refused(Some(&junk), None, &junk);
            refused(None, Some(&junk), &junk);
            let beside = dirs.add("bin");
            std::fs::write(&beside, "junk").unwrap();
            refused(None, None, &beside);
        }

        #[test]
        fn the_error_suggests_homebrew_only_where_it_has_the_library() {
            let dirs = Dirs::new("missing");
            let with = dirs.find(None, None).unwrap_err();
            assert!(with.contains("`brew install onnxruntime`"), "{with}");
            assert!(with.contains("isn't beside sidekickd") && !with.contains(dirs.0.to_str().unwrap()), "{with}");
            let without = find(None, None, Ok(dirs.exe()), None).unwrap_err();
            assert!(!without.contains("brew") && without.contains(PINNED_VERSION), "{without}");
        }

        #[test]
        fn homebrew_is_searched_only_where_it_has_bottles() {
            let bottles = cfg!(all(target_os = "macos", target_arch = "aarch64"))
                || cfg!(all(target_os = "linux", target_env = "gnu"));
            assert!(bottles || HOMEBREW.is_none());
            assert_eq!(HOMEBREW.is_some(), bottles && cfg!(any(target_arch = "x86_64", target_arch = "aarch64")));
            // `opt` follows upgrades; a versioned Cellar path wouldn't.
            assert!(HOMEBREW.is_none_or(|dir| dir.ends_with("/opt/onnxruntime/lib")));
        }
    }
}
