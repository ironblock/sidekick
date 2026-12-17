//! `sidekickd fetch`: download a published build from Hugging Face, verify
//! it, and install it in the models directory (#137, D51).
//!
//! 1. Files come into the Hugging Face cache: through the user's own `hf`
//!    CLI when it is installed (Xet, its token and configuration), else
//!    through sidekickd's anonymous downloader, which writes the same
//!    layout (`hfcache`), so each sees the other's downloads as cached.
//! 2. Every variant's manifest comes first, with the repository's terms
//!    (TERMS.md, a tier-2b model's), which must be accepted before anything
//!    else downloads. The chosen variant's buckets become `--include`
//!    patterns (`plan`), and the rest of that build follows.
//! 3. Every file is checked against the Hub's metadata and against
//!    sidekick's checksum ledger, built into sidekickd (`verify`).
//! 4. The model directory is a real directory of hard links to the cached
//!    files, but for the small text files a user may edit, which are
//!    copies, with the manifest for exactly the buckets fetched
//!    (`install`). A re-fetch replaces it only while nothing in it changed
//!    since, or with `--force`.
//!
//! The repositories are docs/PUBLISHING.md's: `sidekickd/<model id>-coreml`
//! and `-onnx`, one directory per variant holding the install tree as is.

mod hfcache;
mod hub;
mod install;
mod pattern;
mod plan;
mod source;
mod verify;

use anyhow::{bail, Context};
use clap::ValueEnum;
use sidekick_core::ScanOptions;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// `sidekickd fetch` options.
#[derive(clap::Args, Debug, Clone)]
pub struct FetchArgs {
    /// The model id, as docs/MODELS.md lists it (bge-small-en-v1.5)
    pub model: String,
    /// The backend whose build to fetch: each backend's builds are their own
    /// repository
    #[arg(long, value_enum, default_value_t = Backend::default_for_platform())]
    pub backend: Backend,
    /// The variant to fetch (`fp16`, `fp16-max2048`): its directory in the
    /// repository. Default: the one most recently published, or the only one
    #[arg(long)]
    pub variant: Option<String>,
    /// Only these sequence-length buckets of a Core ML build, comma-separated
    /// (default: all of them). The model is then served up to the longest
    #[arg(long, value_delimiter = ',')]
    pub buckets: Vec<usize>,
    /// Accept the model's terms (its repository's TERMS.md), naming the
    /// model; fetch shows them and stops without it
    #[arg(long, value_name = "MODEL")]
    pub accept_terms: Option<String>,
    /// The Hugging Face repository (`<owner>/<name>`). Default: where sidekick's
    /// checksum ledger records the build as published
    #[arg(long)]
    pub repo: Option<String>,
    /// The branch, tag or commit to fetch. Default: the published revision
    /// the ledger records, else `main`
    #[arg(long)]
    pub revision: Option<String>,
    /// Download with sidekickd's own downloader even when `hf` is installed
    #[arg(long)]
    pub no_hf: bool,
    /// Verify against this checksum ledger file instead of the one built
    /// into sidekickd
    #[arg(long, value_name = "FILE")]
    pub ledger: Option<PathBuf>,
    /// Replace a model directory that `sidekickd fetch` didn't install, or
    /// one whose files were edited or added to since it did
    #[arg(long)]
    pub force: bool,
    /// Don't load a Core ML build's buckets once installed. By default fetch
    /// loads each one, so that Core ML compiles it now rather than on the
    /// first request that needs it (D52)
    #[arg(long)]
    pub no_warm: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    Coreml,
    Onnx,
}

impl Backend {
    fn default_for_platform() -> Self {
        if cfg!(target_os = "macos") {
            Backend::Coreml
        } else {
            Backend::Onnx
        }
    }

    fn name(self) -> &'static str {
        match self {
            Backend::Coreml => "coreml",
            Backend::Onnx => "onnx",
        }
    }
}

/// A repository's terms, which a tier-2b model ships (docs/PUBLISHING.md).
const TERMS: &str = "TERMS.md";

/// A Hub repo id: `<owner>/<name>`, of the characters the Hub allows.
fn check_repo_id(repo: &str) -> anyhow::Result<()> {
    let part_ok = |p: &str| {
        !p.is_empty() && p != "." && p != ".." && p.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    };
    let parts: Vec<&str> = repo.split('/').collect();
    anyhow::ensure!(parts.len() == 2 && parts.iter().all(|p| part_ok(p)), "`{repo}` isn't a Hugging Face repository id (`<owner>/<name>`)");
    Ok(())
}

/// What a fetch of a gated repository needs from the user, which fetch
/// can't do for them.
fn gated_hint(repo_id: &str, model: &str) -> String {
    format!(
        "If the repository is gated (a model whose terms must be accepted), sign in at {}, read and accept its \
         terms there, sign the `hf` CLI in with the same account (`hf auth login`), and fetch again with \
         --accept-terms {model}",
        hub::repo_page(repo_id)
    )
}

/// What a refusal before the ledger's build downloads says was downloaded.
const NOTHING_DOWNLOADED: &str = "Nothing was downloaded";
/// What a refusal after the manifests says was downloaded.
const MANIFESTS_DOWNLOADED: &str = "Only the repository's manifests and terms were downloaded";

/// Refuse an open chat model this daemon would skip here whatever its
/// files hold ([`crate::open_models::host_problem`], the condition the
/// daemon applies): on an Intel Mac, a download of gigabytes it won't serve.
fn check_chat_host(model: &str, scan: &ScanOptions, downloaded: &str) -> anyhow::Result<()> {
    match crate::open_models::host_problem(model, scan) {
        None => Ok(()),
        Some(p) => bail!(
            "refusing to fetch `{model}`, an open chat model: sidekickd won't serve it here, because {}. {}. \
             {downloaded}",
            p.reason,
            p.remedy
        ),
    }
}

/// Before any network, what the checksum ledger says about the build fetch
/// would pick: the variant asked for, else the one last published (when
/// fetching from its repository). An open chat model this daemon won't
/// serve here is refused, whatever `--backend` asks for: asked for on a
/// backend it has no build on (`--backend onnx`, Linux's default), it is
/// refused for the same reason, or else pointed at the backend it is
/// published for. Where the ledger can't say (`--repo`, a build it
/// doesn't record), the manifest decides once it is fetched.
fn check_ledger_build(
    args: &FetchArgs,
    all: &[verify::LedgerBuild],
    ledger: &[verify::LedgerBuild],
    asked_variant: Option<&str>,
    published: Option<(&verify::LedgerBuild, &verify::Published)>,
    scan: &ScanOptions,
) -> anyhow::Result<()> {
    if ledger.is_empty() {
        if args.repo.is_some() || all.is_empty() || !all.iter().all(verify::LedgerBuild::is_chat) {
            return Ok(());
        }
        check_chat_host(&args.model, scan, NOTHING_DOWNLOADED)?;
        let mut backends: Vec<&str> = all.iter().map(|b| b.backend.as_str()).collect();
        backends.sort_unstable();
        backends.dedup();
        let published_as = backends.join(" or ");
        let asked = args.backend.name();
        bail!(
            "`{}` is an open chat model, published only as {} {published_as} build, not {} {asked} one: fetch it with \
             --backend {}. {NOTHING_DOWNLOADED}",
            args.model,
            article(&published_as),
            article(asked),
            backends[0]
        );
    }
    let picked: Vec<&verify::LedgerBuild> = match (asked_variant, published) {
        (Some(v), _) => ledger.iter().filter(|b| b.variant == v).collect(),
        (None, Some((b, p))) if args.repo.as_deref().is_none_or(|r| r == p.repo) => vec![b],
        _ => vec![],
    };
    // Nothing picked (a variant the ledger doesn't record, or only
    // unpublished builds): a model whose every build is a chat build is one
    // whatever is fetched.
    let chat = if picked.is_empty() { all.iter().all(verify::LedgerBuild::is_chat) } else { picked.iter().all(|b| b.is_chat()) };
    if chat {
        check_chat_host(&args.model, scan, NOTHING_DOWNLOADED)?;
    }
    Ok(())
}

/// The indefinite article for `word`, by its first letter.
fn article(word: &str) -> &'static str {
    if word.starts_with(['a', 'e', 'i', 'o', 'u']) {
        "an"
    } else {
        "a"
    }
}

/// Run `sidekickd fetch` as a daemon with the default config would scan
/// the models directory: this machine's Neural Engine and build are
/// checked, but no config's `compute_units`. Returns the installed
/// model's id when sidekickd would serve it as installed. The daemon
/// itself calls [`run_scanned`] with its config's scan options.
pub fn run(args: &FetchArgs, models_dir: &Path) -> anyhow::Result<Option<String>> {
    run_scanned(args, models_dir, &crate::scan_options(&crate::config::Config::default()))
}

/// Run `sidekickd fetch`. `scan` is how the daemon will scan the models
/// directory ([`crate::scan_options`]): an open chat model it would skip
/// on this machine is refused before its build downloads. Returns the
/// installed model's id when sidekickd would serve it as installed.
pub fn run_scanned(args: &FetchArgs, models_dir: &Path, scan: &ScanOptions) -> anyhow::Result<Option<String>> {
    run_with(args, models_dir, scan, || choose_source(args.no_hf))
}

/// [`run_scanned`], downloading through the source `source` gives once fetch
/// needs the network (a test's: a prepared cache, offline).
fn run_with(
    args: &FetchArgs,
    models_dir: &Path,
    scan: &ScanOptions,
    source: impl FnOnce() -> anyhow::Result<source::Source>,
) -> anyhow::Result<Option<String>> {
    let backend = args.backend.name();
    let ledger_source = match &args.ledger {
        Some(path) => verify::LedgerSource::File(path.clone()),
        None => verify::LedgerSource::BuiltIn,
    };
    let asked_variant = args.variant.as_deref().filter(|v| !v.is_empty());
    if let Some(v) = asked_variant {
        anyhow::ensure!(hfcache::check_repo_path(v).is_ok() && !v.contains('/'), "`{v}` isn't a variant directory name");
    }
    let all = verify::model_builds(&ledger_source, &args.model)?;
    let ledger: Vec<verify::LedgerBuild> = all.iter().filter(|b| b.backend == backend).cloned().collect();
    let published = verify::latest_published(&ledger, asked_variant);
    check_ledger_build(args, &all, &ledger, asked_variant, published, scan)?;
    let repo_id = match (&args.repo, published) {
        (Some(repo), _) => repo.clone(),
        (None, Some((_, p))) => p.repo.clone(),
        (None, None) => bail!(
            "sidekick's checksum ledger records no published {backend} build of `{}`{}; name a repository with --repo",
            args.model,
            asked_variant.map(|v| format!(" ({v})")).unwrap_or_default()
        ),
    };
    check_repo_id(&repo_id)?;
    let revision = args
        .revision
        .clone()
        .or_else(|| published.filter(|(_, p)| p.repo == repo_id).map(|(_, p)| p.revision.clone()))
        .unwrap_or_else(|| "main".into());
    hfcache::check_repo_path(&revision).map_err(|_| anyhow::anyhow!("`{revision}` isn't a revision"))?;

    let source = source()?;
    let mut verified = HashMap::new();
    eprintln!("fetching {repo_id}@{revision} via {}", source.name());

    // Every variant's manifest, and the terms: small, and they decide the rest.
    let first: Vec<String> =
        plan::manifest_patterns("").into_iter().chain(plan::manifest_patterns("*/")).chain([TERMS.to_string()]).collect();
    let snapshot = source
        .fetch(&repo_id, &revision, &first, &[], &mut verified)
        .map_err(|e| anyhow::anyhow!("{e}\n{}", gated_hint(&repo_id, &args.model)))?;
    let found = snapshot.files(&first, &[])?;
    let manifests: Vec<&source::SnapFile> = found.iter().filter(|f| f.path != TERMS).collect();
    let preferred = published.filter(|(_, p)| p.repo == repo_id).map(|(b, _)| b.variant.as_str());
    let variant = choose_variant(&manifests, asked_variant, preferred, &repo_id, &revision)?;
    let root = variant.as_ref().map(|v| format!("{v}/")).unwrap_or_default();
    eprintln!("variant {}", variant.as_deref().unwrap_or("(the repository's root)"));

    let in_root: Vec<&&source::SnapFile> =
        manifests.iter().filter(|f| f.path.strip_prefix(&root).is_some_and(|rest| !rest.contains('/'))).collect();
    let manifest_file = match in_root.as_slice() {
        [one] => **one,
        _ => bail!("{repo_id}@{revision} has more than one manifest in `{root}`; fetch can't tell which to serve"),
    };
    let kind = plan::Kind::of(&manifest_file.path).expect("only manifests were fetched");
    check_file(manifest_file, &mut verified, models_dir)?;
    let original = std::fs::read_to_string(&manifest_file.blob).context("reading the manifest")?;
    let build = plan::Build::parse(kind, &original)?;
    // A build the ledger doesn't record (`--repo`) is known by its manifest,
    // which comes with the other variants' (small) before the rest of it,
    // and before the terms are asked for: they'd be accepted for nothing.
    if build.kind == plan::Kind::Chat {
        check_chat_host(&build.id, scan, MANIFESTS_DOWNLOADED)?;
    }

    let accepted_terms = match found.iter().find(|f| f.path == TERMS) {
        None => None,
        Some(terms) => {
            let digest = check_file(terms, &mut verified, models_dir)?;
            if args.accept_terms.as_deref() != Some(args.model.as_str()) {
                let text = std::fs::read_to_string(&terms.blob).context("reading TERMS.md")?;
                eprintln!("\n{}\n", text.trim_end());
                bail!(
                    "{repo_id} publishes the terms above for `{model}`. To accept them, fetch again with \
                     --accept-terms {model}; fetch records that you did, with the terms' sha256",
                    model = args.model
                );
            }
            Some(digest.sha256)
        }
    };

    anyhow::ensure!(
        build.backend == backend || build.backend == "static",
        "{repo_id} holds a {} build, and --backend is {backend}",
        build.backend
    );
    let chosen = build.choose(&args.buckets)?;
    let include = build.includes(&root, &chosen);
    // Before the build downloads: an install the user changed is refused.
    let legacy = install::read_record(&models_dir.join(&build.id))
        .map(|record| legacy_manifests(&record, &all, &snapshot.repo.root))
        .unwrap_or_default();
    install::check_target(models_dir, &build.id, args.force, &legacy)?;

    // The rest of the build.
    let snapshot = source
        .fetch(&repo_id, &revision, &include, &[], &mut verified)
        .map_err(|e| anyhow::anyhow!("{e}\n{}", gated_hint(&repo_id, &args.model)))?;
    let files = snapshot.files(&include, &[])?;
    let mut placed = Vec::new();
    for f in &files {
        let digest = check_file(f, &mut verified, models_dir)?;
        let path = f.path.strip_prefix(&root).unwrap_or(&f.path).to_string();
        placed.push(install::Placed { path, source: f.blob.clone(), sha256: digest.sha256, size: digest.size });
    }
    for name in std::iter::once(kind.file().to_string()).chain(required_files(&build, &chosen)) {
        anyhow::ensure!(
            placed.iter().any(|p| p.path == name || p.path.starts_with(&format!("{name}/"))),
            "{repo_id}@{revision} has no `{root}{name}`"
        );
    }
    let ledger_build = match_ledger(&ledger, variant.as_deref(), &placed, &include, &root)?;
    let served_manifest = build.served_manifest(&original, &chosen)?;
    // The served manifest is written fresh; the published one stays in the cache.
    placed.retain(|p| p.path != kind.file());

    let mut provenance = install::Provenance {
        repo: repo_id.clone(),
        revision: revision.clone(),
        commit: snapshot.commit.clone(),
        variant: variant.clone(),
        buckets: chosen.clone(),
        downloaded_by: source.name().into(),
        ledger_build: ledger_build.clone(),
        accepted_terms_sha256: accepted_terms,
        files: Vec::new(),
    };
    let done =
        install::install(models_dir, &build.id, &placed, (kind.file(), &served_manifest), &mut provenance, args.force, &legacy)?;

    println!(
        "installed {} ({} build{}) at {}",
        build.id,
        build.backend,
        if chosen.is_empty() { String::new() } else { format!(", buckets {chosen:?}") },
        done.dir.display()
    );
    println!(
        "  from {repo_id}@{} ({} files, {} hard-linked to {}{}{})",
        &snapshot.commit[..12],
        placed.len(),
        source::human_bytes(done.linked_bytes),
        snapshot.repo.dir.display(),
        if done.copied_bytes > 0 { format!(", {} copied", source::human_bytes(done.copied_bytes)) } else { String::new() },
        match done.text_copies {
            (0, _) => String::new(),
            (n, bytes) => format!(", {n} text file{} copied ({})", if n == 1 { "" } else { "s" }, source::human_bytes(bytes)),
        }
    );
    match &ledger_build {
        Some(id) => println!("  verified against sidekick's checksum ledger: build {id}"),
        None => println!("  verified against the Hub's hashes only: sidekick's checksum ledger has no build of it"),
    }
    match &done.skipped {
        Some(reason) => println!("  warning: sidekickd won't serve it as installed: {reason}"),
        None => println!("  sidekickd serves it from its next start"),
    }
    Ok(done.skipped.is_none().then(|| build.id.clone()))
}

/// The variant to fetch, from the directories that hold a manifest (`""`
/// for one at the repository's root): the one asked for, else the one the
/// ledger last published, else the only one.
fn choose_variant(
    manifests: &[&source::SnapFile],
    asked: Option<&str>,
    preferred: Option<&str>,
    repo_id: &str,
    revision: &str,
) -> anyhow::Result<Option<String>> {
    let mut dirs: Vec<&str> = manifests.iter().map(|f| f.path.rsplit_once('/').map_or("", |(dir, _)| dir)).collect();
    dirs.sort_unstable();
    dirs.dedup();
    let named: Vec<&str> = dirs.iter().copied().filter(|d| !d.is_empty()).collect();
    let pick = |d: &str| Ok((!d.is_empty()).then(|| d.to_string()));
    match asked {
        Some(v) if dirs.contains(&v) => pick(v),
        Some(v) => bail!("{repo_id}@{revision} has no variant `{v}`; its variants are {named:?}"),
        None => match (preferred.filter(|p| dirs.contains(p)), dirs.as_slice()) {
            (Some(p), _) => pick(p),
            (None, [one]) => pick(one),
            (None, []) => bail!("{repo_id}@{revision} has no manifest.toml, classifier.toml or chat.toml, so it isn't a sidekick build"),
            (None, _) => bail!("{repo_id}@{revision} has several variants, {named:?}: choose one with --variant"),
        },
    }
}

/// The downloader: `hf` when it is installed and recent, else sidekickd's
/// own, which needs `curl`.
fn choose_source(no_hf: bool) -> anyhow::Result<source::Source> {
    let why = if no_hf {
        "--no-hf".to_string()
    } else {
        match source::find_hf() {
            Ok(hf) => return Ok(source::Source::Hf(hf)),
            Err(why) => why,
        }
    };
    anyhow::ensure!(hub::curl_available() || hfcache::offline(), "{why}, and `curl` isn't either: install one of them to fetch models");
    let cache = hfcache::cache_dir()?;
    eprintln!("{why}: downloading anonymously into the Hugging Face cache at {}", cache.display());
    Ok(source::Source::Native { hub: hub::Hub::from_env(), cache, offline: hfcache::offline() })
}

/// The sha256s of the manifests an older fetch could have written into an
/// install whose record doesn't list its manifest (sidekickd 0.17.1 and
/// earlier wrote none): the published manifest of the ledger build the
/// record names, which a fetch of every bucket installs as is, and the
/// manifest of the record's own commit and variant, from the Hugging Face
/// cache under `cache_root`, rewritten for the record's buckets. The
/// rewrite ([`plan::Build::served_manifest`]) is the one sidekickd has
/// made since 0.16.0, so it is the manifest the older fetch wrote. With
/// that commit's snapshot gone from the cache and no ledger build, there
/// is nothing to know the manifest by.
fn legacy_manifests(record: &install::Provenance, ledger: &[verify::LedgerBuild], cache_root: &Path) -> Vec<String> {
    let mut known: Vec<String> = ledger
        .iter()
        .filter(|b| record.ledger_build.as_deref() == Some(b.id.as_str()))
        .flat_map(|b| plan::Kind::ALL.into_iter().filter_map(|k| b.file(k.file())))
        .map(|f| f.sha256.clone())
        .collect();
    // The record is a file in the models directory: its names are checked
    // before they name a path in the cache.
    let variant_ok = record.variant.as_deref().is_none_or(|v| hfcache::check_repo_path(v).is_ok() && !v.contains('/'));
    if check_repo_id(&record.repo).is_err() || !hfcache::is_commit(&record.commit) || !variant_ok {
        return known;
    }
    let repo = hfcache::RepoCache::new(cache_root, &record.repo);
    let root = record.variant.as_deref().map(|v| format!("{v}/")).unwrap_or_default();
    for kind in plan::Kind::ALL {
        let Ok(text) = std::fs::read_to_string(repo.pointer(&record.commit, &format!("{root}{}", kind.file()))) else {
            continue;
        };
        let Ok(build) = plan::Build::parse(kind, &text) else { continue };
        let buckets = if record.buckets.is_empty() { build.buckets.clone() } else { record.buckets.clone() };
        known.extend(build.served_manifest(&text, &buckets).ok().map(|m| verify::sha256_hex(m.as_bytes())));
    }
    known
}

/// Verify one file against the Hub's etag for it, hashing each blob once
/// (a weights file shared by several buckets is one blob, D49).
fn check_file(
    f: &source::SnapFile,
    verified: &mut HashMap<PathBuf, verify::FileDigest>,
    models_dir: &Path,
) -> anyhow::Result<verify::FileDigest> {
    let Some(etag) = &f.etag else {
        bail!("`{}`: the cache records no Hub hash for it, so it can't be verified; fetch again with network access", f.path)
    };
    let needs_sha1 = !verify::etag_is_sha256(etag);
    let digest = match verified.get(&f.blob) {
        Some(d) if !needs_sha1 || d.git_sha1.is_some() => d.clone(),
        _ => {
            let d = verify::hash_file(&f.blob, needs_sha1).with_context(|| format!("reading {}", f.path))?;
            verified.insert(f.blob.clone(), d.clone());
            d
        }
    };
    verify::check_etag(&f.path, etag, &digest).map_err(|e| anyhow::anyhow!("{e}. {}", changed_blob(&f.blob, models_dir)))?;
    Ok(digest)
}

/// Why a cached blob no longer matches its hash, and what to do. A blob
/// with another hard link to it is most likely an installed file edited
/// in place (an install by sidekickd 0.17.1 or earlier linked every
/// file): the edit is the cache's too. Otherwise the blob is corrupt.
fn changed_blob(blob: &Path, models_dir: &Path) -> String {
    use std::os::unix::fs::MetadataExt;
    let blob_shown = blob.display();
    let links = std::fs::metadata(blob).map(|m| m.nlink()).unwrap_or(1);
    if links <= 1 {
        return format!("The cached file {blob_shown} is corrupt: delete it and fetch again");
    }
    match install::installed_links(models_dir, blob).as_slice() {
        [] => format!(
            "The cached file {blob_shown} has {} other hard link(s): a file linked to it was probably edited in place, \
             which edits the cache's file too; otherwise the cached file is corrupt. Delete it and fetch again",
            links - 1
        ),
        installed => format!(
            "The cached file {blob_shown} is the same file as {}, which `sidekickd fetch` installed as a hard link: that \
             file was edited in place, or corrupted, and the cache's file with it. Copy it elsewhere if you want to keep \
             an edit, delete the cached file, and fetch again with --force to replace the install",
            installed.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(" and ")
        ),
    }
}

/// The ledger build the installed files are, by the ledger's builds of
/// this model, backend and variant. With none recorded, the Hub's hashes
/// are all there is; with some recorded, the files must be one of them.
fn match_ledger(
    ledger: &[verify::LedgerBuild],
    variant: Option<&str>,
    placed: &[install::Placed],
    include: &[String],
    root: &str,
) -> anyhow::Result<Option<String>> {
    let candidates: Vec<&verify::LedgerBuild> = ledger.iter().filter(|b| variant.is_none_or(|v| b.variant == v)).collect();
    let mut problems = Vec::new();
    for build in &candidates {
        match check_ledger(build, placed, include, root) {
            Ok(()) => return Ok(Some(build.id.clone())),
            Err(e) => problems.push(format!("{}: {e}", build.id)),
        }
    }
    match problems.as_slice() {
        [] => Ok(None),
        [one] => bail!("refusing to install: the files don't match sidekick's checksum ledger. {one}"),
        many => bail!(
            "refusing to install: the files match none of the {} builds sidekick's checksum ledger records for this \
             model.\n  {}",
            many.len(),
            many.join("\n  ")
        ),
    }
}

/// Every installed file must be one the build records, with its hash and
/// size, and every file the build records for the buckets fetched must be
/// installed.
fn check_ledger(build: &verify::LedgerBuild, placed: &[install::Placed], include: &[String], root: &str) -> anyhow::Result<()> {
    for p in placed {
        let Some(entry) = build.file(&p.path) else { bail!("it doesn't record `{}`", p.path) };
        if entry.sha256 != p.sha256 || entry.size != p.size {
            bail!(
                "`{}` has sha256 {} ({} bytes), and the ledger records {} ({} bytes)",
                p.path,
                p.sha256,
                p.size,
                entry.sha256,
                entry.size
            );
        }
    }
    let missing: Vec<&str> = build
        .paths()
        .filter(|path| pattern::selected(&format!("{root}{path}"), include, &[]))
        .filter(|path| !placed.iter().any(|p| p.path == *path))
        .collect();
    anyhow::ensure!(missing.is_empty(), "the repository lacks files it records: {missing:?}");
    Ok(())
}

/// The tokenizer, each chosen program and any other file the build names
/// (a chat build's host tables and template), which the build must have.
fn required_files(build: &plan::Build, chosen: &[usize]) -> Vec<String> {
    let mut names = vec![build.tokenizer.clone()];
    names.extend(build.extra.iter().cloned());
    if build.kind == plan::Kind::Chat {
        names.extend(build.chunk_programs());
    } else if build.buckets.is_empty() {
        names.push(build.artifact.clone());
    } else {
        names.extend(chosen.iter().flat_map(|&b| sidekick_core::artifact_files(&build.artifact, b, build.chunks)));
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_ids_are_checked() {
        for ok in ["hf-internal-testing/tiny-random-bert", "o/n.v1_x"] {
            assert!(check_repo_id(ok).is_ok(), "{ok}");
        }
        for bad in ["n", "o/n/x", "o/", "../n", "o/..", "o/n?x", "o n/x"] {
            assert!(check_repo_id(bad).is_err(), "{bad}");
        }
    }

    fn placed(path: &str, sha: &str, size: u64) -> install::Placed {
        install::Placed { path: path.into(), source: PathBuf::new(), sha256: sha.into(), size }
    }

    fn ledger() -> Vec<verify::LedgerBuild> {
        serde_json::from_str(
            r#"[{"id": "m/coreml/fp16/old", "model": "m", "backend": "coreml", "variant": "fp16", "files": [
                    {"sha256": "w0", "size": 7, "paths": ["model_128.mlmodelc/weights/weight.bin", "model_256.mlmodelc/weights/weight.bin"]},
                    {"sha256": "t", "size": 2, "paths": ["tokenizer.json"]}]},
                {"id": "m/coreml/fp16/new", "model": "m", "backend": "coreml", "variant": "fp16", "files": [
                    {"sha256": "w", "size": 7, "paths": ["model_128.mlmodelc/weights/weight.bin", "model_256.mlmodelc/weights/weight.bin"]},
                    {"sha256": "t", "size": 2, "paths": ["tokenizer.json"]}]}]"#,
        )
        .unwrap()
    }

    #[test]
    fn the_files_must_be_a_build_the_ledger_records() {
        let include = vec!["fp16/tokenizer.json".to_string(), "fp16/model_128.mlmodelc/*".into()];
        let good = [placed("model_128.mlmodelc/weights/weight.bin", "w", 7), placed("tokenizer.json", "t", 2)];
        // A subset of buckets matches the build it came from, whichever entry that is.
        assert_eq!(match_ledger(&ledger(), Some("fp16"), &good, &include, "fp16/").unwrap().as_deref(), Some("m/coreml/fp16/new"));
        // Nothing recorded for the variant: the Hub's hashes alone.
        assert_eq!(match_ledger(&ledger(), Some("int8"), &good, &include, "int8/").unwrap(), None);
        // A changed file is refused, naming each build it was compared with.
        let changed = [placed("model_128.mlmodelc/weights/weight.bin", "x", 7), placed("tokenizer.json", "t", 2)];
        let err = match_ledger(&ledger(), Some("fp16"), &changed, &include, "fp16/").unwrap_err().to_string();
        assert!(err.contains("none of the 2 builds") && err.contains("has sha256 x"), "{err}");
        // So is a file no build records, and a recorded file of a fetched bucket that's missing.
        let one = &ledger()[1..];
        let extra = [good[0].clone(), good[1].clone(), placed("extra.bin", "e", 1)];
        assert!(match_ledger(one, Some("fp16"), &extra, &include, "fp16/").unwrap_err().to_string().contains("doesn't record `extra.bin`"));
        let err = match_ledger(one, Some("fp16"), &good[1..], &include, "fp16/").unwrap_err().to_string();
        assert!(err.contains("lacks files it records") && err.contains("model_128.mlmodelc/weights/weight.bin"), "{err}");
    }

    #[test]
    fn an_older_records_manifest_is_known_by_the_ledger_or_by_its_snapshot() {
        // The manifest at the record's commit, c0; the repository has since
        // moved on (its manifest at c1 differs), which changes nothing here.
        let at_c0 = "id = \"m\"\nbackend = \"coreml\"\nartifact = \"model_{seq}.mlmodelc\"\ntokenizer = \"tokenizer.json\"\n\
                     dims = 4\nbuckets = [128, 256]\nmax_seq_len = 256\n";
        let at_c1 = at_c0.replace("dims = 4", "dims = 8");
        let (c0, c1, gone) = ("0".repeat(40), "1".repeat(40), "2".repeat(40));
        let cache = std::env::temp_dir().join(format!("sk-fetch-legacy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let repo = hfcache::RepoCache::new(&cache, "o/m-coreml");
        for (commit, text) in [(&c0, at_c0), (&c1, at_c1.as_str())] {
            let pointer = repo.pointer(commit, "fp16/manifest.toml");
            std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
            std::fs::write(pointer, text).unwrap();
        }
        let ledger: Vec<verify::LedgerBuild> = serde_json::from_str(
            r#"[{"id": "m/coreml/fp16/old", "model": "m", "backend": "coreml", "variant": "fp16", "files": [
                    {"sha256": "published", "size": 1, "paths": ["manifest.toml"]}]}]"#,
        )
        .unwrap();
        let record = |commit: &str, buckets: Vec<usize>, ledger_build: Option<&str>| install::Provenance {
            repo: "o/m-coreml".into(),
            revision: "main".into(),
            commit: commit.into(),
            variant: Some("fp16".into()),
            buckets,
            downloaded_by: "hf".into(),
            ledger_build: ledger_build.map(str::to_string),
            accepted_terms_sha256: None,
            files: vec![],
        };
        let known = |r: &install::Provenance| legacy_manifests(r, &ledger, &cache);
        let sha = |text: &str| verify::sha256_hex(text.as_bytes());
        let build = plan::Build::parse(plan::Kind::Embedder, at_c0).unwrap();
        let subset = build.served_manifest(at_c0, &[128]).unwrap();

        // The whole build, recorded in the ledger: its published manifest,
        // and the one at its commit as is.
        assert_eq!(known(&record(&c0, vec![128, 256], Some("m/coreml/fp16/old"))), ["published".to_string(), sha(at_c0)]);
        // A build the ledger doesn't record (--repo), after the commit moved:
        // the manifest at its own commit.
        assert_eq!(known(&record(&c0, vec![128, 256], None)), [sha(at_c0)]);
        // A subset (--buckets), after the commit moved: that manifest,
        // rewritten for its buckets.
        assert_eq!(known(&record(&c0, vec![128], None)), [sha(&subset)]);
        // The commit's snapshot gone from the cache: only the ledger's, if any.
        assert_eq!(known(&record(&gone, vec![128, 256], Some("m/coreml/fp16/old"))), ["published"]);
        assert!(known(&record(&gone, vec![128], None)).is_empty());
        // Another variant, or a record whose names don't name a path in the cache.
        assert!(known(&install::Provenance { variant: Some("int8".into()), ..record(&c0, vec![128], None) }).is_empty());
        assert!(known(&install::Provenance { variant: Some("..".into()), ..record(&c0, vec![128], None) }).is_empty());
        assert!(known(&record("../../snapshots/x", vec![128], None)).is_empty());
        assert!(known(&install::Provenance { repo: "o/../x".into(), ..record(&c0, vec![128], None) }).is_empty());
        std::fs::remove_dir_all(&cache).unwrap();
    }

    fn args(model: &str, ledger: PathBuf) -> FetchArgs {
        FetchArgs {
            model: model.into(),
            backend: Backend::Coreml,
            variant: None,
            buckets: vec![],
            accept_terms: None,
            repo: None,
            revision: None,
            no_hf: true,
            ledger: Some(ledger),
            force: false,
            no_warm: true,
        }
    }

    /// A ledger in docs/data/ledger.json's shape: a published chat build
    /// (`c`), a published encoder build (`e`), and an id with both (`x`),
    /// its encoder published last.
    fn test_ledger(dir: &Path) -> PathBuf {
        let path = dir.join("ledger.json");
        std::fs::write(
            &path,
            r#"{"schema": 1, "builds": [
                {"id": "c/coreml/palette8/aaa", "model": "c", "backend": "coreml", "variant": "palette8", "files": [
                    {"sha256": "a", "size": 1, "paths": ["chat.toml"]},
                    {"sha256": "b", "size": 1, "paths": ["decoder.0.mlmodelc/weights/weight.bin"]}],
                 "published": [{"repo": "o/c-coreml", "revision": "r1", "date": "2026-11-01", "sidekick": "0.17.0"}]},
                {"id": "e/coreml/fp16/bbb", "model": "e", "backend": "coreml", "variant": "fp16", "files": [
                    {"sha256": "c", "size": 1, "paths": ["manifest.toml"]}],
                 "published": [{"repo": "o/e-coreml", "revision": "r1", "date": "2026-11-01", "sidekick": "0.17.0"}]},
                {"id": "x/coreml/palette8/ccc", "model": "x", "backend": "coreml", "variant": "palette8", "files": [
                    {"sha256": "d", "size": 1, "paths": ["chat.toml"]}],
                 "published": [{"repo": "o/x-coreml", "revision": "r1", "date": "2026-11-01", "sidekick": "0.17.0"}]},
                {"id": "x/coreml/fp16/ddd", "model": "x", "backend": "coreml", "variant": "fp16", "files": [
                    {"sha256": "e", "size": 1, "paths": ["manifest.toml"]}],
                 "published": [{"repo": "o/x-coreml", "revision": "r2", "date": "2026-11-02", "sidekick": "0.17.0"}]},
                {"id": "u/coreml/palette8/eee", "model": "u", "backend": "coreml", "variant": "palette8", "files": [
                    {"sha256": "f", "size": 1, "paths": ["chat.toml"]}]}
            ]}"#,
        )
        .unwrap();
        path
    }

    fn scratch(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("sk-fetch-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let models = dir.join("models");
        std::fs::create_dir_all(&models).unwrap();
        let ledger = test_ledger(&dir);
        (dir, models, ledger)
    }

    fn intel() -> ScanOptions {
        ScanOptions { no_neural_engine: true, ..Default::default() }
    }

    /// Run fetch up to the network: an unusable revision stops it just
    /// after the ledger's checks. `Err` is the refusal before that.
    fn past_the_ledger_check(mut a: FetchArgs, models: &Path, scan: &ScanOptions) -> Result<(), String> {
        a.revision = Some("..".into());
        match run_scanned(&a, models, scan).unwrap_err().to_string() {
            e if e == "`..` isn't a revision" => Ok(()),
            e => Err(e),
        }
    }

    #[test]
    fn a_chat_model_is_refused_before_any_download_on_a_mac_without_a_neural_engine() {
        let (dir, models, ledger) = scratch("host");
        // The repository (o/c-coreml) doesn't exist: reaching the network would fail differently.
        let err = run_scanned(&args("c", ledger.clone()), &models, &intel()).unwrap_err().to_string();
        let problem = crate::open_models::host_problem("c", &intel()).expect("the daemon skips it here");
        assert!(err.starts_with("refusing to fetch `c`, an open chat model") && err.contains(&problem.reason), "{err}");
        assert!(err.contains(problem.remedy) && err.ends_with(NOTHING_DOWNLOADED), "{err}");
        assert_eq!(std::fs::read_dir(&models).unwrap().count(), 0, "nothing installed");
        // The condition is the daemon's: the config's override off the ANE
        // refuses a chat model on any Mac, and says to change the override.
        let mut gpu = ScanOptions::default();
        gpu.compute_units.insert("c".into(), sidekick_core::ComputeUnits::CpuAndGpu);
        let err = run_scanned(&args("c", ledger), &models, &gpu).unwrap_err().to_string();
        assert!(err.contains("Remove the model's `compute_units` from the daemon config"), "{err}");
        assert!(err.ends_with(NOTHING_DOWNLOADED), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_chat_model_is_refused_whatever_backend_is_asked_for() {
        let (dir, models, ledger) = scratch("backend");
        let mut onnx = args("c", ledger.clone());
        onnx.backend = Backend::Onnx;
        // A Mac without a Neural Engine, or Linux (whose default is onnx, and
        // whose build has no Core ML): the daemon's reason, not a pointer
        // to `--repo`.
        let err = past_the_ledger_check(onnx.clone(), &models, &intel()).unwrap_err();
        assert!(err.starts_with("refusing to fetch `c`") && err.contains("no Neural Engine"), "{err}");
        // Where the daemon would serve it, the backend it is published for.
        let err = past_the_ledger_check(onnx.clone(), &models, &ScanOptions::default()).unwrap_err();
        if sidekick_llm::SUPPORTED {
            assert!(err.contains("published only as a coreml build, not an onnx one: fetch it with --backend coreml"), "{err}");
        } else {
            assert!(err.contains(crate::open_models::UNSUPPORTED), "{err}");
        }
        assert!(err.ends_with(NOTHING_DOWNLOADED), "{err}");
        // An encoder with no onnx build gets the usual answer.
        let mut e = args("e", ledger);
        e.backend = Backend::Onnx;
        let err = past_the_ledger_check(e, &models, &intel()).unwrap_err();
        assert!(err.contains("records no published onnx build of `e`"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_check_is_of_the_build_fetch_would_pick() {
        let (dir, models, ledger) = scratch("pick");
        let with_variant = |v: Option<&str>| FetchArgs { variant: v.map(str::to_string), ..args("x", ledger.clone()) };
        // `x` has a chat build and an encoder build: only the chat build is refused on an Intel Mac.
        assert!(past_the_ledger_check(with_variant(Some("palette8")), &models, &intel()).unwrap_err().starts_with("refusing"));
        assert_eq!(past_the_ledger_check(with_variant(Some("fp16")), &models, &intel()), Ok(()));
        // Without --variant, the one last published: the encoder.
        assert_eq!(past_the_ledger_check(with_variant(None), &models, &intel()), Ok(()));
        // An encoder isn't checked: an Intel Mac serves Core ML encoders on its CPU and GPU.
        assert_eq!(past_the_ledger_check(args("e", ledger.clone()), &models, &intel()), Ok(()));
        // A chat model passes on a Mac with a Neural Engine, in a build with Core ML.
        let apple_silicon = ScanOptions::default();
        let served_here = crate::open_models::host_problem("c", &apple_silicon).is_none();
        assert_eq!(past_the_ledger_check(args("c", ledger), &models, &apple_silicon).is_ok(), served_here);
        assert_eq!(served_here, sidekick_llm::SUPPORTED);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_chat_model_is_refused_when_fetch_picks_no_recorded_build() {
        let (dir, models, ledger) = scratch("unpicked");
        let refused = |a: FetchArgs| past_the_ledger_check(a, &models, &intel()).is_err_and(|e| e.starts_with("refusing to fetch"));
        let with_variant = |model: &str, v: &str| FetchArgs { variant: Some(v.into()), ..args(model, ledger.clone()) };
        // A variant the ledger doesn't record, of a model whose every build is a chat build.
        assert!(refused(with_variant("c", "fp32")));
        // A chat model whose builds aren't published yet, fetched from a repository named with --repo.
        assert!(refused(FetchArgs { repo: Some("o/u-coreml".into()), ..args("u", ledger.clone()) }));
        // Without --repo it is refused rather than pointed to one.
        assert!(refused(args("u", ledger.clone())));
        // An id with an encoder build too isn't judged by the machine: its
        // manifest would say which it is.
        assert!(!refused(with_variant("x", "fp32")));
        let mut repo = with_variant("x", "fp32");
        repo.repo = Some("o/x-coreml".into());
        assert_eq!(past_the_ledger_check(repo, &models, &intel()), Ok(()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_article_follows_the_word() {
        assert_eq!((article("onnx"), article("coreml"), article("static")), ("an", "a", "a"));
    }

    /// Put `files` in a Hugging Face cache at `cache` as the commit `main`
    /// of `repo_id` resolves to, as sidekickd's downloader leaves them.
    fn cache_repo(cache: &Path, repo_id: &str, files: &[(&str, &str)]) {
        let repo = hfcache::RepoCache::new(cache, repo_id);
        let commit = "a".repeat(40);
        std::fs::create_dir_all(repo.dir.join("blobs")).unwrap();
        let mut tree = hfcache::Tree::new();
        for (path, text) in files {
            let staged = cache.join("staged");
            std::fs::write(&staged, text).unwrap();
            let etag = verify::hash_file(&staged, true).unwrap().git_sha1.unwrap();
            std::fs::rename(&staged, repo.blob(&etag)).unwrap();
            repo.link_pointer(&commit, path, &etag).unwrap();
            let entry = hfcache::TreeEntry { size: text.len() as u64, blob_id: etag, lfs_sha256: None, lfs_size: None, xet_hash: None };
            tree.insert(path.to_string(), entry);
        }
        repo.write_tree(&commit, &tree).unwrap();
        repo.write_ref("main", &commit).unwrap();
    }

    #[test]
    fn a_repository_the_ledger_doesnt_record_is_refused_by_its_manifest_before_its_terms() {
        let (dir, models, ledger) = scratch("repo");
        let cache = dir.join("hub");
        // A gated chat model's repository: its terms, and its manifest in a variant directory.
        cache_repo(&cache, "o/g-coreml", &[("TERMS.md", "Terms.\n"), ("palette8/chat.toml", plan::tests::CHAT)]);
        let offline = || Ok(source::Source::Native { hub: hub::Hub::from_env(), cache: cache.clone(), offline: true });
        // The ledger doesn't know `minicpm5-2b` (the manifest's id), so --repo names the repository.
        let a = FetchArgs { repo: Some("o/g-coreml".into()), ..args("minicpm5-2b", ledger) };
        let err = run_with(&a, &models, &intel(), offline).unwrap_err().to_string();
        assert!(err.starts_with("refusing to fetch `minicpm5-2b`") && err.contains("no Neural Engine"), "{err}");
        assert!(err.ends_with(MANIFESTS_DOWNLOADED), "{err}");
        // Where it would be served, fetch goes on to the terms.
        let err = run_with(&a, &models, &ScanOptions::default(), offline).unwrap_err().to_string();
        if sidekick_llm::SUPPORTED {
            assert!(err.contains("publishes the terms above") && err.contains("--accept-terms minicpm5-2b"), "{err}");
        } else {
            assert!(err.contains(crate::open_models::UNSUPPORTED), "{err}");
        }
        assert_eq!(std::fs::read_dir(&models).unwrap().count(), 0, "nothing installed");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_chat_models_are_checked_against_the_machine() {
        let dir = std::env::temp_dir().join(format!("sk-fetch-kind-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ledger = verify::LedgerSource::File(test_ledger(&dir));
        assert!(verify::builds(&ledger, "c", "coreml").unwrap().iter().all(verify::LedgerBuild::is_chat));
        assert!(!verify::builds(&ledger, "e", "coreml").unwrap().iter().any(verify::LedgerBuild::is_chat));
        assert_eq!(verify::model_builds(&ledger, "x").unwrap().len(), 2);
        // The built-in ledger's published chat model is one, on every backend.
        let built_in = verify::model_builds(&verify::LedgerSource::BuiltIn, "minicpm5-2b").unwrap();
        assert!(built_in.iter().all(verify::LedgerBuild::is_chat));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_refetch_keeps_an_edited_install_and_says_what_an_edited_blob_is() {
        use std::os::unix::fs::MetadataExt;
        let (dir, models, ledger) = scratch("edited");
        let cache = dir.join("hub");
        let manifest = "id = \"m\"\nbackend = \"coreml\"\nartifact = \"model_{seq}.mlmodelc\"\ntokenizer = \"tokenizer.json\"\n\
                        dims = 4\nbuckets = [128]\nmax_seq_len = 128\n";
        let files = [
            ("fp16/manifest.toml", manifest),
            ("fp16/tokenizer.json", "{}"),
            ("fp16/model_128.mlmodelc/metadata.json", "[]"),
            ("fp16/model_128.mlmodelc/weights/weight.bin", "weights"),
        ];
        cache_repo(&cache, "o/m-coreml", &files);
        let offline = || Ok(source::Source::Native { hub: hub::Hub::from_env(), cache: cache.clone(), offline: true });
        let a = FetchArgs { repo: Some("o/m-coreml".into()), ..args("m", ledger) };
        let forced = FetchArgs { force: true, ..a.clone() };
        let blob = |path: &str| std::fs::canonicalize(hfcache::RepoCache::new(&cache, "o/m-coreml").pointer(&"a".repeat(40), path)).unwrap();
        let ino = |p: &Path| p.metadata().unwrap().ino();
        let installed = models.join("m");

        run_with(&a, &models, &ScanOptions::default(), offline).unwrap();
        assert_ne!(ino(&installed.join("tokenizer.json")), ino(&blob("fp16/tokenizer.json")), "the tokenizer is a copy");
        let weights = installed.join("model_128.mlmodelc/weights/weight.bin");
        assert_eq!(ino(&weights), ino(&blob("fp16/model_128.mlmodelc/weights/weight.bin")), "the weights are the cache's");
        let record = install::read_record(&installed).unwrap();
        let recorded = record.files.iter().find(|f| f.path == "manifest.toml").expect("the manifest is recorded");
        assert_eq!(recorded.sha256, verify::sha256_hex(manifest.as_bytes()));
        // Fetched again unchanged, it is replaced.
        run_with(&a, &models, &ScanOptions::default(), offline).unwrap();

        // An edited copy is refused, and kept, until --force; the cache never saw the edit.
        std::fs::write(installed.join("tokenizer.json"), "{\"edited\": 1}").unwrap();
        let err = run_with(&a, &models, &ScanOptions::default(), offline).unwrap_err().to_string();
        assert!(err.contains("tokenizer.json (edited)") && err.contains("--force"), "{err}");
        assert_eq!(std::fs::read_to_string(installed.join("tokenizer.json")).unwrap(), "{\"edited\": 1}");
        run_with(&forced, &models, &ScanOptions::default(), offline).unwrap();
        assert_eq!(std::fs::read_to_string(installed.join("tokenizer.json")).unwrap(), "{}");

        // A hard-linked file edited in place edits its blob: the refusal
        // names the file, and with --force the blob's check says what
        // happened rather than calling the cache corrupt.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&weights, "WEIGHTS").unwrap();
        let err = run_with(&a, &models, &ScanOptions::default(), offline).unwrap_err().to_string();
        assert!(err.contains("model_128.mlmodelc/weights/weight.bin (edited)"), "{err}");
        let err = run_with(&forced, &models, &ScanOptions::default(), offline).unwrap_err().to_string();
        let expected = format!(
            " is the same file as {}, which `sidekickd fetch` installed as a hard link: that file was edited in place, \
             or corrupted, and the cache's file with it. Copy it elsewhere if you want to keep an edit, delete the cached \
             file, and fetch again with --force to replace the install",
            weights.display()
        );
        assert!(err.ends_with(&expected) && !err.contains("  "), "{err}");
        // Linked from outside the models directory, it is named by its links.
        let moved = dir.join("moved");
        std::fs::rename(&installed, &moved).unwrap();
        let err = run_with(&a, &models, &ScanOptions::default(), offline).unwrap_err().to_string();
        let expected = " has 1 other hard link(s): a file linked to it was probably edited in place, which edits the \
                        cache's file too; otherwise the cached file is corrupt. Delete it and fetch again";
        assert!(err.ends_with(expected) && !err.contains("  "), "{err}");
        // With nothing linked to it, a changed blob is corrupt.
        std::fs::remove_dir_all(&moved).unwrap();
        let err = run_with(&a, &models, &ScanOptions::default(), offline).unwrap_err().to_string();
        assert!(err.ends_with(" is corrupt: delete it and fetch again") && !err.contains("  "), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_older_subset_install_is_known_by_its_snapshot_until_the_cache_loses_it() {
        let (dir, models, ledger) = scratch("legacy-subset");
        let cache = dir.join("hub");
        let manifest = "id = \"m\"\nbackend = \"coreml\"\nartifact = \"model_{seq}.mlmodelc\"\ntokenizer = \"tokenizer.json\"\n\
                        dims = 4\nbuckets = [128, 256]\nmax_seq_len = 256\n";
        let files = [
            ("fp16/manifest.toml", manifest),
            ("fp16/tokenizer.json", "{}"),
            ("fp16/model_128.mlmodelc/weights/weight.bin", "weights 128"),
            ("fp16/model_256.mlmodelc/weights/weight.bin", "weights 256"),
        ];
        cache_repo(&cache, "o/m-coreml", &files);
        let offline = || Ok(source::Source::Native { hub: hub::Hub::from_env(), cache: cache.clone(), offline: true });
        let a = FetchArgs { repo: Some("o/m-coreml".into()), buckets: vec![128], ..args("m", ledger) };
        let installed = models.join("m");
        let repo = hfcache::RepoCache::new(&cache, "o/m-coreml");
        let (fetched, older) = ("a".repeat(40), "b".repeat(40));

        // As sidekickd 0.17.1 would have left it: fetched from an older
        // commit, whose snapshot the cache still holds, and with a record
        // that doesn't list the manifest it rewrote for the bucket.
        let as_017 = || {
            run_with(&a, &models, &ScanOptions::default(), offline).unwrap();
            let mut record = install::read_record(&installed).unwrap();
            record.files.retain(|f| f.path != "manifest.toml");
            record.commit = older.clone();
            std::fs::write(installed.join(install::PROVENANCE), toml::to_string(&record).unwrap()).unwrap();
        };
        let pointer = repo.pointer(&older, "fp16/manifest.toml");
        std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(std::fs::read_link(repo.pointer(&fetched, "fp16/manifest.toml")).unwrap(), &pointer).unwrap();
        as_017();
        assert!(std::fs::read_to_string(installed.join("manifest.toml")).unwrap().contains("buckets = [128]"));
        run_with(&a, &models, &ScanOptions::default(), offline).unwrap();

        // The older commit's snapshot gone: nothing to know the manifest
        // by, so it is refused until --force.
        as_017();
        std::fs::remove_dir_all(repo.snapshot(&older)).unwrap();
        let err = run_with(&a, &models, &ScanOptions::default(), offline).unwrap_err().to_string();
        assert!(err.contains("manifest.toml (edited, or not the manifest fetch wrote") && err.contains("--force"), "{err}");
        run_with(&FetchArgs { force: true, ..a.clone() }, &models, &ScanOptions::default(), offline).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_variant_is_asked_for_published_or_the_only_one() {
        let f = |path: &str| source::SnapFile { path: path.into(), blob: PathBuf::new(), etag: None };
        let (a, b, root) = (f("fp16/manifest.toml"), f("int8/manifest.toml"), f("manifest.toml"));
        let choose = |m: &[&source::SnapFile], asked, preferred| choose_variant(m, asked, preferred, "o/n", "main");
        assert_eq!(choose(&[&a], None, None).unwrap().as_deref(), Some("fp16"));
        assert_eq!(choose(&[&a, &b], Some("int8"), Some("fp16")).unwrap().as_deref(), Some("int8"));
        assert_eq!(choose(&[&a, &b], None, Some("fp16")).unwrap().as_deref(), Some("fp16"));
        let err = choose(&[&a, &b], None, None).unwrap_err().to_string();
        assert!(err.contains("several variants") && err.contains("--variant"), "{err}");
        let err = choose(&[&a], Some("fp32"), None).unwrap_err().to_string();
        assert!(err.contains("no variant `fp32`") && err.contains("[\"fp16\"]"), "{err}");
        assert!(choose(&[], None, None).unwrap_err().to_string().contains("isn't a sidekick build"));
        // A build at the repository's root (not how sidekick publishes, but a valid install tree).
        assert_eq!(choose(&[&root], None, None).unwrap(), None);
    }
}
