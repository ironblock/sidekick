//! Installing a fetched build into the models directory: a real directory
//! of the cache's files, beside the manifest it is served with and a
//! record of where it came from.
//!
//! The weights and the compiled programs are hard links to the cache's
//! blobs, not symlinks into the snapshot (D51): Core ML plans a program
//! with any symlinked file in it off the ANE, silently, and the registry
//! refuses an ONNX graph whose external weights resolve outside its
//! directory (D40). A hard link is the cache's own file, so the build
//! takes no more disk, and deleting the cache or the install leaves the
//! other whole. Where the filesystem refuses a link (the cache on another
//! volume), the file is copied, and fetch says so.
//!
//! The small text files a user may edit, outside the programs (the
//! tokenizer, a chat template, any other `.json`, `.toml`, `.jinja` or
//! `.txt`), are copies instead ([`installs_as_copy`]): a hard link is the
//! cache's blob, so an edit in place would edit the cache too. The
//! manifest is written fresh. `fetch.toml` records every file's sha256,
//! the manifest's included, and fetch replaces its own install only while
//! nothing in it changed since ([`check_target`]).

use super::source::human_bytes;
use super::verify;
use anyhow::{bail, Context};
use serde::{Deserialize, Serialize};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// The record of a fetch, in the installed directory. sidekickd doesn't
/// serve from it; fetch reads it to know a directory is its own to replace.
pub const PROVENANCE: &str = "fetch.toml";

/// Finder's folder settings, which it writes into any directory it shows;
/// not a change to the install.
const FINDER_METADATA: &str = ".DS_Store";

/// Extensions of the text files installed as copies.
const TEXT_EXTENSIONS: [&str; 4] = ["json", "toml", "jinja", "txt"];

/// Whether fetch installs `path` (relative to the model directory) as a
/// copy rather than a hard link: a text file (`.json`, `.toml`, `.jinja`,
/// `.txt`) outside any compiled program. Those are the files a user may
/// edit (the tokenizer, a chat template), and they are small: the largest
/// sidekick publishes is a 33 MB tokenizer. Everything inside a program
/// (`*.mlmodelc/`, its `metadata.json` included) stays a hard link, so a
/// program's files keep the inodes Core ML's cache knows them by
/// (docs/design/coreml-cache.md), as do the weights: ONNX graphs and their
/// external data, and a chat model's `.safetensors` tables.
pub fn installs_as_copy(path: &str) -> bool {
    let mut parts: Vec<&str> = path.split('/').collect();
    let name = parts.pop().unwrap_or_default();
    let in_program = parts.iter().any(|dir| dir.ends_with(".mlmodelc"));
    let text = name.rsplit_once('.').is_some_and(|(_, ext)| TEXT_EXTENSIONS.contains(&ext));
    text && !in_program
}

/// One file to install.
#[derive(Debug, Clone)]
pub struct Placed {
    /// Path inside the model directory.
    pub path: String,
    /// The cache blob holding it.
    pub source: PathBuf,
    pub sha256: String,
    pub size: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Provenance {
    pub repo: String,
    pub revision: String,
    pub commit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub buckets: Vec<usize>,
    /// `hf` or `sidekickd`.
    pub downloaded_by: String,
    /// The checksum ledger's build the files matched; none when the ledger
    /// records no build of the model, and the Hub's hashes were all there
    /// was to check against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger_build: Option<String>,
    /// The sha256 of the TERMS.md the user accepted with --accept-terms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accepted_terms_sha256: Option<String>,
    /// Every file installed, the manifest as written included; [`install`]
    /// fills it in. A record written by sidekickd 0.17.1 or earlier lacks
    /// the manifest.
    #[serde(default)]
    pub files: Vec<ProvenanceFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceFile {
    pub path: String,
    pub sha256: String,
    pub size: u64,
}

#[derive(Debug)]
pub struct Installed {
    pub dir: PathBuf,
    /// Bytes hard-linked to the cache.
    pub linked_bytes: u64,
    /// Bytes copied because the filesystem refused a hard link.
    pub copied_bytes: u64,
    /// The text files installed as copies ([`installs_as_copy`]), and
    /// their bytes.
    pub text_copies: (usize, u64),
    /// Why the registry would skip the model, if it would.
    pub skipped: Option<String>,
}

/// Install `files` and the served manifest as `<models_dir>/<id>`,
/// replacing a directory a previous fetch installed and nobody changed
/// since (or any, with `force`). The new tree is built beside it and
/// moved into place, so a running daemon never scans half of one.
/// `legacy_manifests` is as [`check_target`] takes it.
pub fn install(
    models_dir: &Path,
    id: &str,
    files: &[Placed],
    manifest: (&str, &str),
    provenance: &mut Provenance,
    force: bool,
    legacy_manifests: &[String],
) -> anyhow::Result<Installed> {
    // Checked again: a download can take long enough to edit a file in.
    let target = check_target(models_dir, id, force, legacy_manifests)?;
    provenance.files = files.iter().map(|p| ProvenanceFile { path: p.path.clone(), sha256: p.sha256.clone(), size: p.size }).collect();
    provenance.files.push(ProvenanceFile {
        path: manifest.0.to_string(),
        sha256: verify::sha256_hex(manifest.1.as_bytes()),
        size: manifest.1.len() as u64,
    });
    // Staged one level below the models directory's children, where the
    // registry doesn't look.
    let staging_root = models_dir.join(".fetch").join(std::process::id().to_string());
    let _ = std::fs::remove_dir_all(&staging_root);
    let staging = staging_root.join(id);
    std::fs::create_dir_all(&staging).with_context(|| format!("creating {}", staging.display()))?;
    let result = stage_and_swap(&staging_root, &staging, &target, files, manifest, provenance);
    let _ = std::fs::remove_dir_all(&staging_root);
    let _ = std::fs::remove_dir(models_dir.join(".fetch"));
    result
}

/// The record in an installed model directory, if fetch installed it and
/// the record parses.
pub fn read_record(dir: &Path) -> Option<Provenance> {
    toml::from_str(&std::fs::read_to_string(dir.join(PROVENANCE)).ok()?).ok()
}

/// Where `id` installs, if fetch may install there: nothing is there, a
/// previous fetch installed it and nothing in it changed since, or
/// `force`. A changed install is refused, naming each file edited or
/// added; a file deleted is no loss, and isn't a change here.
///
/// `legacy_manifests` are the sha256s of the manifests an older fetch
/// could have written, for a record that doesn't list its manifest
/// (sidekickd 0.17.1 and earlier): a manifest that is none of them counts
/// as edited.
pub fn check_target(models_dir: &Path, id: &str, force: bool, legacy_manifests: &[String]) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        !id.is_empty() && !id.starts_with('.') && !id.contains(['/', '\\', '\0']),
        "the manifest's id `{id}` can't name a directory"
    );
    let target = models_dir.join(id);
    if force || target.symlink_metadata().is_err() {
        return Ok(target);
    }
    if !target.join(PROVENANCE).is_file() {
        bail!(
            "{} exists and wasn't installed by `sidekickd fetch`; move it aside, or pass --force to replace it",
            target.display()
        );
    }
    let changes = changes_since_install(&target, legacy_manifests)?;
    if !changes.is_empty() {
        bail!(
            "{} was changed since `sidekickd fetch` installed it:\n  {}\nFetching again replaces the directory, and these \
             changes with it. Copy what you want to keep elsewhere, then fetch again with --force",
            target.display(),
            changes.join("\n  ")
        );
    }
    Ok(target)
}

/// The files of an install that changed since fetch installed it, each
/// as `<path> (<how>)`.
///
/// The text files fetch installs as copies, and the manifest, are hashed
/// and compared with the record's sha256s: they are what a user edits,
/// and they are small. The hard-linked files, gigabytes of weights and
/// programs, are compared by size, and hashed only when they were
/// modified after the record was written (an edit in place, or a copy of
/// the directory that didn't keep modification times), so a re-fetch of
/// an unchanged install doesn't read them.
fn changes_since_install(dir: &Path, legacy_manifests: &[String]) -> anyhow::Result<Vec<String>> {
    let record_path = dir.join(PROVENANCE);
    let record: Provenance = toml::from_str(&std::fs::read_to_string(&record_path).with_context(|| format!("reading {}", record_path.display()))?)
        .map_err(|e| anyhow::anyhow!("{} can't be read ({e}); move the directory aside, or pass --force to replace it", record_path.display()))?;
    let installed_at = std::fs::metadata(&record_path)?.modified()?;
    let legacy = !record.files.iter().any(|f| super::plan::Kind::of(&f.path).is_some_and(|_| !f.path.contains('/')));
    let mut changes = Vec::new();
    for (path, meta) in walk_files(dir)? {
        if path == PROVENANCE || path.rsplit('/').next() == Some(FINDER_METADATA) {
            continue;
        }
        let file = dir.join(&path);
        let how = match record.files.iter().find(|f| f.path == path) {
            Some(_) if !meta.is_file() => Some("replaced"),
            Some(f) if f.size != meta.len() => Some("edited"),
            Some(f) if installs_as_copy(&path) || meta.modified().is_ok_and(|m| m > installed_at) => {
                let digest = verify::hash_file(&file, false).with_context(|| format!("reading {}", file.display()))?;
                (digest.sha256 != f.sha256).then_some("edited")
            }
            Some(_) => None,
            None if legacy && !path.contains('/') && super::plan::Kind::of(&path).is_some() && meta.is_file() => {
                let digest = verify::hash_file(&file, false).with_context(|| format!("reading {}", file.display()))?;
                (!legacy_manifests.contains(&digest.sha256))
                    .then_some("edited, or not the manifest fetch wrote: an older fetch.toml doesn't record it")
            }
            None => Some("added"),
        };
        if let Some(how) = how {
            changes.push(format!("{path} ({how})"));
        }
    }
    Ok(changes)
}

/// Every file under `root` (a link is a file here, not followed), by its
/// `/`-separated path relative to `root`, sorted.
fn walk_files(root: &Path) -> std::io::Result<Vec<(String, std::fs::Metadata)>> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, std::fs::Metadata)>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            let meta = std::fs::symlink_metadata(&path)?;
            if meta.is_dir() {
                walk(root, &path, out)?;
            } else if let Ok(rel) = path.strip_prefix(root) {
                out.push((rel.to_string_lossy().replace('\\', "/"), meta));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(root, root, &mut out)?;
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// The files in fetch's installs under `models_dir` that are the same
/// file as `blob` (hard links to it).
pub fn installed_links(models_dir: &Path, blob: &Path) -> Vec<PathBuf> {
    let Ok(target) = std::fs::metadata(blob) else { return vec![] };
    let Ok(entries) = std::fs::read_dir(models_dir) else { return vec![] };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.join(PROVENANCE).is_file() {
            continue;
        }
        for (path, meta) in walk_files(&dir).unwrap_or_default() {
            if meta.is_file() && meta.dev() == target.dev() && meta.ino() == target.ino() {
                found.push(dir.join(path));
            }
        }
    }
    found
}

fn stage_and_swap(
    staging_root: &Path,
    staging: &Path,
    target: &Path,
    files: &[Placed],
    (manifest_file, manifest_text): (&str, &str),
    provenance: &Provenance,
) -> anyhow::Result<Installed> {
    let (mut linked_bytes, mut copied_bytes, mut text_copies) = (0, 0, (0, 0));
    let mut link_error = None;
    for f in files {
        let dest = staging.join(&f.path);
        std::fs::create_dir_all(dest.parent().expect("a file has a parent"))?;
        if installs_as_copy(&f.path) {
            std::fs::copy(&f.source, &dest).with_context(|| format!("copying {} into place", f.path))?;
            text_copies = (text_copies.0 + 1, text_copies.1 + f.size);
            continue;
        }
        match std::fs::hard_link(&f.source, &dest) {
            Ok(()) => linked_bytes += f.size,
            Err(e) => {
                link_error.get_or_insert(e);
                std::fs::copy(&f.source, &dest).with_context(|| format!("copying {} into place", f.path))?;
                copied_bytes += f.size;
            }
        }
    }
    if let Some(e) = link_error {
        eprintln!(
            "note: the filesystem refused hard links into the cache ({e}), so {} was copied; with the models \
             directory on the cache's volume, the install takes no extra disk",
            human_bytes(copied_bytes)
        );
    }
    std::fs::write(staging.join(manifest_file), manifest_text)?;
    // Written last: an installed file modified after it was edited (see
    // `changes_since_install`).
    let record = format!(
        "# Written by `sidekickd fetch`: where this model came from. sidekickd serves the\n\
         # directory by its {manifest_file}; fetch replaces a directory that has this file,\n\
         # unless a file in it changed since.\n\n{}",
        toml::to_string(provenance).context("writing fetch.toml")?
    );
    std::fs::write(staging.join(PROVENANCE), record)?;

    // What the daemon will make of it, scanned as it will scan it.
    let reg = sidekick_core::ModelRegistry::scan(staging_root)?;
    let skipped = reg.skipped().first().map(|s| s.reason.clone());

    if target.symlink_metadata().is_ok() {
        let previous = staging_root.join(".previous");
        std::fs::rename(target, &previous).with_context(|| format!("moving {} aside", target.display()))?;
        if let Err(e) = std::fs::rename(staging, target) {
            let _ = std::fs::rename(&previous, target);
            return Err(e).with_context(|| format!("moving the new install to {}", target.display()));
        }
    } else {
        std::fs::rename(staging, target).with_context(|| format!("moving the new install to {}", target.display()))?;
    }
    Ok(Installed { dir: target.to_path_buf(), linked_bytes, copied_bytes, text_copies, skipped })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provenance() -> Provenance {
        Provenance {
            repo: "o/n".into(),
            revision: "main".into(),
            commit: "a".repeat(40),
            variant: None,
            buckets: vec![128],
            downloaded_by: "sidekickd".into(),
            ledger_build: None,
            accepted_terms_sha256: None,
            files: vec![],
        }
    }

    const MANIFEST: &str = "id = \"m\"\nbackend = \"coreml\"\nartifact = \"model_{seq}.mlmodelc\"\ntokenizer = \"tokenizer.json\"\n\
                            dims = 4\nbuckets = [128]\nmax_seq_len = 128\n";

    /// A cache's blobs for a one-bucket build: the weights, the program's
    /// metadata.json, and the tokenizer.
    fn fixture(tag: &str) -> (PathBuf, PathBuf, Vec<Placed>) {
        let root = std::env::temp_dir().join(format!("sk-install-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let blobs = root.join("cache/blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let mut files = Vec::new();
        for (path, blob, bytes) in [
            ("model_128.mlmodelc/weights/weight.bin", "w", &b"weights"[..]),
            ("model_128.mlmodelc/metadata.json", "j", b"[]"),
            ("tokenizer.json", "t", b"{}"),
        ] {
            std::fs::write(blobs.join(blob), bytes).unwrap();
            let sha256 = verify::sha256_hex(bytes);
            files.push(Placed { path: path.into(), source: blobs.join(blob), sha256, size: bytes.len() as u64 });
        }
        let models = root.join("models");
        std::fs::create_dir_all(&models).unwrap();
        (root, models, files)
    }

    fn put(models: &Path, files: &[Placed], manifest: &str, force: bool) -> anyhow::Result<Installed> {
        install(models, "m", files, ("manifest.toml", manifest), &mut provenance(), force, &[])
    }

    #[test]
    fn installs_hard_links_and_replaces_only_its_own() {
        let (root, models, files) = fixture("own");
        let blobs = root.join("cache/blobs");
        let done = put(&models, &files, MANIFEST, false).unwrap();
        assert_eq!((done.linked_bytes, done.copied_bytes, done.text_copies), (9, 0, (1, 2)));
        let w = models.join("m/model_128.mlmodelc/weights/weight.bin");
        assert!(!w.symlink_metadata().unwrap().file_type().is_symlink(), "a real file, not a link");
        assert_eq!(w.metadata().unwrap().ino(), blobs.join("w").metadata().unwrap().ino(), "the cache's own file");
        assert!(models.join("m/fetch.toml").is_file());
        assert!(!models.join(".fetch").exists(), "staging is cleaned up");
        assert_eq!(done.skipped, None);
        assert!(sidekick_core::ModelRegistry::scan(&models).unwrap().get("m").is_ok());

        // A second fetch replaces its own install.
        put(&models, &files[..1], MANIFEST, false).unwrap();
        assert!(!models.join("m/tokenizer.json").exists(), "the new install, not a merge");
        assert_eq!(std::fs::read(blobs.join("t")).unwrap(), b"{}", "replacing an install leaves the cache whole");

        // A directory fetch didn't install is left alone, unless forced.
        std::fs::create_dir_all(models.join("hand")).unwrap();
        let err = install(&models, "hand", &files, ("manifest.toml", MANIFEST), &mut provenance(), false, &[]).unwrap_err();
        assert!(err.to_string().contains("wasn't installed by `sidekickd fetch`"), "{err}");
        install(&models, "hand", &files, ("manifest.toml", MANIFEST), &mut provenance(), true, &[]).unwrap();
        assert!(models.join("hand/fetch.toml").is_file());

        // The registry's verdict comes back.
        let bad = MANIFEST.replace("max_seq_len = 128", "max_seq_len = 64");
        let done = put(&models, &files, &bad, false).unwrap();
        assert!(done.skipped.unwrap().contains("largest bucket must equal max_seq_len"));

        for id in ["", ".fetch", "a/b", "../x"] {
            assert!(install(&models, id, &files, ("manifest.toml", MANIFEST), &mut provenance(), false, &[]).is_err(), "{id}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn text_files_outside_programs_are_copies() {
        for (path, copy) in [
            ("manifest.toml", true),
            ("chat.toml", true),
            ("tokenizer.json", true),
            ("chat_template.jinja", true),
            ("onnx_gates.json", true),
            ("notes.txt", true),
            ("sub/tokenizer.json", true),
            ("model_128.mlmodelc/metadata.json", false),
            ("decoder.0.mlmodelc/analytics/coremldata.bin", false),
            ("model_128.mlmodelc/weights/weight.bin", false),
            ("model.onnx", false),
            ("model.onnx_data", false),
            ("embedding.safetensors", false),
            ("json", false),
        ] {
            assert_eq!(installs_as_copy(path), copy, "{path}");
        }

        // Editing an installed copy leaves the cache's blob alone; nothing
        // inside a program is a copy.
        let (root, models, files) = fixture("copies");
        let blobs = root.join("cache/blobs");
        put(&models, &files, MANIFEST, false).unwrap();
        let tokenizer = models.join("m/tokenizer.json");
        assert_ne!(tokenizer.metadata().unwrap().ino(), blobs.join("t").metadata().unwrap().ino(), "a copy");
        std::fs::write(&tokenizer, b"{\"edited\": true}").unwrap();
        assert_eq!(std::fs::read(blobs.join("t")).unwrap(), b"{}", "the cache's blob is untouched");
        let meta = models.join("m/model_128.mlmodelc/metadata.json");
        assert_eq!(meta.metadata().unwrap().ino(), blobs.join("j").metadata().unwrap().ino(), "a program's file stays linked");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_record_lists_every_file_the_manifest_as_written_included() {
        let (root, models, files) = fixture("record");
        let subset = format!("# Written by `sidekickd fetch`\n{MANIFEST}");
        put(&models, &files, &subset, false).unwrap();
        let record = read_record(&models.join("m")).unwrap();
        let paths: Vec<&str> = record.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths, ["model_128.mlmodelc/weights/weight.bin", "model_128.mlmodelc/metadata.json", "tokenizer.json", "manifest.toml"]);
        let manifest = record.files.last().unwrap();
        assert_eq!((manifest.sha256.as_str(), manifest.size), (verify::sha256_hex(subset.as_bytes()).as_str(), subset.len() as u64));
        assert_eq!(record.repo, "o/n", "the rest of the record round-trips");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_changed_install_is_replaced_only_with_force() {
        let (root, models, files) = fixture("changed");
        let blobs = root.join("cache/blobs");
        let dir = models.join("m");
        let refused = |models: &Path| put(models, &files, MANIFEST, false).unwrap_err().to_string();

        // An edited manifest, an edited copy and an added file are each named.
        put(&models, &files, MANIFEST, false).unwrap();
        std::fs::write(dir.join("manifest.toml"), MANIFEST.replace("dims = 4", "dims = 4\nmax_batch = 8")).unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"{ }").unwrap();
        std::fs::write(dir.join("notes.txt"), b"mine").unwrap();
        let err = refused(&models);
        assert!(err.contains("was changed since `sidekickd fetch` installed it"), "{err}");
        assert!(err.contains("manifest.toml (edited)") && err.contains("tokenizer.json (edited)"), "{err}");
        assert!(err.contains("notes.txt (added)") && err.contains("--force"), "{err}");
        assert!(!err.contains("weight.bin") && !err.contains("fetch.toml"), "{err}");
        assert_eq!(std::fs::read(dir.join("notes.txt")).unwrap(), b"mine", "nothing replaced");
        put(&models, &files, MANIFEST, true).unwrap();
        assert!(!dir.join("notes.txt").exists(), "--force replaces it");

        // A hard-linked file edited in place: its modification time is after the record's.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(dir.join("model_128.mlmodelc/weights/weight.bin"), b"WEIGHTS").unwrap();
        let err = refused(&models);
        assert!(err.contains("model_128.mlmodelc/weights/weight.bin (edited)"), "{err}");
        assert_eq!(std::fs::read(blobs.join("w")).unwrap(), b"WEIGHTS", "a linked file is the cache's blob");
        std::fs::write(blobs.join("w"), b"weights").unwrap();
        put(&models, &files, MANIFEST, true).unwrap();

        // A deleted file, and Finder's metadata, aren't changes to keep.
        std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
        std::fs::write(dir.join(".DS_Store"), b"finder").unwrap();
        std::fs::write(dir.join("model_128.mlmodelc/.DS_Store"), b"finder").unwrap();
        put(&models, &files, MANIFEST, false).unwrap();
        // Nor is a linked file written later with its own bytes (a copy of
        // the directory that reset modification times): it is hashed, and matches.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(dir.join("model_128.mlmodelc/weights/weight.bin"), b"weights").unwrap();
        put(&models, &files, MANIFEST, false).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn an_older_record_without_its_manifest_is_checked_against_what_fetch_wrote() {
        let (root, models, files) = fixture("legacy");
        let dir = models.join("m");
        // An install by sidekickd 0.17.1: the record lists every file but the manifest.
        put(&models, &files, MANIFEST, false).unwrap();
        let mut record = read_record(&dir).unwrap();
        record.files.retain(|f| f.path != "manifest.toml");
        std::fs::write(dir.join(PROVENANCE), toml::to_string(&record).unwrap()).unwrap();
        let written = verify::sha256_hex(MANIFEST.as_bytes());

        // The manifest it would have written: replaced.
        let legacy = |models: &Path, known: &[String]| install(models, "m", &files, ("manifest.toml", MANIFEST), &mut provenance(), false, known);
        legacy(&models, std::slice::from_ref(&written)).unwrap();
        assert!(read_record(&dir).unwrap().files.iter().any(|f| f.path == "manifest.toml"), "the new record lists it");

        // Any other: refused, saying why.
        let mut record = read_record(&dir).unwrap();
        record.files.retain(|f| f.path != "manifest.toml");
        std::fs::write(dir.join(PROVENANCE), toml::to_string(&record).unwrap()).unwrap();
        std::fs::write(dir.join("manifest.toml"), MANIFEST.replace("dims = 4", "dims = 4\nmax_batch = 8")).unwrap();
        let err = legacy(&models, &[written]).unwrap_err().to_string();
        assert!(err.contains("manifest.toml (edited, or not the manifest fetch wrote"), "{err}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_blobs_installed_links_are_found() {
        let (root, models, files) = fixture("links");
        let blobs = root.join("cache/blobs");
        put(&models, &files, MANIFEST, false).unwrap();
        assert_eq!(installed_links(&models, &blobs.join("w")), [models.join("m/model_128.mlmodelc/weights/weight.bin")]);
        assert!(installed_links(&models, &blobs.join("t")).is_empty(), "the tokenizer is a copy");
        assert!(installed_links(&root.join("nowhere"), &blobs.join("w")).is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
