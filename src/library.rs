//! Immutable local objects named by a model index, a single GGUF file or
//! the ordered digests of a Qwen4 GGUF pair. Only tags can move.
use crate::{
    decoder::{Decoder, Source},
    engine::{Model, Placement, Program, Result, shard},
    gguf, pack,
    weights::Weights,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{ErrorKind, Read, Seek, Write},
    os::unix::{fs::OpenOptionsExt, io::AsRawFd},
    path::{Path, PathBuf},
};

#[cfg(test)]
mod tests;

const GGUF: &str = "model.gguf";
const FIRST: &str = "-00001-of-00002.gguf";
const SECOND: &str = "-00002-of-00002.gguf";
const BODY: &str = "model-00001-of-00002.gguf";
const TABLE: &str = "model-00002-of-00002.gguf";

// Keep directories pinned across lookup/copy on Linux. All descendants are
// single, validated components and the final open never follows a symlink.
fn pinned(file: &File) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

fn open(path: &Path) -> std::io::Result<File> {
    File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path.components().collect::<PathBuf>())
}

fn directory(path: &Path) -> Result<File> {
    let file = open(path)?;
    if !file.metadata()?.is_dir() {
        return Err("expected a library directory".into());
    }
    Ok(file)
}

fn regular(path: &Path) -> Result<File> {
    let file = open(path)?;
    if !file.metadata()?.is_file() {
        return Err("expected a regular model file".into());
    }
    Ok(file)
}

// Stream the same bytes into the digest and the private staging file. On
// resolve, hash the actual object bytes independently of cached receipts.
fn transfer(mut input: &File, destination: Option<PathBuf>) -> Result<[u8; 32]> {
    input.rewind()?;
    let mut out = destination.map(File::create_new).transpose()?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        if let Some(file) = &mut out {
            file.write_all(&buf[..n])?;
        }
    }
    if let Some(file) = out {
        file.sync_all()?;
    }
    Ok(hash.finalize().into())
}

struct Indexed {
    directory: File,
    index: Vec<u8>,
    members: BTreeMap<String, String>,
}

impl Indexed {
    fn read(directory: File) -> Result<Self> {
        let mut index = Vec::new();
        regular(&pinned(&directory).join(pack::INDEX))?.read_to_end(&mut index)?;
        let members = pack::indexed_members(&pinned(&directory), &index)?;
        Ok(Self {
            directory,
            index,
            members,
        })
    }

    fn digest(&self) -> String {
        pack::hex(&Sha256::digest(&self.index))
    }

    fn check(&self, stage: Option<&Path>) -> Result<()> {
        let dir = pinned(&self.directory);
        for (name, expected) in &self.members {
            let source = regular(&dir.join(name))?;
            if pack::hex(&transfer(&source, stage.map(|d| d.join(name)))?) != *expected {
                return Err(format!("model member digest mismatch: {name}").into());
            }
        }
        if let Some(stage) = stage {
            let mut file = File::create_new(stage.join(pack::INDEX))?;
            file.write_all(&self.index)?;
            file.sync_all()?;
        }
        Ok(())
    }
}

enum Import {
    Indexed(Indexed),
    Single(File),
    Pair(File, File),
}

impl Import {
    fn read(path: &Path) -> Result<Self> {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if name.ends_with(FIRST) {
            // Derive both siblings under one pinned parent. Never re-resolve
            // the user's directory between opening the two files.
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let dir = directory(parent)?;
            return Self::pair(&pinned(&dir).join(name));
        }
        let input = open(path)?;
        let meta = input.metadata()?;
        if meta.is_dir() {
            let dir = pinned(&input);
            if let Some(first) = shard(&dir)? {
                return match dir.join(pack::INDEX).symlink_metadata() {
                    Err(e) if e.kind() == ErrorKind::NotFound => Self::pair(&first),
                    Err(e) => Err(e.into()),
                    Ok(_) => Err("ambiguous model directory, supply the first GGUF shard".into()),
                };
            }
            return Ok(Self::Indexed(Indexed::read(input)?));
        }
        if !meta.is_file() || name.ends_with(SECOND) {
            return Err(
                "expected an indexed model directory, single GGUF or first Qwen4 shard".into(),
            );
        }
        Ok(Self::Single(input))
    }

    fn pair(first: &Path) -> Result<Self> {
        let stem = first
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_suffix(FIRST))
            .filter(|s| !s.is_empty())
            .ok_or("invalid first Qwen4 shard name")?;
        let second = first.with_file_name(format!("{stem}{SECOND}"));
        Ok(Self::Pair(regular(first)?, regular(&second)?))
    }

    // Stage only the declared files. Hashing the fixed-width raw digests
    // binds each shard to its role, independently of the original stem.
    fn transfer(&self, stage: Option<&Path>) -> Result<String> {
        let dest = |name: &str| stage.map(|dir| dir.join(name));
        match self {
            Self::Indexed(c) => {
                c.check(stage)?;
                Ok(c.digest())
            }
            Self::Single(file) => Ok(pack::hex(&transfer(file, dest(GGUF))?)),
            Self::Pair(body, table) => Ok(pack::hex(
                &Sha256::new()
                    .chain_update(b"draconitic/library/qwen4-pair/v1\0")
                    .chain_update(transfer(body, dest(BODY))?)
                    .chain_update(transfer(table, dest(TABLE))?)
                    .finalize(),
            )),
        }
    }
}

pub struct Library {
    root: PathBuf,
    objects: File,
    tags: File,
}

fn tag_name(tag: &str) -> Result<()> {
    if tag.len() > 128
        || !tag
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        || !tag
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    {
        return Err(
            "expected a simple alphanumeric library tag with optional dot, dash or underscore"
                .into(),
        );
    }
    Ok(())
}

impl Library {
    pub fn open(root: &Path) -> Result<Self> {
        fs::create_dir_all(root)?;
        let base = directory(root)?;
        let child = |name: &str| -> Result<File> {
            let path = pinned(&base).join(name);
            if let Err(e) = fs::create_dir(&path)
                && e.kind() != ErrorKind::AlreadyExists
            {
                return Err(e.into());
            }
            directory(&path)
        };
        let objects = child("objects")?;
        let tags = child("tags")?;
        base.sync_all()?;
        let root = fs::canonicalize(pinned(&base))?;
        if let Some(parent) = root.parent() {
            File::open(parent)?.sync_all()?;
        }
        Ok(Self {
            root,
            objects,
            tags,
        })
    }

    fn tag(&self, name: &str) -> Result<Option<String>> {
        tag_name(name)?;
        let mut bytes = Vec::new();
        match open(&pinned(&self.tags).join(name)) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
            Ok(f) if f.metadata()?.is_file() => {
                f.take(66).read_to_end(&mut bytes)?;
            }
            _ => return Err("library tag must be a regular file".into()),
        }
        let digest = bytes
            .strip_suffix(b"\n")
            .ok_or("invalid library tag record")?;
        if digest.len() != 64
            || !digest
                .iter()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
        {
            return Err("invalid library digest".into());
        }
        Ok(Some(std::str::from_utf8(digest)?.to_owned()))
    }

    /// List tag records without scanning potentially very large model files.
    pub fn list(&self) -> Result<BTreeMap<String, String>> {
        let lock = File::open(pinned(&self.tags))?;
        lock.lock_shared()?;
        let mut tags = BTreeMap::new();
        for entry in fs::read_dir(pinned(&self.tags))? {
            let name = entry?
                .file_name()
                .into_string()
                .map_err(|_| "invalid tag name")?;
            if !name.starts_with('.') {
                tags.insert(name.clone(), self.tag(&name)?.ok_or("missing tag")?);
            }
        }
        Ok(tags)
    }

    /// Read the tag once. Retagging never changes the returned object's path.
    pub fn resolve(&self, name: &str) -> Result<PathBuf> {
        let digest = {
            let lock = File::open(pinned(&self.tags))?;
            lock.lock_shared()?;
            self.tag(name)?.ok_or("unknown library tag")?
        };
        self.verify(&digest)
    }

    fn verify(&self, digest: &str) -> Result<PathBuf> {
        let dir = directory(&pinned(&self.objects).join(digest))?;
        let path = self.root.join("objects").join(digest);
        if fs::canonicalize(pinned(&dir))? != path {
            return Err("library object directory moved".into());
        }
        let entries = fs::read_dir(pinned(&dir))?.collect::<std::io::Result<Vec<_>>>()?;
        if entries.len() == 1 && entries[0].file_name() == GGUF {
            let file = regular(&pinned(&dir).join(GGUF))?;
            if Import::Single(file).transfer(None)? != digest {
                return Err("GGUF object digest mismatch".into());
            }
            return Ok(path.join(GGUF));
        }
        if entries.len() == 2
            && entries.iter().any(|e| e.file_name() == BODY)
            && entries.iter().any(|e| e.file_name() == TABLE)
        {
            if Import::pair(&pinned(&dir).join(BODY))?.transfer(None)? != digest {
                return Err("Qwen4 shard digest mismatch".into());
            }
            return Ok(path.join(BODY));
        }
        let indexed = Indexed::read(dir)?;
        if indexed.digest() != digest || entries.len() != indexed.members.len() + 1 {
            return Err("model object digest or member count mismatch".into());
        }
        indexed.check(None)?;
        Ok(path)
    }

    /// Publish an indexed model directory, a dense GGUF or a native Qwen4 shard pair.
    /// Moving an existing tag requires explicit replacement permission.
    pub fn publish(&self, source: &Path, tag: &str, replace: bool) -> Result<String> {
        tag_name(tag)?;
        let input = Import::read(source)?;
        let digest = match &input {
            Import::Indexed(c) => c.digest(),
            _ => input.transfer(None)?,
        };
        let objects = pinned(&self.objects);
        let dst = objects.join(&digest);
        let stage = if dst.try_exists()? {
            if let Import::Indexed(c) = &input {
                c.check(None)?;
            }
            self.verify(&digest)?;
            None
        } else {
            let tmp = tempfile::tempdir_in(&objects)?;
            if input.transfer(Some(tmp.path()))? != digest {
                return Err("GGUF changed during publication".into());
            }
            File::open(tmp.path())?.sync_all()?;
            Some(tmp)
        };
        // A matching digest proves byte identity. Admission also checks names,
        // tensor extents and tokenizer semantics, even for pre-existing objects.
        let path = stage.as_ref().map_or(dst.as_path(), |dir| dir.path());
        match input {
            Import::Pair(..) => {
                Model::open_program(
                    &path.join(BODY),
                    Placement::Cpu,
                    None,
                    None,
                    Program::Native,
                )?;
            }
            Import::Indexed(_) => {
                let model = Model::open(path, Placement::Cpu)?;
                if model.is_compact() {
                    pack::validate_sidecars(
                        path,
                        &fs::read(path.join("config.json"))?,
                        model.vocabulary(),
                    )?;
                } else if !model.is_talon() {
                    return Err("not a supported model pack".into());
                }
            }
            Import::Single(_) => {
                let model = gguf::open(&path.join(GGUF))?;
                Decoder::load(
                    &model.config,
                    Source::Gguf(Weights::open_set(&model.weights)?),
                )?;
            }
        }

        // Reopen for an independent flock even when threads share a Library.
        // The writer lock covers both the conflict check and atomic replacement.
        // No RENAME_NOREPLACE support is required on the library's volume.
        let tags = pinned(&self.tags);
        let lock = File::open(&tags)?;
        lock.lock()?;
        let previous = self.tag(tag)?;
        if !replace && previous.as_ref().is_some_and(|old| old != &digest) {
            return Err(
                "library tag already names another object and requires explicit replacement".into(),
            );
        }
        if let Some(tmp) = stage {
            if dst.try_exists()? {
                // A concurrent publisher won. Verify before sharing its object.
                self.verify(&digest)?;
            } else {
                fs::rename(tmp.path(), &dst)?;
                self.objects.sync_all()?;
            }
        }
        if previous.as_ref() != Some(&digest) {
            let mut pointer = tempfile::NamedTempFile::new_in(&tags)?;
            writeln!(pointer, "{digest}")?;
            pointer.as_file().sync_all()?;
            pointer.persist(tags.join(tag))?;
            self.tags.sync_all()?;
        }
        Ok(digest)
    }
}
