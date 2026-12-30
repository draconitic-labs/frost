use super::*;
use std::os::unix::fs::{MetadataExt, symlink};

fn pack_in(dir: &Path) -> Result<PathBuf> {
    pack::fixture::write(dir, [1, 2, 3, 4, 5, 6, 0, 7], true, "test")
}

#[test]
fn compact_duplicate_conflict_pinned_paths_and_damage() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let source = pack_in(tmp.path())?;
    fs::write(source.join("unlisted"), "irrelevant")?;
    let lib = Library::open(&tmp.path().join("library"))?;
    let a = lib.publish(&source, "q3-8", false)?;
    let original = lib.resolve("q3-8")?;
    assert!(!original.join("unlisted").try_exists()?);
    let shard = "weights-000.safetensors";
    let inode = fs::metadata(original.join(shard))?.ino();
    assert_ne!(inode, fs::metadata(source.join(shard))?.ino());
    assert_eq!(lib.publish(&source, "q3-8", false)?, a);
    assert_eq!(lib.publish(&source, "alias", false)?, a);
    assert_eq!(inode, fs::metadata(original.join(shard))?.ino());
    let file = tmp.path().join("model.gguf");
    let bytes = gguf::tests::fixture(true);
    fs::write(&file, &bytes)?;
    assert!(lib.publish(&file, "q3-8", false).is_err());
    assert_eq!(lib.resolve("q3-8")?, original);
    let b = lib.publish(&file, "q3-8", true)?;
    assert_ne!(b, a);
    assert_eq!(
        lib.list()?,
        BTreeMap::from([("alias".into(), a), ("q3-8".into(), b)])
    );
    assert_eq!(lib.resolve("alias")?, original);
    let gguf = lib.resolve("q3-8")?;
    assert_eq!(fs::read(&gguf)?, bytes);
    fs::write(&gguf, "damaged")?;
    assert!(lib.resolve("q3-8").is_err());
    assert!(lib.publish(&file, "q3-8", true).is_err());
    assert_eq!(fs::read(&gguf)?, b"damaged");
    fs::write(original.join(shard), "damaged")?;
    assert!(lib.resolve("alias").is_err());
    assert!(lib.publish(&source, "alias", false).is_err());
    assert_eq!(fs::read(&file)?, bytes);
    assert_ne!(fs::read(source.join(shard))?, b"damaged");
    Ok(())
}

#[test]
fn rejects_symlinks_invalid_tags_and_escape_before_copying() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let source = pack_in(tmp.path())?;
    let root = tmp.path().join("library");
    let lib = Library::open(&root)?;
    for tag in ["", "..", "../out", "a/b", "bad\\name", ".hidden", "x\ny"] {
        assert!(lib.publish(&source, tag, false).is_err());
    }
    let path = source.join("config.json");
    fs::rename(&path, tmp.path().join("original"))?;
    symlink(tmp.path().join("original"), &path)?;
    assert!(lib.publish(&source, "model", false).is_err());
    fs::remove_file(&path)?;
    fs::rename(tmp.path().join("original"), &path)?;
    let index = source.join(pack::INDEX);
    let raw = fs::read_to_string(&index)?;
    fs::write(
        &index,
        raw.replace("weights-000.safetensors", "../weights-000.safetensors"),
    )?;
    assert!(lib.publish(&source, "model", false).is_err());
    fs::write(&index, raw)?;
    assert_eq!(fs::read_dir(root.join("objects"))?.count(), 0);
    let id = lib.publish(&source, "safe", false)?;
    let alias = root.join("tags/alias");
    symlink(root.join("tags/safe"), &alias)?;
    assert!(lib.resolve("alias").is_err());
    assert!(lib.publish(&source, "alias", true).is_err());
    fs::remove_file(alias)?;
    let original = lib.resolve("safe")?;
    fs::rename(&original, tmp.path().join("other"))?;
    symlink(tmp.path().join("other"), root.join("objects").join(id))?;
    assert!(lib.resolve("safe").is_err());
    Ok(())
}

#[test]
fn competing_tag_creations_have_one_winner() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("library");
    let a = pack_in(tmp.path())?;
    let b = tmp.path().join("q3.gguf");
    fs::write(&b, gguf::tests::fixture(false))?;
    let lib = Library::open(&root)?;
    let other = Library::open(&root)?;
    let (x, y) = std::thread::scope(|s| {
        let x = s.spawn(|| lib.publish(&a, "current", false));
        let y = s.spawn(|| other.publish(&b, "current", false));
        (x.join().unwrap(), y.join().unwrap())
    });
    assert_ne!(x.is_ok(), y.is_ok());
    assert_eq!(lib.list()?["current"], x.or(y)?);
    lib.resolve("current")?;
    Ok(())
}

#[test]
fn readers_observe_complete_objects_through_replacement() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("library");
    let a = pack_in(tmp.path())?;
    let b = tmp.path().join("q3.gguf");
    fs::write(&b, gguf::tests::fixture(true))?;
    let lib = Library::open(&root)?;
    lib.publish(&a, "current", false)?;
    lib.publish(&b, "other", false)?;
    let old = lib.resolve("current")?;
    let new = lib.resolve("other")?;
    std::thread::scope(|s| -> Result<()> {
        let writer = s.spawn(|| -> Result<()> {
            for source in [&b, &a, &b, &a] {
                lib.publish(source, "current", true)?;
            }
            Ok(())
        });
        for _ in 0..12 {
            let path = lib.resolve("current")?;
            assert!(path == old || path == new);
        }
        writer.join().unwrap()
    })
}

#[test]
fn valid_hashes_do_not_make_invalid_models_publishable() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let source = pack_in(tmp.path())?;
    let lib = Library::open(&tmp.path().join("library"))?;
    let index = source.join(pack::INDEX);
    let mut manifest: serde_json::Value = serde_json::from_slice(&fs::read(&index)?)?;
    let bytes = b"{}";
    fs::write(source.join("tokenizer_config.json"), bytes)?;
    manifest["draconitic"]["sha256"]["tokenizer_config.json"] =
        pack::hex(&Sha256::digest(bytes)).into();
    fs::write(index, serde_json::to_vec(&manifest)?)?;
    assert!(lib.publish(&source, "model", false).is_err());
    let gguf = tmp.path().join("invalid.gguf");
    fs::write(&gguf, b"GGUF")?;
    assert!(lib.publish(&gguf, "model", false).is_err());
    assert!(lib.list()?.is_empty());
    Ok(())
}

#[test]
fn ordered_shards_resolve_under_canonical_names_and_detect_damage() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("library");
    let lib = Library::open(&root)?;
    let first = tmp.path().join(format!("original{FIRST}"));
    let second = tmp.path().join(format!("original{SECOND}"));
    fs::write(&first, "body")?;
    fs::write(&second, "table")?;
    let pair = Import::read(&first)?;
    let id = pair.transfer(None)?;
    assert_eq!(
        id,
        "8da05d63e22ea7353cac08a92286bbe87cf9292cbcf084814abfa7dca32d2aef"
    );
    assert_eq!(Import::read(tmp.path())?.transfer(None)?, id);
    fs::write(tmp.path().join(pack::INDEX), "{}")?;
    assert!(Import::read(tmp.path()).is_err());
    fs::remove_file(tmp.path().join(pack::INDEX))?;
    let new_first = tmp.path().join(format!("renamed{FIRST}"));
    let new_second = tmp.path().join(format!("renamed{SECOND}"));
    fs::rename(&first, &new_first)?;
    fs::rename(&second, &new_second)?;
    assert_eq!(Import::read(&new_first)?.transfer(None)?, id);
    fs::write(&first, "table")?;
    fs::write(&second, "body")?;
    assert_ne!(Import::read(&first)?.transfer(None)?, id);
    assert!(Import::read(tmp.path()).is_err());

    // Tiny bytes exercise storage independently from the full-sized model
    // admission check. The open pair still points at the original files.
    let object = root.join("objects").join(&id);
    fs::create_dir(&object)?;
    assert_eq!(pair.transfer(Some(&object))?, id);
    fs::write(root.join("tags/current"), format!("{id}\n"))?;
    // A matching pre-existing object must still pass structural admission.
    assert!(lib.publish(&new_first, "alias", false).is_err());
    assert!(!lib.list()?.contains_key("alias"));
    let path = lib.resolve("current")?;
    assert_eq!(path, object.join(BODY));
    assert_eq!(shard(&object)?, Some(path.clone()));
    assert_eq!(fs::read(&path)?, b"body");
    let table = object.join(TABLE);
    assert_eq!(fs::read(&table)?, b"table");
    fs::write(object.join("extra"), "")?;
    assert!(lib.resolve("current").is_err());
    fs::remove_file(object.join("extra"))?;
    for (path, source) in [(&path, &new_first), (&table, &new_second)] {
        fs::write(path, "damage")?;
        assert!(lib.resolve("current").is_err());
        fs::remove_file(path)?;
        symlink(source, path)?;
        assert!(lib.resolve("current").is_err());
        fs::remove_file(path)?;
        assert!(lib.resolve("current").is_err());
        fs::copy(source, path)?;
        lib.resolve("current")?;
    }
    Ok(())
}

#[test]
fn missing_linked_or_incompatible_pairs_do_not_publish() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("library");
    let lib = Library::open(&root)?;
    let first = tmp.path().join(format!("test{FIRST}"));
    let second = tmp.path().join(format!("test{SECOND}"));
    fs::write(&first, gguf::tests::fixture(true))?;
    assert!(Import::read(&first).is_err());
    symlink(&first, &second)?;
    assert!(Import::read(tmp.path()).is_err());
    fs::remove_file(&second)?;
    fs::rename(&first, &second)?;
    assert!(lib.publish(&second, "bad", false).is_err());
    symlink(&second, &first)?;
    assert!(Import::read(&first).is_err());
    fs::remove_file(&first)?;
    fs::write(&first, gguf::tests::fixture(false))?;
    assert!(lib.publish(&first, "bad", false).is_err());
    assert!(lib.publish(tmp.path(), "bad", false).is_err());
    assert!(lib.list()?.is_empty());
    assert_eq!(fs::read_dir(root.join("objects"))?.count(), 0);
    Ok(())
}
