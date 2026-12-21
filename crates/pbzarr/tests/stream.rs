use std::sync::Arc;

use pbzarr::io::Dtype;
use pbzarr::{Contig, Dataset, Measurement, Reference, TrackConfig, ValidationStatus, Values};
use serde_json::json;
use zarrs::storage::store::MemoryStore;

fn reference() -> Reference {
    // Reference order differs from name order. The contigs share a chunk.
    Reference::new(vec![
        Contig {
            name: "z".into(),
            length: 6,
        },
        Contig {
            name: "a".into(),
            length: 21,
        },
    ])
    .unwrap()
}

fn tracks() -> Vec<(String, TrackConfig)> {
    vec![
        (
            "depth".into(),
            TrackConfig::new(Dtype::I32)
                .chunk(4)
                .shard(2)
                .fill_value(json!(-7)),
        ),
        (
            "score".into(),
            TrackConfig::new(Dtype::F32)
                .chunk(4)
                .shard(2)
                .fill_value(json!(-1.0)),
        ),
    ]
}

fn dataset() -> Dataset {
    Dataset::create_with_storage(Arc::new(MemoryStore::new()), reference()).unwrap()
}

#[test]
fn sparse_windows_share_chunks_and_write_each_shard_once() {
    // A zip store rejects both partial writes and repeated data keys.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tracks.pbz.zip");
    let ds = Dataset::create_zip(&path, reference()).unwrap();
    let mut writer = ds.stream(tracks()).unwrap();
    writer
        .write_window("z", 1, &[Values::I32(&[1]), Values::F32(&[1.5])])
        .unwrap();
    writer
        .write_window("z", 3, &[Values::I32(&[3]), Values::F32(&[3.5])])
        .unwrap();
    writer
        .write_window("z", 4, &[Values::I32(&[4, 5]), Values::F32(&[4.5, 5.5])])
        .unwrap();
    // Flat positions 6..13 finish a shared chunk, fill one chunk, and start another.
    writer
        .write_window(
            "a",
            0,
            &[
                Values::I32(&[6, 7, 8, 9, 10, 11, 12]),
                Values::F32(&[6.5, 7.5, -1.0, -1.0, -1.0, -1.0, -1.0]),
            ],
        )
        .unwrap();
    // Leave an entire shard untouched and finish inside a short final chunk.
    writer
        .write_window(
            "a",
            19,
            &[Values::I32(&[25, 26]), Values::F32(&[25.5, 26.5])],
        )
        .unwrap();
    writer.finish().unwrap().close().unwrap();

    let ds = Dataset::open_zip(&path).unwrap();
    assert_eq!(ds.validate().unwrap().status, ValidationStatus::Valid);
    assert_eq!(ds.stored_size("depth").unwrap().unwrap().objects, 3);
    assert_eq!(ds.stored_size("score").unwrap().unwrap().objects, 2);
    let mut depth = [-7; 27];
    depth[1] = 1;
    depth[3] = 3;
    depth[4..13].copy_from_slice(&[4, 5, 6, 7, 8, 9, 10, 11, 12]);
    depth[25..].copy_from_slice(&[25, 26]);
    let mut score = [-1.0; 27];
    score[1] = 1.5;
    score[3] = 3.5;
    score[4..8].copy_from_slice(&[4.5, 5.5, 6.5, 7.5]);
    score[25..].copy_from_slice(&[25.5, 26.5]);
    let got = Measurement::root(&ds, "depth")
        .unwrap()
        .read_flat::<i32>(0..27)
        .unwrap();
    assert_eq!(got.as_slice().unwrap(), depth);
    let got = Measurement::root(&ds, "score")
        .unwrap()
        .read_flat::<f32>(0..27)
        .unwrap();
    assert_eq!(got.as_slice().unwrap(), score);
}

#[test]
fn rejected_windows_leave_values_and_position_unchanged() {
    let mut writer = dataset().stream(tracks()).unwrap();
    let pair = [Values::I32(&[1, 2]), Values::F32(&[1.5, 2.5])];
    writer.write_window("z", 1, &pair).unwrap();
    assert!(writer.write_window("z", 2, &pair).is_err());
    assert!(writer.write_window("z", 0, &pair).is_err());
    assert!(writer.write_window("z", 5, &pair).is_err());
    assert!(writer.write_window("unknown", 0, &pair).is_err());
    assert!(writer.write_window("a", u64::MAX, &pair).is_err());
    assert!(writer.write_window("a", 2, &pair[..1]).is_err());
    let empty = [Values::I32(&[]), Values::F32(&[])];
    assert!(writer.write_window("a", 2, &empty).is_err());
    let unequal = [Values::I32(&[9; 8]), Values::F32(&[8.0])];
    assert!(writer.write_window("a", 2, &unequal).is_err());
    let wrong_type = [Values::I32(&[9; 8]), Values::I32(&[8; 8])];
    assert!(writer.write_window("a", 2, &wrong_type).is_err());

    writer.write_window("z", 3, &pair).unwrap();
    writer.write_window("a", 12, &pair).unwrap();
    assert!(writer.write_window("z", 4, &pair).is_err());
    let ds = writer.finish().unwrap();
    let z = ds
        .read_region::<i32>("depth", &"z".parse().unwrap())
        .unwrap();
    assert_eq!(z.as_slice().unwrap(), [-7, 1, 2, 1, 2, -7]);
    let a = ds
        .read_region::<i32>("depth", &"a".parse().unwrap())
        .unwrap();
    let mut expected = [-7; 21];
    expected[12..14].copy_from_slice(&[1, 2]);
    assert_eq!(a.as_slice().unwrap(), expected);
}

#[test]
fn empty_stream_publishes_tracks_without_data_objects() {
    let ds = dataset().stream(tracks()).unwrap().finish().unwrap();
    assert_eq!(ds.validate().unwrap().status, ValidationStatus::Valid);
    for name in ["depth", "score"] {
        assert_eq!(ds.stored_size(name).unwrap().unwrap().objects, 0);
    }
    let values = ds
        .read_region::<f32>("score", &"z".parse().unwrap())
        .unwrap();
    assert_eq!(values.as_slice().unwrap(), [-1.0; 6]);
}

#[test]
fn dense_writes_match_irregular_splits_across_several_shards() {
    let input: Vec<_> = (1..=21u16).collect();
    let config = TrackConfig::new(Dtype::U16).chunk(3).shard(2);
    for sizes in [&[21][..], &[1, 2, 3, 8, 1, 6], &[4, 10, 7]] {
        let mut writer = dataset()
            .stream(vec![("v".into(), config.clone())])
            .unwrap();
        let mut pos = 0;
        for &len in sizes {
            let values = &input[pos..pos + len];
            writer
                .write_window("a", pos as u64, &[Values::U16(values)])
                .unwrap();
            pos += len;
        }
        let ds = writer.finish().unwrap();
        let values = ds.read_region::<u16>("v", &"a".parse().unwrap()).unwrap();
        assert_eq!(values.as_slice().unwrap(), input);
        assert_eq!(ds.stored_size("v").unwrap().unwrap().objects, 4);
    }
}

#[test]
fn storage_failures_prevent_publication() {
    let dir = tempfile::tempdir().unwrap();
    let ds = Dataset::create(dir.path(), reference()).unwrap();
    let config = TrackConfig::new(Dtype::U8).chunk(2).shard(2);
    let mut writer = ds.stream(vec![("depth".into(), config)]).unwrap();
    // Prevent the filesystem store from creating its data directory.
    std::fs::write(dir.path().join("depth"), "blocked").unwrap();
    assert!(writer.write_window("z", 0, &[Values::U8(&[1; 4])]).is_err());
    assert!(writer.write_window("z", 4, &[Values::U8(&[1])]).is_err());
    assert!(writer.finish().is_err());
    assert!(!dir.path().join("depth/zarr.json").exists());
}

#[test]
fn stream_requires_one_dimensional_tracks_on_a_common_chunk_grid() {
    assert!(dataset().stream(vec![]).is_err());
    let plain = TrackConfig::new(Dtype::I32).unsharded();
    assert!(dataset().stream(vec![("plain".into(), plain)]).is_err());
    let mut mismatched = tracks();
    mismatched[1].1.chunk = 2;
    assert!(dataset().stream(mismatched).is_err());

    let matrix = TrackConfig::new(Dtype::I32).columns(vec!["s1".into()]);
    assert!(dataset().stream(vec![("matrix".into(), matrix)]).is_err());
}

#[test]
fn stream_checks_the_rank_of_explicit_inner_chunks() {
    for (shape, valid) in [
        (json!([2]), true),
        (json!([]), false),
        (json!([2, 1]), false),
    ] {
        let spec = pbzarr::ExplicitArraySpec::from_value(json!([{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": shape,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "index_location": "end"
            }
        }]))
        .unwrap();
        let config = TrackConfig::new(Dtype::I32).chunk(8).codecs(spec);
        let result = dataset().stream(vec![("depth".into(), config)]);
        assert_eq!(result.is_ok(), valid, "inner shape {shape}");
    }
}
