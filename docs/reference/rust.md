# Rust

The `pbzarr` crate is the core library. Its API reference is on [docs.rs](https://docs.rs/pbzarr).

```rust
use pbzarr::Dataset;

let ds = Dataset::open_read_only("cohort.pbz")?;
for contig in ds.reference()?.contigs() {
    println!("{} {}", contig.name, contig.length);
}
```

## Write computed windows

Use `Dataset::stream` when your code already produces per-base values in reference order. The writer accepts borrowed slices from arrays or vectors. You can reuse the buffers as soon as `write_window` returns.

```rust
use pbzarr::{Contig, Dataset, Reference, TrackConfig, Values, io::Dtype};

let reference = Reference::new(vec![Contig { name: "chr1".into(), length: 100 }])?;
let mut writer = Dataset::create("tracks.pbz", reference)?.stream(vec![
    ("depth".into(), TrackConfig::new(Dtype::I32).fill_value(0.into())),
    ("signal".into(), TrackConfig::new(Dtype::F32).fill_value((-1).into())),
])?;
writer.write_window("chr1", 10, &[Values::I32(&[2, 3]), Values::F32(&[1.5, 2.0])])?;
let ds = writer.finish()?;
```

Each window starts at a zero-based position within one contig. Supply one nonempty slice of equal length per track, in the order you declared the tracks. Windows may have gaps but cannot overlap or move backwards. In this example, only positions 10 and 11 have values. All other positions read as 0 for depth and −1 for signal.

Use sharded, one-dimensional tracks with the same inner chunk length. The default layout satisfies these requirements. Call `finish()` to flush the final shard and publish the tracks. For a ZIP store, also call `ds.close()?`.

## Limits of the crates.io build

- The importers (d4, bigWig, BED, BAM and CRAM) are in the `pbzarr-readers` crate, which is not on crates.io yet. Use the `pbz` command or the Python package to import files.
- This repository builds against a patched `zarrs`. A build from crates.io uses upstream `zarrs`, where a partial read of an array that uses the `transpose` codec fails. The default layout does not use `transpose`.
