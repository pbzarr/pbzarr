//! Ordered writes to new one-dimensional tracks.
use rayon::prelude::*;
use zarrs::array::{ArrayBytesRaw, DataType, Element};

use super::write::{DatasetPlan, Prepared};
use crate::io::Dtype;
use crate::shard::ShardCodec;
use crate::{Dataset, PbzError, RegionQuery, Result, TrackConfig};

macro_rules! values {
    ($($variant:ident => $ty:ty),* $(,)?) => {
        /// One track's borrowed values for a call to [`StreamWriter::write_window`].
        #[derive(Clone, Copy, Debug)]
        pub enum Values<'a> {
            $($variant(&'a [$ty]),)*
        }

        impl<'a> Values<'a> {
            fn layout(self) -> (Dtype, usize) {
                match self {
                    $(Self::$variant(v) => (Dtype::$variant, v.len()),)*
                }
            }

            // All PBZ dtypes are fixed-width. Element borrows the slice in
            // native byte order, which is what the inner codec expects.
            fn bytes(self, dtype: &DataType) -> Result<ArrayBytesRaw<'a>> {
                match self {
                    $(Self::$variant(v) => <$ty as Element>::to_array_bytes(dtype, v),)*
                }
                .map_err(|e| PbzError::InvalidDtype { dtype: e.to_string() })?
                .into_fixed()
                .map_err(|e| PbzError::UnsupportedEncoding(e.to_string()))
            }
        }
    };
}

values! {
    U8 => u8, U16 => u16, U32 => u32, U64 => u64,
    I8 => i8, I16 => i16, I32 => i32, I64 => i64,
    F32 => f32, F64 => f64, Bool => bool,
}

/// Write ordered windows of computed values into a [`Dataset`].
///
/// Finish explicitly to publish the tracks. Dropping the writer abandons the
/// stream. A failed or abandoned directory write can leave data objects behind.
#[must_use = "call finish() to flush the last shard and publish the new tracks"]
pub struct StreamWriter {
    dataset: Dataset,
    prepared: Prepared,
    tracks: Vec<TrackWriter>,
    /// First flat position that may still be written.
    next: u64,
    failed: bool,
}

impl Dataset {
    /// Open a stream for new one-dimensional tracks on the same inner chunk
    /// grid. Each array must use sharding as its only outer codec, as it does
    /// with the default [`TrackConfig`]. The source can supply any nonempty
    /// window within one contig. Full chunks borrow input slices during
    /// compression. Each track buffers at most one incomplete chunk and one
    /// shard's compressed data between calls.
    ///
    /// ```
    /// use pbzarr::{Contig, Dataset, Reference, TrackConfig, Values, io::Dtype};
    /// # let dir = tempfile::tempdir()?;
    /// # let path = dir.path().join("tracks.pbz");
    /// let reference = Reference::new(vec![Contig { name: "chr1".into(), length: 100 }])?;
    /// let ds = Dataset::create(path, reference)?;
    /// let mut writer = ds.stream(vec![
    ///     ("depth".into(), TrackConfig::new(Dtype::I32).fill_value(0.into())),
    ///     ("signal".into(), TrackConfig::new(Dtype::F32)),
    /// ])?;
    /// writer.write_window("chr1", 10, &[Values::I32(&[2, 3]), Values::F32(&[1.5, 2.0])])?;
    /// let ds = writer.finish()?;
    /// assert_eq!(ds.read_region::<i32>("depth", &"chr1:9-12".parse()?)?.as_slice().unwrap(), &[0, 2, 3]);
    /// # Ok::<(), pbzarr::PbzError>(())
    /// ```
    pub fn stream(mut self, tracks: Vec<(String, TrackConfig)>) -> Result<StreamWriter> {
        let prepared = self.prepare(&tracks, DatasetPlan::Create)?;
        let mut writers = Vec::with_capacity(tracks.len());
        let mut chunk_rows = None;
        for target in prepared.targets() {
            if target.rank() != 1 {
                return Err(PbzError::InvalidArgument(format!(
                    "stream requires one-dimensional tracks, got {:?}",
                    target.name()
                )));
            }
            let codec = ShardCodec::new(target.values_array())?;
            if *chunk_rows.get_or_insert(codec.chunk_rows) != codec.chunk_rows {
                return Err(PbzError::InvalidArgument(
                    "stream tracks must share the same inner chunk length".into(),
                ));
            }
            writers.push(TrackWriter {
                codec,
                shard: 0,
                encoded: Vec::new(),
                partial: None,
            });
        }
        self.begin(&prepared)?;
        Ok(StreamWriter {
            dataset: self,
            prepared,
            tracks: writers,
            next: 0,
            failed: false,
        })
    }
}

impl StreamWriter {
    /// Write equal-length, nonempty slices in schema order. `start` is the
    /// zero-based offset within `contig`. Windows must be non-overlapping and
    /// follow the dataset's reference order. Gaps retain each track's fill.
    ///
    /// Every slice is consumed before return. Invalid windows can be corrected
    /// and resubmitted. An encoding or storage error invalidates the stream.
    pub fn write_window(&mut self, contig: &str, start: u64, columns: &[Values<'_>]) -> Result<()> {
        self.check_active()?;
        let targets = self.prepared.targets();
        if columns.len() != targets.len() {
            return Err(PbzError::InvalidArgument(format!(
                "expected {} tracks, got {}",
                targets.len(),
                columns.len()
            )));
        }
        let (_, len) = columns[0].layout();
        let end = start
            .checked_add(len as u64)
            .ok_or_else(|| PbzError::InvalidRegion {
                message: format!("window on {contig} overflows u64"),
            })?;
        let reference = self.dataset.reference()?;
        let region = reference.region(&RegionQuery {
            contig: contig.to_owned(),
            start: Some(start),
            end: Some(end),
        })?;
        let flat = reference.offsets()[region.contig.as_usize()] + start;
        if flat < self.next {
            return Err(PbzError::InvalidRegion {
                message: format!(
                    "window {contig}:{start}-{end} overlaps or precedes an earlier window"
                ),
            });
        }

        // Validate the entire window before letting any track commit a shard.
        for (target, values) in targets.iter().zip(columns) {
            let (dtype, n) = values.layout();
            if dtype != target.dtype() || n != len {
                return Err(PbzError::InvalidArgument(format!(
                    "track {:?} expected {len} {} values, got {n} {dtype} values",
                    target.name(),
                    target.dtype()
                )));
            }
        }
        self.failed = true;
        self.tracks
            .par_iter_mut()
            .zip(columns)
            .try_for_each(|(track, values)| {
                let bytes = values.bytes(track.codec.array().data_type())?;
                track.write(flat, &bytes)
            })?;
        self.next = flat + len as u64;
        self.failed = false;
        Ok(())
    }

    fn check_active(&self) -> Result<()> {
        if self.failed {
            return Err(PbzError::Store("a previous stream write failed".into()));
        }
        Ok(())
    }

    /// Flush the final partial chunks and shards and publish the tracks.
    /// For a zip store, call [`Dataset::close`] on the returned dataset.
    pub fn finish(mut self) -> Result<Dataset> {
        self.check_active()?;
        self.tracks
            .par_iter_mut()
            .try_for_each(TrackWriter::flush_shard)?;
        self.dataset.finish(&self.prepared)?;
        Ok(self.dataset)
    }
}

/// One incomplete inner chunk and the compressed entries of one shard.
/// Both grids are flat, so even the partial chunk can span contigs.
struct TrackWriter {
    codec: ShardCodec,
    shard: u64,
    encoded: Vec<(usize, Vec<u8>)>,
    /// Inner index within this shard and native-endian, fill-padded data.
    partial: Option<(usize, Vec<u8>)>,
}

impl TrackWriter {
    fn flush_partial(&mut self) -> Result<()> {
        if let Some((index, bytes)) = self.partial.take()
            && let Some(encoded) = self.codec.encode(bytes.into())?
        {
            self.encoded.push((index, encoded));
        }
        Ok(())
    }

    fn flush_shard(&mut self) -> Result<()> {
        self.flush_partial()?;
        if !self.encoded.is_empty() {
            self.codec
                .store(&[self.shard], std::mem::take(&mut self.encoded))?;
        }
        Ok(())
    }

    fn write(&mut self, mut pos: u64, mut bytes: &[u8]) -> Result<()> {
        let rows = self.codec.chunk_rows;
        let per_shard = self.codec.chunks_per_shard();
        let width = self.codec.array().fill_value().as_ne_bytes().len();
        let chunk_bytes = rows.checked_mul(width).ok_or_else(|| {
            PbzError::UnsupportedEncoding("inner chunk exceeds addressable memory".into())
        })?;

        while !bytes.is_empty() {
            let chunk = pos / rows as u64;
            let shard = chunk / per_shard;
            let index = (chunk % per_shard) as usize;
            let offset = (pos % rows as u64) as usize * width;

            // A gap can jump directly to a distant chunk or shard. Absent
            // entries in the shard index already read as fill.
            if shard != self.shard {
                self.flush_shard()?;
                self.shard = shard;
            } else if self.partial.as_ref().is_some_and(|(i, _)| *i != index) {
                self.flush_partial()?;
            }

            let consumed = if offset == 0 && bytes.len() >= chunk_bytes {
                // Borrow complete chunks in place. Limit each parallel batch
                // to the rest of this shard, even for chromosome-sized inputs.
                let count = (bytes.len() / chunk_bytes).min(per_shard as usize - index);
                let n = count * chunk_bytes;
                let codec = &self.codec;
                let encoded = bytes[..n]
                    .par_chunks_exact(chunk_bytes)
                    .enumerate()
                    .map(|(i, chunk)| Ok(codec.encode(chunk.into())?.map(|v| (index + i, v))))
                    .collect::<Result<Vec<_>>>()?;
                self.encoded.extend(encoded.into_iter().flatten());
                n
            } else {
                let n = bytes.len().min(chunk_bytes - offset);
                let (_, buffer) = self.partial.get_or_insert_with(|| {
                    (
                        index,
                        self.codec.array().fill_value().as_ne_bytes().repeat(rows),
                    )
                });
                buffer[offset..offset + n].copy_from_slice(&bytes[..n]);
                if offset + n == chunk_bytes {
                    self.flush_partial()?;
                }
                n
            };
            bytes = &bytes[consumed..];
            pos += (consumed / width) as u64;
        }
        // A window ending exactly at a shard boundary has no next iteration
        // to trigger the flush. Surface storage errors in this call as well.
        if pos.is_multiple_of(rows as u64 * per_shard) {
            self.flush_shard()?;
        }
        Ok(())
    }
}
