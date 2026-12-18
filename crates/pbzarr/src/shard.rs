//! Shared sharding codec for full-shard imports and ordered writes.
use crate::{PbzError, Result};
use std::num::NonZeroU64;
use std::sync::Arc;
use zarrs::array::FillValue;
use zarrs::array::codec::{ShardingCodecConfiguration, ShardingIndexLocation};
use zarrs::array::data_type::uint64;
use zarrs::array::{
    Array, ArrayBytes, ArrayMetadata, ArrayShardedExt, ArrayToBytesCodecTraits,
    BytesRepresentation, CodecChain, CodecOptions,
};
use zarrs::storage::ReadableWritableListableStorageTraits;

type WritableArray = Array<dyn ReadableWritableListableStorageTraits>;

/// The inner and index codecs of a shard-aligned target, so a worker can
/// encode each inner chunk as its buffer closes and write the shard as the
/// sharding codec lays it out.
pub(crate) struct ShardCodec {
    array: Arc<WritableArray>,
    inner: CodecChain,
    index: CodecChain,
    index_location: ShardingIndexLocation,
    index_len: usize,
    /// `[rows]` or `[rows, columns]` of one inner chunk.
    inner_shape: Vec<NonZeroU64>,
    /// `[chunks along positions, (chunks along columns,) 2]`.
    index_shape: Vec<NonZeroU64>,
    pub(crate) chunk_rows: usize,
    pub(crate) chunk_cols: usize,
    /// Inner chunks per shard along the column axis; 1 for rank-1 tracks.
    pub(crate) col_chunks: u64,
    opts: CodecOptions,
}

impl ShardCodec {
    pub(crate) fn new(array: Arc<WritableArray>) -> Result<Self> {
        let err = |e: String| PbzError::Metadata(format!("sharding codec: {e}"));
        if !array.is_exclusively_sharded() {
            return Err(PbzError::UnsupportedEncoding(format!(
                "{} needs sharding as its only outer codec",
                array.path()
            )));
        }
        let ArrayMetadata::V3(meta) = array.metadata() else {
            return Err(err("expected zarr v3 metadata".into()));
        };
        let sharding = meta
            .codecs
            .iter()
            .find(|c| c.name() == "sharding_indexed")
            .ok_or_else(|| err("no sharding_indexed codec".into()))?;
        let ShardingCodecConfiguration::V1(config) = sharding
            .to_typed_configuration::<ShardingCodecConfiguration>()
            .map_err(|e| err(e.to_string()))?
        else {
            return Err(err("unsupported configuration version".into()));
        };
        let inner = CodecChain::from_metadata(&config.codecs).map_err(|e| err(e.to_string()))?;
        let index =
            CodecChain::from_metadata(&config.index_codecs).map_err(|e| err(e.to_string()))?;
        let inner_shape = array
            .effective_subchunk_shape()
            .ok_or_else(|| err("missing inner shape".into()))?
            .as_slice()
            .to_vec();
        let outer = array
            .chunk_shape(&vec![0; array.shape().len()])
            .map_err(|e| err(e.to_string()))?;
        let mut index_shape = Vec::with_capacity(inner_shape.len() + 1);
        for (extent, chunk) in outer.as_slice().iter().zip(&inner_shape) {
            if !extent.get().is_multiple_of(chunk.get()) {
                return Err(err("inner chunks must tile a shard".into()));
            }
            index_shape.push(NonZeroU64::new(extent.get() / chunk.get()).unwrap());
        }
        let col_chunks = index_shape.get(1).map_or(1, |n| n.get());
        index_shape.push(NonZeroU64::new(2).unwrap());
        let index_len = match index
            .encoded_representation(&index_shape, &uint64(), &FillValue::from(u64::MAX))
            .map_err(|e| err(e.to_string()))?
        {
            BytesRepresentation::FixedSize(n) => n as usize,
            other => return Err(err(format!("shard index is not fixed size: {other}"))),
        };
        Ok(Self {
            inner,
            index,
            index_location: config.index_location,
            index_len,
            array,
            chunk_rows: inner_shape[0].get() as usize,
            chunk_cols: inner_shape.get(1).map_or(1, |n| n.get() as usize),
            inner_shape,
            index_shape,
            col_chunks,
            opts: CodecOptions::default().with_concurrent_target(1),
        })
    }

    pub(crate) fn array(&self) -> &WritableArray {
        &self.array
    }

    pub(crate) fn chunks_per_shard(&self) -> u64 {
        self.index_shape[0].get()
    }

    pub(crate) fn encode(&self, bytes: ArrayBytes<'_>) -> Result<Option<Vec<u8>>> {
        let fill = self.array.fill_value();
        if bytes.is_fill_value(fill) {
            return Ok(None);
        }
        let encoded = self
            .inner
            .encode(
                bytes,
                &self.inner_shape,
                self.array.data_type(),
                fill,
                &self.opts,
            )
            .map_err(|e| PbzError::Store(format!("encode inner chunk: {e}")))?;
        // The compressor allocates for the uncompressed size; the shard
        // group keeps this until the shard is stored.
        let mut encoded = encoded.into_owned();
        encoded.shrink_to_fit();
        Ok(Some(encoded))
    }

    /// Store one complete shard. Entries are non-fill chunks previously
    /// encoded by this codec, indexed in C order within the shard.
    pub(crate) fn store(&self, indices: &[u64], chunks: Vec<(usize, Vec<u8>)>) -> Result<()> {
        let shard = self.assemble(chunks)?;
        // SAFETY: this array uses only the sharding codec. The chunks and index
        // were encoded using its own inner and index codecs respectively.
        unsafe {
            self.array
                .store_encoded_chunk(indices, zarrs::storage::Bytes::from(shard))
        }
        .map_err(|e| PbzError::Store(format!("write {}: {e}", self.array.path())))
    }

    /// Lays out encoded inner chunks in index order plus the shard index,
    /// the same bytes the sharding codec writes with C write order.
    fn assemble(&self, mut chunks: Vec<(usize, Vec<u8>)>) -> Result<Vec<u8>> {
        chunks.sort_unstable_by_key(|(i, _)| *i);
        let n_index: usize = self.index_shape.iter().map(|d| d.get() as usize).product();
        let mut index = vec![u64::MAX; n_index];
        let data_len: usize = chunks.iter().map(|(_, c)| c.len()).sum();
        let mut out = Vec::with_capacity(data_len + self.index_len);
        let base = match self.index_location {
            ShardingIndexLocation::Start => self.index_len,
            ShardingIndexLocation::End => 0,
        };
        if base > 0 {
            out.resize(base, 0);
        }
        for (i, chunk) in &chunks {
            index[2 * i] = out.len() as u64;
            index[2 * i + 1] = chunk.len() as u64;
            out.extend_from_slice(chunk);
        }
        drop(chunks);
        let raw: Vec<u8> = index.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let encoded = self
            .index
            .encode(
                ArrayBytes::from(raw),
                &self.index_shape,
                &uint64(),
                &FillValue::from(u64::MAX),
                &self.opts,
            )
            .map_err(|e| PbzError::Store(format!("encode shard index: {e}")))?;
        if encoded.len() != self.index_len {
            return Err(PbzError::Store("shard index size mismatch".into()));
        }
        match self.index_location {
            ShardingIndexLocation::Start => out[..self.index_len].copy_from_slice(&encoded),
            ShardingIndexLocation::End => out.extend_from_slice(&encoded),
        }
        Ok(out)
    }
}
