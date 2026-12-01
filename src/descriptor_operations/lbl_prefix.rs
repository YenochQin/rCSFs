//! The manifest contract shared by the LBL splitter and matcher.
use super::{mapping, remap};
use crate::descriptor_dataset::DescriptorRows;
use anyhow::{Context, Result, ensure};
use arrow::datatypes::ToByteSlice;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

pub(super) const FORMAT: &str = "rcsfs.lbl-prefix.v1";

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetBinding {
    pub descriptor_sha256: String,
    pub header_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct BlockPrefix {
    pub source_block: usize,
    pub output_block: Option<usize>,
    pub rows: usize,
    pub parent_rows: usize,
    pub rows_sha256: String,
    pub prefix_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Layer {
    pub descriptor: String,
    pub header: String,
    pub maximum_orbitals: String,
    pub binding: DatasetBinding,
    pub blocks: Vec<BlockPrefix>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Manifest {
    pub format: String,
    pub source: DatasetBinding,
    pub source_peel: Vec<String>,
    pub layers: Vec<Layer>,
}

pub(super) fn digest(hash: &Sha256) -> String {
    format!("{:x}", hash.clone().finalize())
}

// Bind the exact header bytes used to validate the Parquet footer and payload.
pub(super) fn open_bound(path: &Path, header: &Path) -> Result<(DescriptorRows, DatasetBinding)> {
    let (reader, bytes) =
        DescriptorRows::open_with_header_bytes(path, header).with_context(|| {
            format!(
                "checking descriptor {} and header {}",
                path.display(),
                header.display()
            )
        })?;
    let binding = DatasetBinding {
        descriptor_sha256: reader.header().document["descriptor_sha256"]
            .as_str()
            .context("missing descriptor_sha256")?
            .to_owned(),
        header_sha256: format!("{:x}", Sha256::digest(bytes)),
    };
    Ok((reader, binding))
}

/// Validate the explicit block table and hash actual rows in the common source peel.
pub(super) fn verify_layer(
    reader: &mut DescriptorRows,
    peel: &[String],
    blocks: &[BlockPrefix],
) -> Result<()> {
    let indices = mapping(&reader.header().peel, peel)?;
    let mut output_block = 0;
    for (source_block, block) in blocks.iter().enumerate() {
        ensure!(
            block.source_block == source_block
                && block.parent_rows <= block.rows
                && block.output_block == (block.rows > 0).then_some(output_block),
            "invalid LBL block mapping in source block {source_block}"
        );
        if block.rows > 0 {
            ensure!(
                reader.header().block_lengths.get(output_block) == Some(&block.rows),
                "LBL block length differs in source block {source_block}"
            );
            output_block += 1;
        }
        let mut hash = Sha256::new();
        let mut rows = reader.read_rows(block.rows);
        for (length, expected) in [
            (block.parent_rows, &block.prefix_sha256),
            (block.rows - block.parent_rows, &block.rows_sha256),
        ] {
            for row in rows.by_ref().take(length) {
                let canonical = remap(&row?, &indices, 4 * peel.len() + 2);
                hash.update(canonical.to_byte_slice());
            }
            ensure!(
                digest(&hash) == *expected,
                "LBL order mismatch in source block {source_block}"
            );
        }
    }
    ensure!(
        output_block == reader.header().block_lengths.len()
            && reader.next_descriptor_row()?.is_none(),
        "unconsumed LBL blocks"
    );
    Ok(())
}
