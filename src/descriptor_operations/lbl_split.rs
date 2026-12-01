//! Native csfs-split LBL ordering and its per-explicit-block provenance.
use super::lbl_prefix::{BlockPrefix, FORMAT, Layer, Manifest, digest, open_bound, verify_layer};
use super::{SpaceOutput, active_space_limits};
use crate::descriptor_dataset::{DatasetStats, DescriptorRows, PreparedDataset};
use anyhow::{Context, Result, ensure};
use arrow::datatypes::ToByteSlice;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};

pub(crate) fn manifest_path(largest: &Path) -> PathBuf {
    largest.with_extension("lbl-prefix.json")
}

fn split_block(
    source: &mut DescriptorRows,
    block: usize,
    first_layer: &[usize],
    outputs: &mut [SpaceOutput],
    staging: &Path,
) -> Result<Vec<(usize, String)>> {
    let mut buckets: Vec<Option<BufWriter<File>>> = (0..outputs.len()).map(|_| None).collect();
    let mut counts = vec![0; outputs.len()];
    let mut seen = HashSet::new();
    let width = source.header().layout().row_len();

    for row in source.read_rows(source.header().block_lengths[block]) {
        let row = row?;
        let bytes = row.to_byte_slice();
        ensure!(
            seen.insert(Sha256::digest(bytes)),
            "duplicate CSF identity in source block {block}"
        );
        let layer = row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(first_layer)
            .filter_map(|(slot, &first)| (slot[0] != 0).then_some(first))
            .max()
            .unwrap_or(0);
        if layer < outputs.len() {
            let bucket = match &mut buckets[layer] {
                Some(writer) => writer,
                empty => empty.insert(BufWriter::new(tempfile::tempfile_in(staging)?)),
            };
            bucket.write_all(bytes)?;
            counts[layer] += 1;
        }
    }
    drop(seen);
    let mut hash = Sha256::new();
    let mut cumulative = 0;
    let mut prefixes = Vec::with_capacity(outputs.len());
    let mut row = vec![0; width];
    let mut bytes = vec![0; width];
    for (layer, bucket) in buckets.into_iter().enumerate() {
        if let Some(bucket) = bucket {
            let mut file = bucket.into_inner()?;
            file.rewind()?;
            let mut reader = BufReader::new(file);
            for _ in 0..counts[layer] {
                reader.read_exact(&mut bytes)?;
                hash.update(&bytes);
                for (v, &byte) in row.iter_mut().zip(&bytes) {
                    *v = byte as i8;
                }
                for output in &mut outputs[layer..] {
                    output.push(&row, block)?;
                }
            }
        }
        cumulative += counts[layer];
        prefixes.push((cumulative, digest(&hash)));
    }
    Ok(prefixes)
}

/// The CLI owns the private staging directory and publishes these files as one batch.
pub(crate) fn split(
    input: &Path,
    header: &Path,
    targets: &[(PathBuf, PathBuf, String)],
    manifest: &Path,
) -> Result<Vec<DatasetStats>> {
    let (mut source, source_binding) = open_bound(input, header)?;
    ensure!(
        source.header().zero_order_counts()?.is_none(),
        "LBL split requires a full-interaction source without zero-order counts"
    );
    let peel = source.header().peel.clone();
    let mut previous = HashMap::new();
    let mut outputs = Vec::new();
    for (path, sidecar, space) in targets {
        let maxima = active_space_limits(space)
            .with_context(|| format!("invalid LBL target {}", path.display()))?;
        ensure!(
            previous
                .iter()
                .all(|(l, n)| maxima.get(l).is_some_and(|next| next >= n)),
            "non-nested LBL target {} ({space})",
            path.display()
        );
        outputs.push(SpaceOutput::new(
            source.header(),
            &maxima,
            path,
            sidecar,
            &[input, header],
            targets.len(),
        )?);
        previous = maxima;
    }
    let first_layer: Vec<_> = (0..peel.len())
        .map(|slot| {
            outputs
                .iter()
                .position(|out| out.retained[slot])
                .unwrap_or(outputs.len())
        })
        .collect();
    let staging = manifest.parent().context("missing LBL staging directory")?;
    let mut blocks: Vec<Vec<BlockPrefix>> = (0..targets.len()).map(|_| Vec::new()).collect();
    let mut next_block = vec![0; targets.len()];
    let empty_digest = digest(&Sha256::new());
    for source_block in 0..source.header().block_lengths.len() {
        let prefixes = split_block(
            &mut source,
            source_block,
            &first_layer,
            &mut outputs,
            staging,
        )?;
        let mut parent_rows = 0;
        let mut prefix_sha256 = empty_digest.clone();
        for (layer, (rows, rows_sha256)) in prefixes.into_iter().enumerate() {
            let output_block = (rows > 0).then(|| {
                let index = next_block[layer];
                next_block[layer] += 1;
                index
            });
            blocks[layer].push(BlockPrefix {
                source_block,
                output_block,
                rows,
                parent_rows,
                prefix_sha256,
                rows_sha256: rows_sha256.clone(),
            });
            parent_rows = rows;
            prefix_sha256 = rows_sha256;
        }
    }
    ensure!(
        source.next_descriptor_row()?.is_none(),
        "unconsumed LBL source rows"
    );
    let ready = outputs
        .into_iter()
        .map(|out| out.writer.prepare())
        .collect::<Result<_>>()?;
    let stats = PreparedDataset::publish_all(ready)?;
    let mut layers = Vec::new();
    for ((path, sidecar, space), blocks) in targets.iter().zip(blocks) {
        let (mut reader, binding) = open_bound(path, sidecar)?;
        verify_layer(&mut reader, &peel, &blocks)
            .with_context(|| format!("checking LBL layer {}", path.display()))?;
        layers.push(Layer {
            descriptor: path
                .file_name()
                .and_then(|name| name.to_str())
                .context("missing LBL descriptor name")?
                .to_owned(),
            header: sidecar
                .file_name()
                .and_then(|name| name.to_str())
                .context("missing LBL header name")?
                .to_owned(),
            maximum_orbitals: space.clone(),
            binding,
            blocks,
        });
    }
    let artifact = Manifest {
        format: FORMAT.to_owned(),
        source: source_binding,
        source_peel: peel,
        layers,
    };
    serde_json::to_writer_pretty(File::create_new(manifest)?, &artifact)?;
    Ok(stats)
}
