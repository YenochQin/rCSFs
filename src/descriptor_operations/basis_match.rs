//! Match descriptor identities before any angular or Hamiltonian data are considered.
use super::lbl_prefix::{self, DatasetBinding, Manifest, open_bound, verify_layer};
use super::{insert_identity, mapping, ordered_peel, remap};
use crate::descriptor_dataset::{DatasetHeader, DescriptorRow, DescriptorRows};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Full-pool ordinals in the actual row order of each selected descriptor.
pub struct PoolSelection<'a> {
    pub pool: (&'a Path, &'a Path),
    pub sha256: &'a str,
    pub source_indices: &'a [usize],
    pub target_indices: &'a [usize],
}

pub enum MatchMode<'a> {
    /// Supply explicit zero-based block pairs where symmetry alone is ambiguous.
    Exact { blocks: &'a [(usize, usize)] },
    /// Adjacent, byte-bound outputs of a single native csfs-split run.
    LblPrefix { manifest: &'a Path },
    /// Two selections with verified ordinals in one full pool.
    FullPool(PoolSelection<'a>),
}

#[derive(Clone, Copy, Serialize)]
pub struct BlockRange {
    pub block_index: usize,
    pub start_row: usize,
    pub length: usize,
}

#[derive(Clone, Copy)]
struct IndexedBlock {
    range: BlockRange,
    symmetry: (i8, i8),
}

fn indexed_blocks(header: &DatasetHeader) -> Vec<IndexedBlock> {
    header
        .indexed_blocks()
        .enumerate()
        .map(
            |(block_index, (start_row, length, two_j, parity))| IndexedBlock {
                range: BlockRange {
                    block_index,
                    start_row,
                    length,
                },
                symmetry: (two_j, parity),
            },
        )
        .collect()
}

#[derive(Serialize)]
pub struct OrbitalMapping {
    pub common_peel: Vec<String>,
    pub source_to_common: Vec<usize>,
    pub target_to_common: Vec<usize>,
}

impl OrbitalMapping {
    fn new(
        source: &DatasetHeader,
        target: &DatasetHeader,
        common_peel: Vec<String>,
    ) -> Result<Self> {
        Ok(Self {
            source_to_common: mapping(&source.peel, &common_peel)?,
            target_to_common: mapping(&target.peel, &common_peel)?,
            common_peel,
        })
    }
}

/// All row numbers here are zero-based and local to their indicated block.
#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BlockRows {
    /// The first m source and target rows match in place; the target tail is new.
    Prefix {
        common_prefix_rows: usize,
    },
    Rows {
        common: Vec<[usize; 2]>,
        added: Vec<usize>,
        removed: Vec<usize>,
    },
    Recompute {
        reason: &'static str,
    },
}

#[derive(Serialize)]
pub struct BlockMatch {
    pub source: Option<BlockRange>,
    pub target: Option<BlockRange>,
    pub origin_block: Option<usize>,
    pub two_j: i8,
    pub parity: i8,
    pub rows: BlockRows,
}

impl BlockMatch {
    fn new(source: Option<IndexedBlock>, target: Option<IndexedBlock>, rows: BlockRows) -> Self {
        let (two_j, parity) = target.or(source).expect("at least one block").symmetry;
        Self {
            source: source.map(|block| block.range),
            target: target.map(|block| block.range),
            origin_block: None,
            two_j,
            parity,
            rows,
        }
    }
}

#[derive(Serialize)]
pub struct BasisMatch {
    pub format: &'static str,
    pub index_base: u8,
    pub method: &'static str,
    pub source: DatasetBinding,
    pub target: DatasetBinding,
    pub origin: Option<DatasetBinding>,
    pub orbitals: Option<OrbitalMapping>,
    pub blocks: Vec<BlockMatch>,
}

fn compatible(source: &DatasetHeader, target: &DatasetHeader) -> Result<()> {
    ensure!(
        source.electron_count == target.electron_count,
        "CSF electron counts differ"
    );
    ensure!(
        source.core == target.core,
        "closed-core orbital tables differ"
    );
    ensure!(
        source.zero_order_counts()?.is_none() && target.zero_order_counts()?.is_none(),
        "CSF basis matching requires full interaction without zero-order counts"
    );
    Ok(())
}

/// Validate descriptor/header pairs and return their explicit block and row correspondence.
pub fn match_bases(
    source: (&Path, &Path),
    target: (&Path, &Path),
    mode: MatchMode<'_>,
) -> Result<BasisMatch> {
    let (mut source, source_binding) = open_bound(source.0, source.1)?;
    let (mut target, target_binding) = open_bound(target.0, target.1)?;
    compatible(source.header(), target.header())?;
    let mut result = BasisMatch {
        format: "rcsfs.basis-match.v1",
        index_base: 0,
        method: "exact",
        source: source_binding,
        target: target_binding,
        origin: None,
        orbitals: None,
        blocks: Vec::new(),
    };
    match mode {
        MatchMode::Exact { blocks } => match_exact(&mut source, &mut target, blocks, &mut result)?,
        MatchMode::LblPrefix { manifest } => {
            match_prefix(&mut source, &mut target, manifest, &mut result)?;
        }
        MatchMode::FullPool(selection) => {
            match_pool(&mut source, &mut target, selection, &mut result)?;
        }
    }
    Ok(result)
}

fn match_prefix(
    source: &mut DescriptorRows,
    target: &mut DescriptorRows,
    path: &Path,
    result: &mut BasisMatch,
) -> Result<()> {
    let manifest: Manifest = serde_json::from_reader(BufReader::new(File::open(path)?))
        .with_context(|| format!("invalid LBL manifest {}", path.display()))?;
    ensure!(
        manifest.format == lbl_prefix::FORMAT,
        "unsupported LBL manifest format"
    );
    let mut adjacent = manifest
        .layers
        .windows(2)
        .filter(|pair| pair[0].binding == result.source && pair[1].binding == result.target);
    let pair = adjacent
        .next()
        .context("LBL manifest does not bind these adjacent source and target layers")?;
    ensure!(adjacent.next().is_none(), "ambiguous adjacent LBL layers");
    ensure!(
        pair[0].blocks.len() == pair[1].blocks.len(),
        "different LBL source block tables"
    );
    let mut peel = HashSet::new();
    for orbital in &manifest.source_peel {
        let orbital = orbital.parse::<crate::configuration_generation::Subshell>()?;
        ensure!(peel.insert(orbital), "duplicate LBL source orbital");
    }
    ensure!(
        source
            .header()
            .core
            .iter()
            .all(|orbital| !peel.contains(orbital)),
        "LBL source peel overlaps the closed core"
    );
    mapping(&source.header().peel, &target.header().peel)?;
    let orbitals = OrbitalMapping::new(
        source.header(),
        target.header(),
        manifest.source_peel.clone(),
    )?;
    let source_blocks = indexed_blocks(source.header());
    let target_blocks = indexed_blocks(target.header());
    verify_layer(source, &manifest.source_peel, &pair[0].blocks)
        .context("checking LBL source layer")?;
    verify_layer(target, &manifest.source_peel, &pair[1].blocks)
        .context("checking LBL target layer")?;

    for (parent, child) in pair[0].blocks.iter().zip(&pair[1].blocks) {
        ensure!(
            child.parent_rows == parent.rows && child.prefix_sha256 == parent.rows_sha256,
            "LBL prefix differs from its parent in source block {}",
            parent.source_block
        );
        let source = parent.output_block.map(|index| source_blocks[index]);
        let Some(target) = child.output_block.map(|index| target_blocks[index]) else {
            continue;
        };
        ensure!(
            source.is_none_or(|block| block.symmetry == target.symmetry),
            "LBL block symmetry changed in source block {}",
            parent.source_block
        );
        let mut block = BlockMatch::new(
            source,
            Some(target),
            BlockRows::Prefix {
                common_prefix_rows: child.parent_rows,
            },
        );
        block.origin_block = Some(child.source_block);
        result.blocks.push(block);
    }
    result.method = "lbl_prefix";
    result.origin = Some(manifest.source);
    result.orbitals = Some(orbitals);
    Ok(())
}

fn by_symmetry(blocks: &[IndexedBlock]) -> HashMap<(i8, i8), Vec<usize>> {
    let mut grouped = HashMap::<_, Vec<_>>::new();
    for block in blocks {
        grouped
            .entry(block.symmetry)
            .or_default()
            .push(block.range.block_index);
    }
    grouped
}

type RowIndex = HashMap<Vec<i8>, usize>;

fn scan_exact_block(
    reader: &mut DescriptorRows,
    length: usize,
    embedding: Option<(&[usize], usize)>,
) -> Result<Option<RowIndex>> {
    let mut identities = embedding.map(|_| HashMap::new());
    for (local, row) in reader.read_rows(length).enumerate() {
        let row = row?;
        if let Some(index) = &mut identities
            && let Some((indices, width)) = embedding
            && !insert_identity(index, remap(&row, indices, width), local)
        {
            identities = None;
        }
    }
    Ok(identities)
}

fn differences(
    source_len: usize,
    target_matches: impl IntoIterator<Item = Option<usize>>,
) -> BlockRows {
    let mut retained = vec![false; source_len];
    let mut common = Vec::new();
    let mut added = Vec::new();
    for (target, source) in target_matches.into_iter().enumerate() {
        if let Some(source) = source {
            retained[source] = true;
            common.push([source, target]);
        } else {
            added.push(target);
        }
    }
    let removed = retained
        .iter()
        .enumerate()
        .filter_map(|(row, kept)| (!kept).then_some(row))
        .collect();
    BlockRows::Rows {
        common,
        added,
        removed,
    }
}

fn one_sided(source: Option<IndexedBlock>, target: Option<IndexedBlock>) -> BlockRows {
    BlockRows::Rows {
        common: Vec::new(),
        added: (0..target.map_or(0, |block| block.range.length)).collect(),
        removed: (0..source.map_or(0, |block| block.range.length)).collect(),
    }
}

fn match_exact(
    source: &mut DescriptorRows,
    target: &mut DescriptorRows,
    explicit: &[(usize, usize)],
    result: &mut BasisMatch,
) -> Result<()> {
    let source_blocks = indexed_blocks(source.header());
    let target_blocks = indexed_blocks(target.header());
    let mut paired_source = vec![false; source_blocks.len()];
    let mut source_for_target = vec![None; target_blocks.len()];
    for &(s, t) in explicit {
        let old = source_blocks
            .get(s)
            .context("source block index out of range")?;
        let new = target_blocks
            .get(t)
            .context("target block index out of range")?;
        ensure!(
            old.symmetry == new.symmetry,
            "explicit block pair has different symmetries: {s}, {t}"
        );
        ensure!(
            !paired_source[s] && source_for_target[t].is_none(),
            "explicit block pairs must be one-to-one"
        );
        paired_source[s] = true;
        source_for_target[t] = Some(s);
    }
    let source_by_symmetry = by_symmetry(&source_blocks);
    let target_by_symmetry = by_symmetry(&target_blocks);
    for (symmetry, targets) in &target_by_symmetry {
        if let (Some([s]), [t]) = (
            source_by_symmetry.get(symmetry).map(Vec::as_slice),
            targets.as_slice(),
        ) {
            paired_source[*s] = true;
            source_for_target[*t] = Some(*s);
        }
    }

    // Reuse the same ordered V3 embedding as match_indices. A cycle cannot
    // establish identical coupling, so paired blocks use full computation.
    let orbitals = ordered_peel([source.header(), target.header()].into_iter())
        .ok()
        .map(|peel| OrbitalMapping::new(source.header(), target.header(), peel))
        .transpose()?;
    let source_embedding = orbitals.as_ref().map(|map| {
        (
            map.source_to_common.as_slice(),
            4 * map.common_peel.len() + 2,
        )
    });
    let target_embedding = orbitals.as_ref().map(|map| {
        (
            map.target_to_common.as_slice(),
            4 * map.common_peel.len() + 2,
        )
    });
    let mut source_rows = source_blocks
        .iter()
        .zip(&paired_source)
        .map(|(block, &paired)| {
            scan_exact_block(
                source,
                block.range.length,
                source_embedding.filter(|_| paired),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let unpaired_symmetries: HashSet<_> = source_blocks
        .iter()
        .zip(&paired_source)
        .filter_map(|(block, &paired)| (!paired).then_some(block.symmetry))
        .collect();
    let ambiguous: HashSet<_> = target_blocks
        .iter()
        .zip(&source_for_target)
        .filter_map(|(target, source)| {
            (source.is_none() && unpaired_symmetries.contains(&target.symmetry))
                .then_some(target.symmetry)
        })
        .collect();
    for (target_block, source_index) in target_blocks.into_iter().zip(source_for_target) {
        let target_rows = scan_exact_block(
            target,
            target_block.range.length,
            target_embedding.filter(|_| source_index.is_some()),
        )?;
        let source = source_index.map(|index| source_blocks[index]);
        let rows = match (source, target_rows) {
            (Some(_), _) if orbitals.is_none() => BlockRows::Recompute {
                reason: "incompatible_orbital_order",
            },
            (Some(source), Some(target_rows)) => {
                if let Some(source_rows) = source_rows[source.range.block_index].take() {
                    let mut matches = vec![None; target_block.range.length];
                    for (identity, target_position) in target_rows {
                        matches[target_position] = source_rows.get(&identity).copied();
                    }
                    differences(source.range.length, matches)
                } else {
                    BlockRows::Recompute {
                        reason: "duplicate_csf_identity",
                    }
                }
            }
            (Some(_), None) => BlockRows::Recompute {
                reason: "duplicate_csf_identity",
            },
            (None, _) if ambiguous.contains(&target_block.symmetry) => BlockRows::Recompute {
                reason: "ambiguous_block",
            },
            (None, _) => one_sided(None, Some(target_block)),
        };
        result
            .blocks
            .push(BlockMatch::new(source, Some(target_block), rows));
    }
    ensure!(
        source.next_descriptor_row()?.is_none() && target.next_descriptor_row()?.is_none(),
        "unconsumed CSF rows"
    );
    for source in source_blocks
        .into_iter()
        .filter(|block| !paired_source[block.range.block_index])
    {
        let rows = if ambiguous.contains(&source.symmetry) {
            BlockRows::Recompute {
                reason: "ambiguous_block",
            }
        } else {
            one_sided(Some(source), None)
        };
        result
            .blocks
            .push(BlockMatch::new(Some(source), None, rows));
    }
    result.orbitals = orbitals;
    Ok(())
}

struct SelectionRows {
    by_pool_row: HashMap<usize, DescriptorRow>,
    subset_to_pool: Vec<Option<usize>>,
    pool_to_subset: Vec<Option<usize>>,
}

impl SelectionRows {
    fn read(reader: &mut DescriptorRows, indices: &[usize], pool: &DatasetHeader) -> Result<Self> {
        ensure!(
            reader.header().row_count() == indices.len(),
            "selection index count differs from subset row count"
        );
        let subset_to_pool = vec![None; reader.header().block_lengths.len()];
        let orbital_map = mapping(&reader.header().peel, &pool.peel)?;
        let width = pool.layout().row_len();
        let pool_rows = pool.row_count();
        let mut by_pool_row = HashMap::with_capacity(indices.len());
        while let Some(mut row) = reader.next_descriptor_row()? {
            let index = indices[row.ordinal];
            ensure!(
                index < pool_rows,
                "full-pool CSF index {index} is out of range"
            );
            row.values = remap(&row.values, &orbital_map, width);
            ensure!(
                by_pool_row.insert(index, row).is_none(),
                "duplicate full-pool index {index}"
            );
        }
        Ok(Self {
            by_pool_row,
            subset_to_pool,
            pool_to_subset: vec![None; pool.block_lengths.len()],
        })
    }

    fn check_row(&mut self, pool_row: &DescriptorRow, side: &str) -> Result<bool> {
        let Some(subset) = self.by_pool_row.remove(&pool_row.ordinal) else {
            return Ok(false);
        };
        ensure!(
            subset.values == pool_row.values,
            "{side} subset row {} differs from full-pool row {}",
            subset.ordinal,
            pool_row.ordinal
        );
        let pool = pool_row.block_index;
        let block = subset.block_index;
        ensure!(
            *self.subset_to_pool[block].get_or_insert(pool) == pool
                && *self.pool_to_subset[pool].get_or_insert(block) == block,
            "{side} subset block {block} does not preserve full-pool block {pool}"
        );
        Ok(true)
    }
}

fn match_pool(
    source: &mut DescriptorRows,
    target: &mut DescriptorRows,
    selection: PoolSelection<'_>,
    result: &mut BasisMatch,
) -> Result<()> {
    let (mut pool, binding) = open_bound(selection.pool.0, selection.pool.1)?;
    ensure!(
        binding.descriptor_sha256 == selection.sha256,
        "indices belong to a different full pool"
    );
    compatible(source.header(), pool.header())?;
    let source_blocks = indexed_blocks(source.header());
    let target_blocks = indexed_blocks(target.header());
    let orbitals =
        OrbitalMapping::new(source.header(), target.header(), pool.header().peel.clone())?;
    let mut old = SelectionRows::read(source, selection.source_indices, pool.header())
        .context("checking source selection")?;
    let mut new = SelectionRows::read(target, selection.target_indices, pool.header())
        .context("checking target selection")?;
    let mut duplicates = vec![false; pool.header().block_lengths.len()];
    let mut identities = HashMap::new();
    let mut block = 0;
    while let Some(row) = pool.next_descriptor_row()? {
        if block != row.block_index {
            identities.clear();
            block = row.block_index;
        }
        let old_selected = old.check_row(&row, "source")?;
        let new_selected = new.check_row(&row, "target")?;
        if (old_selected || new_selected)
            && !insert_identity(&mut identities, row.values, row.ordinal)
        {
            duplicates[block] = true;
        }
    }
    ensure!(
        old.by_pool_row.is_empty() && new.by_pool_row.is_empty(),
        "unverified full-pool indices"
    );

    for target in &target_blocks {
        let pool_block =
            new.subset_to_pool[target.range.block_index].context("missing target pool block")?;
        let source = old.pool_to_subset[pool_block].map(|index| source_blocks[index]);
        let rows = if duplicates[pool_block] {
            BlockRows::Recompute {
                reason: "duplicate_csf_identity",
            }
        } else if let Some(source) = source {
            let source_rows =
                &selection.source_indices[source.range.start_row..][..source.range.length];
            let target_rows =
                &selection.target_indices[target.range.start_row..][..target.range.length];
            let positions: HashMap<_, _> = source_rows
                .iter()
                .enumerate()
                .map(|(local, &ordinal)| (ordinal, local))
                .collect();
            differences(
                source.range.length,
                target_rows.iter().map(|row| positions.get(row).copied()),
            )
        } else {
            one_sided(None, Some(*target))
        };
        let mut block = BlockMatch::new(source, Some(*target), rows);
        block.origin_block = Some(pool_block);
        result.blocks.push(block);
    }
    for source in source_blocks {
        let pool_block =
            old.subset_to_pool[source.range.block_index].context("missing source pool block")?;
        if new.pool_to_subset[pool_block].is_none() {
            let mut block = BlockMatch::new(Some(source), None, one_sided(Some(source), None));
            block.origin_block = Some(pool_block);
            result.blocks.push(block);
        }
    }
    result.method = "full_pool";
    result.origin = Some(binding);
    result.orbitals = Some(orbitals);
    Ok(())
}
