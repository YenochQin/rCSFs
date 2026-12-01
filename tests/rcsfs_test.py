import hashlib
from pathlib import Path
from typing import Literal

import pytest

import rcsfs
from rcsfs import (
    _rcsfs,
    convert_csfs,
    descriptor_header_path,
    generate_csfs_from_transcript,
    get_parquet_info,
    read_csfs,
    read_peel_subshells,
    restore_csfs_from_descriptors,
    select_csfs,
    select_interacting_csfs,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
E1_CC1AS1_TRANSCRIPT = FIXTURES_DIR / "e1_cc1as1.rcsfgenerate"


def test_retired_csfg_api_is_absent_from_package_and_extension() -> None:
    assert not hasattr(rcsfs, "CsfgGenerationStats")
    assert not hasattr(rcsfs, "generate_csfgs")
    assert not hasattr(_rcsfs, "generate_csfgs")


def test_end_to_end_public_python_api_defaults_to_v3(tmp_path: Path) -> None:
    source = FIXTURES_DIR / "descriptor_multiblock.c"
    output = tmp_path / "basis_descriptors.parquet"
    stats = convert_csfs(source, output)
    assert stats["record_count"] == 2
    header = Path(stats["header_file"])
    info = get_parquet_info(output)
    assert info["num_rows"] == 2
    assert info["num_columns"] == 4 * len(read_peel_subshells(header)) + 2
    assert "ZSTD" in info["compression"]
    assert info["key_value_metadata"]["descriptor_version"] == "3"
    assert info["key_value_metadata"]["channels_per_subshell"] == "4"
    selected = tmp_path / "selected_descriptors.parquet"
    select_csfs(output, selected, [1])
    restored = tmp_path / "restored.c"
    restore_csfs_from_descriptors(selected, descriptor_header_path(selected), restored)
    reimported = tmp_path / "reimported_descriptors.parquet"
    convert_csfs(restored, reimported)
    assert read_csfs(reimported)[1].equals(read_csfs(selected)[1])
    assert read_csfs(reimported)[0]["block_info"]["block_lengths"] == [1]


def test_match_pool_csfs_verifies_reordered_rows_and_explicit_blocks(
    tmp_path: Path,
) -> None:
    fixture = FIXTURES_DIR / "lbl_interleaved.c"
    pool = tmp_path / "pool_desc.parquet"
    convert_csfs(fixture, pool)
    digest = hashlib.sha256(pool.read_bytes()).hexdigest()
    text = fixture.read_text(encoding="utf-8")
    header, body = text.split("CSF(s):\n", 1)
    pool_rows = []
    for block in body.split(" *\n"):
        lines = block.splitlines(keepends=True)
        pool_rows.extend(
            "".join(lines[start : start + 3]) for start in range(0, len(lines), 3)
        )

    def write_subset(name: str, groups: list[list[int]]) -> Path:
        csf_text = tmp_path / f"{name}.c"
        csf_text.write_bytes(
            (
                header
                + "CSF(s):\n"
                + " *\n".join("".join(pool_rows[i] for i in group) for group in groups)
            ).encode()
        )
        subset = tmp_path / f"{name}_desc.parquet"
        convert_csfs(csf_text, subset)
        return subset

    source = write_subset("source", [[0, 1, 3], [7, 9], [10]])
    target = write_subset("target", [[10], [3, 4, 0], [5], [8]])
    old = [0, 1, 3, 7, 9, 10]
    new = [10, 3, 4, 0, 5, 8]
    result = rcsfs.match_pool_csfs(source, target, pool, old, new, pool_sha256=digest)
    assert result["method"] == "full_pool"
    assert [b["origin_block"] for b in result["blocks"]] == [3, 0, 1, 2]
    assert [b["rows"] for b in result["blocks"]] == [
        {"kind": "rows", "common": [[0, 0]], "added": [], "removed": []},
        {"kind": "rows", "common": [[2, 0], [0, 2]], "added": [1], "removed": [1]},
        {"kind": "rows", "common": [], "added": [0], "removed": []},
        {"kind": "rows", "common": [], "added": [0], "removed": [0, 1]},
    ]
    for block in result["blocks"]:
        source_range, target_range, rows = (
            block["source"],
            block["target"],
            block["rows"],
        )
        assert target_range is not None and rows["kind"] == "rows"
        if rows["common"]:
            assert source_range is not None
            for old_row, new_row in rows["common"]:
                assert (
                    old[source_range["start_row"] + old_row]
                    == new[target_range["start_row"] + new_row]
                )

    with pytest.raises(
        OSError, match="target subset row 2 differs from full-pool row 3"
    ):
        rcsfs.match_pool_csfs(
            source, target, pool, old, [10, 4, 3, 0, 5, 8], pool_sha256=digest
        )
    with pytest.raises(OSError, match="different full pool"):
        rcsfs.match_pool_csfs(source, target, pool, old, new, pool_sha256="0" * 64)
    with pytest.raises(OSError, match="duplicate full-pool index 4"):
        rcsfs.match_pool_csfs(
            source, target, pool, old, [10, 3, 4, 4, 5, 8], pool_sha256=digest
        )
    mixed = write_subset("mixed", [[0, 10]])
    with pytest.raises(OSError, match="does not preserve full-pool block"):
        rcsfs.match_pool_csfs(source, mixed, pool, old, [0, 10], pool_sha256=digest)


def _interaction_inputs(tmp_path: Path) -> tuple[Path, Path]:
    text = FIXTURES_DIR / "descriptor_multiblock.c"
    reference = tmp_path / "reference_descriptors.parquet"
    candidates = tmp_path / "candidates_descriptors.parquet"
    convert_csfs(text, reference)
    convert_csfs(text, candidates)
    return reference, candidates


@pytest.mark.parametrize("occupied_candidate", [False, True])
def test_interaction_keeps_closed_core_with_unoccupied_peel(
    tmp_path: Path, occupied_candidate: bool
) -> None:
    source = tmp_path / "core.c"
    source.write_bytes(
        b"Core subshells:\n  1s\nPeel subshells:\n  2s\nCSF(s):\n\n\n0+\n"
    )
    reference, candidates, output = (
        tmp_path / f"{name}.parquet" for name in ("ref", "pool", "out")
    )
    convert_csfs(source, reference)
    candidate_text = tmp_path / "pool.c"
    body = source.read_bytes()
    if occupied_candidate:
        body = body.replace(b"CSF(s):\n\n\n0+", b"CSF(s):\n  2s ( 2)\n\n        0+")
    candidate_text.write_bytes(body)
    convert_csfs(candidate_text, candidates)
    stats = select_interacting_csfs(reference, candidates, output)
    assert stats["output_count"] == 1
    _, rows = read_csfs(output)
    assert rows.drop("idx").row(0) == (0, 0, 1, 1, 1, 1)
    restored = tmp_path / "restored.c"
    restore_csfs_from_descriptors(output, descriptor_header_path(output), restored)
    assert restored.read_bytes() == source.read_bytes()


def test_select_interacting_csfs_public_api_is_explicitly_non_exact(
    tmp_path: Path,
) -> None:
    source, candidates = _interaction_inputs(tmp_path)
    output = tmp_path / "selected_descriptors.parquet"

    stats = select_interacting_csfs(source, candidates, output, num_workers=2)

    assert stats["exact"] is False
    assert stats["method"] == "structural_upper_bound"
    assert stats["hamiltonian"] == "dirac_coulomb"
    assert stats["block_count"] == 2
    assert stats["reference_count"] == 2
    assert stats["candidate_count"] == 2
    assert stats["exact_reference_skipped"] == 2
    assert stats["selected_count"] == 0
    assert stats["output_count"] == 2
    assert [block["parity"] for block in stats["blocks"]] == ["+", "-"]
    assert read_csfs(output)[1].equals(read_csfs(source)[1])

    with pytest.raises(FileExistsError):
        _ = select_interacting_csfs(source, candidates, output)


@pytest.mark.parametrize("num_workers", [0, -1, -(2**63), 2**64, 10**30])
def test_select_interacting_csfs_rejects_non_positive_workers(
    tmp_path: Path, num_workers: int
) -> None:
    """Every unusable worker count is a ``ValueError``, per the public API.

    Negative and oversized integers must not escape as ``OverflowError`` from
    the native argument conversion before the documented check runs.
    """
    source, candidates = _interaction_inputs(tmp_path)
    output = tmp_path / "selected_descriptors.parquet"

    with pytest.raises(ValueError):
        _ = select_interacting_csfs(source, candidates, output, num_workers=num_workers)
    assert not output.exists()


@pytest.mark.parametrize("num_workers", ["4", 1.5, object()])
def test_select_interacting_csfs_rejects_non_integer_workers(
    tmp_path: Path, num_workers: object
) -> None:
    source, candidates = _interaction_inputs(tmp_path)

    with pytest.raises(TypeError):
        _ = select_interacting_csfs(
            source,
            candidates,
            tmp_path / "selected_descriptors.parquet",
            num_workers=num_workers,  # pyright: ignore[reportArgumentType]
        )


def test_select_interacting_csfs_accepts_extended_candidate_peel_list(
    tmp_path: Path,
) -> None:
    """The reference peel list only has to be a prefix of the candidate's.

    This relaxation of GRASP's identical-peel-list rule lets one reference
    space be reused against a candidate space that appends correlation
    orbitals. The candidate header becomes the output header.
    """
    fixture = FIXTURES_DIR / "descriptor_multiblock.c"
    text = tmp_path / "extended.c"
    lines = fixture.read_text().splitlines()
    lines[3] += "   6s"
    text.write_text("\n".join(lines) + "\n")
    reference = tmp_path / "reference_descriptors.parquet"
    candidates = tmp_path / "candidates_descriptors.parquet"
    output = tmp_path / "selected_descriptors.parquet"
    convert_csfs(fixture, reference)
    convert_csfs(text, candidates)

    stats = select_interacting_csfs(reference, candidates, output, num_workers=2)
    assert stats["exact_reference_skipped"] == 2
    assert read_peel_subshells(descriptor_header_path(output)) == ["2s", "2p", "6s"]
    assert read_csfs(output)[1].equals(read_csfs(candidates)[1])


def test_select_interacting_csfs_requires_distinct_inputs(tmp_path: Path) -> None:
    """One file cannot serve as both reference and candidate."""
    shared, _ = _interaction_inputs(tmp_path)
    output = tmp_path / "selected_descriptors.parquet"

    with pytest.raises(ValueError, match="different files"):
        _ = select_interacting_csfs(shared, shared, output)
    assert not output.exists()


def test_generate_csfs_from_transcript_matches_registered_e1_cc1as1(
    tmp_path: Path,
) -> None:
    transcript = E1_CC1AS1_TRANSCRIPT.read_text()
    output_csf = tmp_path / "out_descriptors.parquet"

    stats = generate_csfs_from_transcript(transcript, output_csf)

    assert stats["success"] is True
    assert stats["output_file"] == str(output_csf)
    assert stats["record_count"] == 452_373
    assert stats["block_count"] == 7
    assert output_csf.exists()


def test_generate_csfs_from_transcript_reports_failure(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        generate_csfs_from_transcript(
            "not a valid transcript", tmp_path / "out_descriptors.parquet"
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("storage", ["disk", "memory"])
def test_maximum_principal_quantum_number_roundtrip(
    tmp_path: Path, storage: Literal["disk", "memory"]
) -> None:
    assert rcsfs.MAX_PRINCIPAL_QUANTUM_NUMBER == 30
    transcript = "* ! Orbital order\n0\n30n(1,*)\n*\n30n\n19,21\n0\nn\n"
    output = tmp_path / "basis_desc.parquet"
    stats = generate_csfs_from_transcript(
        transcript, output, threads=1, storage=storage
    )
    assert stats["record_count"] == 2
    header = descriptor_header_path(output)
    assert read_peel_subshells(header) == ["30n-", "30n"]
    text = tmp_path / "restored.c"
    restore_csfs_from_descriptors(output, header, text)
    restored = tmp_path / "restored_desc.parquet"
    convert_csfs(text, restored)
    assert read_csfs(output)[1].equals(read_csfs(restored)[1])


def test_generate_csfs_rejects_non_ascii_orbital_before_publication(
    tmp_path: Path,
) -> None:
    transcript = "* ! Orbital order\n0\n2δ(1,*)\n\n2s\n1,1\n0\nn\n"
    with pytest.raises(OSError, match="ASCII orbital letter"):
        generate_csfs_from_transcript(transcript, tmp_path / "basis_desc.parquet")
    assert not list(tmp_path.iterdir())
