//! Exercise the installed-style executable with no Python command available.
#![cfg(feature = "cli")]
use _rcsfs::complete_csf::CompleteCsfFile;
use serde_json::Value;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

const MODEL: &str = "inactive_core = 0\nreference_configuration = [\"1s(2,*)\"]\nactive_space = \"2s\"\nj_min = 0\nj_max = 0\nexcitations = 2\nthreads = 1\n";
const TRANSCRIPT: &str = "* ! Orbital order\n0\n1s(2,*)\n\n2s\n0,0\n2\nn\n";
fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}
fn invoke(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rcsfs"))
        .args(args)
        .current_dir(dir)
        .env("PATH", "")
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .output()
        .unwrap()
}
fn success(dir: &Path, args: &[&str]) -> Output {
    let output = invoke(dir, args);
    assert!(
        output.status.success(),
        "{args:?}: {}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    output
}
fn json(dir: &Path, args: &[&str]) -> Value {
    let output = success(dir, args);
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&output.stdout)))
}
fn prepare_descriptor(dir: &Path) {
    fs::write(dir.join("input.log"), TRANSCRIPT).unwrap();
    success(
        dir,
        &[
            "csfsgenerate",
            "--output",
            "features_descriptors.parquet",
            "--transcript",
            "input.log",
            "--threads",
            "1",
        ],
    );
}
fn restore(dir: &Path, descriptor: &str, header: &str, output: &str) -> Value {
    json(
        dir,
        &[
            "restore-csfs",
            "--descriptors",
            descriptor,
            "--header",
            header,
            "--output",
            output,
            "--json",
        ],
    )
}
#[test]
fn output_paths_accept_current_directory_and_reject_other_directories() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    fs::write(p.join("input.log"), TRANSCRIPT).unwrap();
    let absolute = p.join("absolute_descriptors.parquet");
    let canonical = p
        .canonicalize()
        .unwrap()
        .join("canonical_descriptors.parquet");
    for output in [
        "relative_descriptors.parquet",
        "./explicit_descriptors.parquet",
        absolute.to_str().unwrap(),
        canonical.to_str().unwrap(),
    ] {
        success(
            p,
            &[
                "csfsgenerate",
                "--output",
                output,
                "--transcript",
                "input.log",
                "--threads",
                "1",
            ],
        );
        assert!(p.join(output).is_file());
    }
    fs::create_dir(p.join("child")).unwrap();
    let outside = tempfile::tempdir().unwrap();
    let external = outside.path().join("outside_descriptors.parquet");
    for output in [
        "child/nested_descriptors.parquet",
        external.to_str().unwrap(),
    ] {
        let result = invoke(
            p,
            &[
                "csfsgenerate",
                "--output",
                output,
                "--transcript",
                "input.log",
            ],
        );
        assert!(!result.status.success());
        assert!(
            String::from_utf8_lossy(&result.stderr)
                .contains("output must name a file in the current directory")
        );
        assert!(!p.join(output).exists());
    }
}
#[test]
fn help_version_and_each_command_run_without_python() {
    let dir = tempfile::tempdir().unwrap();
    assert!(
        String::from_utf8(success(dir.path(), &["--version"]).stdout)
            .unwrap()
            .contains("native Rust")
    );
    for command in [
        "convert",
        "info",
        "csfsgenerate",
        "zero-first",
        "csfs-split",
        "match-csfs",
        "jsplit",
        "interacting",
        "restore-csfs",
    ] {
        success(dir.path(), &[command, "--help"]);
        success(dir.path(), &[command, "init-config"]);
    }
    let contents = fs::read_to_string(dir.path().join("rcsfs.toml")).unwrap();
    assert!(toml::from_str::<toml::Table>(&contents).unwrap().is_empty());
    success(dir.path(), &["csfsgenerate", "init-config"]);
    assert_eq!(
        contents,
        fs::read_to_string(dir.path().join("rcsfs.toml")).unwrap()
    );
}
#[test]

fn descriptor_roundtrip_preserves_states_headers_and_selected_rows() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    prepare_descriptor(p);
    let info = json(p, &["info", "features_descriptors.parquet", "--json"]);
    assert_eq!(info["num_rows"], 3);
    assert_eq!(info["key_value_metadata"]["descriptor_version"], "3");
    assert!(!p.join("input.c").exists());
    fs::write(p.join("restored.c"), "previous complete output").unwrap();
    restore(
        p,
        "features_descriptors.parquet",
        "features_header.toml",
        "restored.c",
    );
    let imported = json(
        p,
        &[
            "convert",
            "restored.c",
            "copy_descriptors.parquet",
            "--json",
        ],
    );
    assert_eq!(imported["block_lengths"], serde_json::json!([3]));
    restore(p, "copy_descriptors.parquet", "copy_header.toml", "copy.c");
    assert_eq!(
        CompleteCsfFile::parse_path(&p.join("restored.c")).unwrap(),
        CompleteCsfFile::parse_path(&p.join("copy.c")).unwrap()
    );
    let stats = json(
        p,
        &[
            "restore-csfs",
            "--descriptors",
            "features_descriptors.parquet",
            "--header",
            "features_header.toml",
            "--output",
            "selected.c",
            "--indices",
            "1",
            "--json",
        ],
    );
    assert_eq!(stats["record_count"], 1);
    assert_eq!(
        CompleteCsfFile::parse_path(&p.join("selected.c"))
            .unwrap()
            .records[0]
            .total_two_j,
        0
    );
}

#[test]
fn invalid_header_and_path_aliases_preserve_existing_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    prepare_descriptor(p);
    let before = fs::read(p.join("features_descriptors.parquet")).unwrap();
    let bad = invoke(
        p,
        &[
            "convert",
            "features_descriptors.parquet",
            "features_descriptors.parquet",
            "--json",
        ],
    );
    assert!(!bad.status.success());
    assert_eq!(
        before,
        fs::read(p.join("features_descriptors.parquet")).unwrap()
    );
    fs::write(p.join("saved.c"), "keep me").unwrap();
    let mut header = fs::read_to_string(p.join("features_header.toml")).unwrap();
    header.push_str("\n# changed header\n");
    fs::write(p.join("wrong.toml"), header).unwrap();
    let bad = invoke(
        p,
        &[
            "restore-csfs",
            "--descriptors",
            "features_descriptors.parquet",
            "--header",
            "wrong.toml",
            "--output",
            "saved.c",
            "--json",
        ],
    );
    assert!(!bad.status.success());
    assert_eq!(fs::read_to_string(p.join("saved.c")).unwrap(), "keep me");
    assert_eq!(
        serde_json::from_slice::<Value>(&bad.stdout).unwrap()["success"],
        false
    );
    assert!(!fs::read_dir(p).unwrap().any(|e| {
        e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("rcsfs-native-")
    }));
}
#[test]

fn generation_memory_disk_and_transcript_outputs_agree() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    fs::write(p.join("input.log"), TRANSCRIPT).unwrap();
    let baseline = json(
        p,
        &[
            "csfsgenerate",
            "--output",
            "memory_descriptors.parquet",
            "--transcript",
            "input.log",
            "--threads",
            "1",
            "--generation-storage",
            "memory",
            "--json",
        ],
    );
    fs::write(p.join("model.toml"), format!("[csfsgenerate]\n{MODEL}output = 'disk_descriptors.parquet'\ngeneration_storage = 'disk'\nmemory_budget_mib = 32\n")).unwrap();
    let disk = json(p, &["csfsgenerate", "-c", "model.toml", "--json"]);
    assert_eq!(baseline["record_count"], disk["record_count"]);
    assert_eq!(disk["record_count"], 3);
    assert!(!p.join("memory.c").exists() && !p.join("disk.c").exists());
    restore(
        p,
        "memory_descriptors.parquet",
        "memory_header.toml",
        "expected.c",
    );
    restore(
        p,
        "disk_descriptors.parquet",
        "disk_header.toml",
        "actual.c",
    );
    assert_eq!(
        fs::read(p.join("expected.c")).unwrap(),
        fs::read(p.join("actual.c")).unwrap()
    );
}

#[test]
fn estimate_creates_no_outputs_and_cli_overrides_config() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    fs::write(
        p.join("model.toml"),
        format!("[csfsgenerate]\n{MODEL}output = 'unused_descriptors.parquet'\ngeneration_storage = 'disk'\n"),
    )
    .unwrap();
    let stats = json(
        p,
        &[
            "csfsgenerate",
            "-c",
            "model.toml",
            "--estimate-only",
            "--json",
            "--threads",
            "2",
        ],
    );
    assert_eq!(stats["estimate_only"], true);
    assert!(stats["pre_deduplication_records"].as_u64().unwrap() > 0);
    // An estimate writes only its run log, never calculation artifacts.
    assert_eq!(fs::read_dir(p).unwrap().count(), 2);
    assert!(p.join("rcsfs.log").is_file());
    success(
        p,
        &[
            "csfsgenerate",
            "--output",
            "chosen_descriptors.parquet",
            "-c",
            "model.toml",
            "--generation-storage",
            "memory",
        ],
    );
    assert!(p.join("chosen_descriptors.parquet").exists());
    assert!(!p.join("unused_descriptors.parquet").exists());
}
#[test]
fn batch_generation_split_uses_conf_naming_and_writes_log() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    fs::write(p.join("model.toml"), format!("conf = 'helium'\n[csfsgenerate]\nas = 2\n{MODEL}\n[csfs-split.active_spaces]\nAS1 = '1s'\n")).unwrap();
    success(p, &["-c", "model.toml"]);
    assert!(p.join("helium_as2raw_desc.parquet").exists());
    assert!(p.join("helium_as1raw_desc.parquet").exists());
    let log = fs::read_to_string(p.join("rcsfs_helium.log")).unwrap();
    let records: Vec<Value> = log
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(records.last().unwrap()["event"], "complete");
    assert_eq!(
        json(p, &["info", "helium_as1raw_desc.parquet", "--json"])["num_rows"],
        1
    );
}
#[test]
fn batch_is_validated_before_any_generation() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    fs::write(p.join("bad.toml"), format!("[[csfsgenerate]]\n{MODEL}output = 'same_descriptors.parquet'\n[[csfsgenerate]]\n{MODEL}output = 'same_descriptors.parquet'\n")).unwrap();
    let bad = invoke(p, &["-c", "bad.toml"]);
    assert_eq!(bad.status.code(), Some(2));
    assert_eq!(fs::read_dir(p).unwrap().count(), 1);
    fs::write(
        p.join("bad.toml"),
        format!("[csfsgenerate]\n{MODEL}output = 'out.c'\n[gen-descriptors]\nunknown = true\n"),
    )
    .unwrap();
    let bad = invoke(p, &["-c", "bad.toml"]);
    assert_eq!(bad.status.code(), Some(2));
    assert!(!p.join("out.c").exists());
}
#[test]
fn continuation_lists_are_merged_in_disk_mode() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let list = "reference_configuration = ['1s(2,*)']\nactive_space = '2s'\nj_min = 0\nj_max = 0\nexcitations = 2\n";
    fs::write(p.join("model.toml"), format!("[csfsgenerate]\ninactive_core = 0\nthreads = 1\noutput = 'union_descriptors.parquet'\n[[csfsgenerate.lists]]\n{list}[[csfsgenerate.lists]]\n{list}")).unwrap();
    let stats = json(p, &["csfsgenerate", "-c", "model.toml", "--json"]);
    assert!(stats["duplicate_count"].as_u64().unwrap() > 0);
    assert_eq!(
        stats["generated_count"].as_u64().unwrap(),
        stats["record_count"].as_u64().unwrap() * 2
    );
    assert_eq!(
        stats["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|block| block["record_count"].as_u64().unwrap())
            .sum::<u64>(),
        stats["record_count"].as_u64().unwrap()
    );
}

#[test]
fn human_console_is_concise_and_full_details_are_logged() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let source = fs::read_to_string(fixture("descriptor_multiblock.c")).unwrap();
    let lines: Vec<_> = source.lines().collect();
    let text = format!(
        "{}\n{}",
        lines[..5].join("\n"),
        format!("{}\n", lines[5..8].join("\n")).repeat(1234)
    );
    fs::write(p.join("many.c"), text).unwrap();
    let converted = success(p, &["convert", "many.c", "many.parquet"]);
    let stdout = String::from_utf8(converted.stdout).unwrap();
    let stderr = String::from_utf8(converted.stderr).unwrap();
    assert!(stdout.contains("1,234"), "{stdout}");
    assert!(stdout.contains("KB)"), "{stdout}");
    assert!(
        !stdout.contains("csf_count") && !stdout.contains("{"),
        "{stdout}"
    );
    assert_eq!(stderr.trim(), "Run log: rcsfs.log");
    let log = fs::read_to_string(p.join("rcsfs.log")).unwrap();
    let events: Vec<Value> = log
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(events.iter().any(|event| event["event"] == "step_start"));
    assert_eq!(
        events
            .iter()
            .find(|event| event["event"] == "result")
            .unwrap()["stats"]["record_count"],
        1234
    );
    assert_eq!(events.last().unwrap()["success"], true);
    let info = success(p, &["info", "many.parquet"]);
    let stdout = String::from_utf8(info.stdout).unwrap();
    assert!(
        stdout.contains("1,234") && stdout.contains("KB"),
        "{stdout}"
    );
    assert!(!stdout.contains("key_value_metadata"), "{stdout}");
    let result = json(p, &["info", "many.parquet", "--json"]);
    assert_eq!(result["num_rows"], 1234);
    assert_eq!(
        result["file_size"],
        fs::metadata(p.join("many.parquet")).unwrap().len()
    );
}

#[test]

fn malformed_import_reports_error_and_preserves_complete_output() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let mut source = fs::read_to_string(fixture("descriptor_multiblock.c")).unwrap();
    source.push_str("incomplete trailing record\n");
    fs::write(p.join("invalid.c"), source).unwrap();
    fs::write(p.join("out.parquet"), b"previous").unwrap();
    let bad = invoke(p, &["convert", "invalid.c", "out.parquet", "--json"]);
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("truncated CSF state line"));
    assert_eq!(fs::read(p.join("out.parquet")).unwrap(), b"previous");
    assert!(!p.join("out_header.toml").exists());
    let log = fs::read_to_string(p.join("rcsfs.log")).unwrap();
    let last: Value = serde_json::from_str(log.lines().last().unwrap()).unwrap();
    assert_eq!(last["success"], false);
}

#[test]
fn retired_csfg_command_and_batch_are_rejected_before_execution() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let help = success(p, &["--help"]);
    assert!(!String::from_utf8_lossy(&help.stdout).contains("csfggenerate"));
    assert_eq!(
        invoke(p, &["csfggenerate", "--help"]).status.code(),
        Some(2)
    );

    fs::write(
        p.join("old.toml"),
        format!("[csfsgenerate]\n{MODEL}[csfggenerate]\n"),
    )
    .unwrap();
    let result = invoke(p, &["-c", "old.toml"]);
    assert_eq!(result.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&result.stderr)
            .contains("unsupported config section: csfggenerate")
    );
    assert_eq!(fs::read_dir(p).unwrap().count(), 1);
}

#[test]

fn jsplit_copies_orbitals_and_accepts_config() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    success(
        p,
        &[
            "convert",
            fixture("descriptor_multiblock.c").to_str().unwrap(),
            "basis_descriptors.parquet",
        ],
    );
    fs::copy(fixture("multi_j.w"), p.join("basis.w")).unwrap();
    let stats = json(
        p,
        &[
            "jsplit",
            "basis_descriptors.parquet",
            "--prefix",
            "block",
            "--json",
        ],
    );
    let blocks = stats["outputs"].as_array().unwrap();
    assert_eq!(blocks.len(), 2);
    for block in blocks {
        assert_eq!(
            fs::read(p.join(block["w_file"].as_str().unwrap())).unwrap(),
            fs::read(fixture("multi_j.w")).unwrap()
        );
        assert_eq!(block["record_count"], 1);
    }
    fs::write(
        p.join("config.toml"),
        "[jsplit]\ninput_csf = 'basis_descriptors.parquet'\nprefix = 'nocopy'\ncopy_w = false\n",
    )
    .unwrap();
    let stats = json(p, &["jsplit", "-c", "config.toml", "--json"]);
    assert!(
        stats["outputs"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b["w_file"].is_null())
    );
}

#[test]

fn zero_first_and_interaction_use_shared_algorithms() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    for output in ["reference_descriptors.parquet", "full_descriptors.parquet"] {
        success(
            p,
            &[
                "convert",
                fixture("descriptor_multiblock.c").to_str().unwrap(),
                output,
            ],
        );
    }
    let stats = json(
        p,
        &[
            "zero-first",
            "reference_descriptors.parquet",
            "full_descriptors.parquet",
            "zf_descriptors.parquet",
            "--json",
        ],
    );
    assert_eq!(stats["first_order_count"], 0);
    let blocks = stats["blocks"].as_array().unwrap();
    assert_eq!(blocks.len(), 2);
    assert!(blocks.iter().all(|block| block["zero_count"] == 1));
    assert!(!p.join("zf.c").exists());
    restore(p, "full_descriptors.parquet", "full_header.toml", "full.c");
    restore(p, "zf_descriptors.parquet", "zf_header.toml", "zf.c");
    let full = CompleteCsfFile::parse_path(&p.join("full.c")).unwrap();
    assert_eq!(full, CompleteCsfFile::parse_path(&p.join("zf.c")).unwrap());
    let stats = json(
        p,
        &[
            "interacting",
            "reference_descriptors.parquet",
            "full_descriptors.parquet",
            "-o",
            "selected_descriptors.parquet",
            "--threads",
            "1",
            "--json",
        ],
    );
    assert_eq!(stats["exact"], false);
    assert_eq!(stats["hamiltonian"], "dirac_coulomb");
    assert_eq!(stats["exact_reference_skipped"], 2);
}

#[test]
fn malformed_arguments_and_output_config_collision_are_errors() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    for args in [
        vec!["unknown"],
        vec!["jsplit", "missing.c", "--bad"],
        vec!["csfsgenerate", "--threads", "0"],
        vec![
            "gen-descriptors",
            "in.parquet",
            "out.parquet",
            "--header",
            "header.toml",
            "--descriptor-version",
            "1",
        ],
    ] {
        assert_eq!(invoke(p, &args).status.code(), Some(2), "{args:?}");
    }
    fs::write(
        p.join("model.toml"),
        format!("[csfsgenerate]\n{MODEL}output = 'model.toml'\n"),
    )
    .unwrap();
    let before = fs::read(p.join("model.toml")).unwrap();
    assert!(
        !invoke(p, &["csfsgenerate", "-c", "model.toml"])
            .status
            .success()
    );
    assert_eq!(before, fs::read(p.join("model.toml")).unwrap());
}
#[test]
fn interactive_generation_saves_reusable_configuration() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let mut child = Command::new(env!("CARGO_BIN_EXE_rcsfs"))
        .args([
            "csfsgenerate",
            "--output",
            "interactive_descriptors.parquet",
            "--threads",
            "1",
            "--json",
        ])
        .current_dir(p)
        .env("PATH", "")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"*\n0\n1s(2,*)\n\n2s\n0,0\n2\nn\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stats: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(stats["success"], true);
    success(
        p,
        &[
            "csfsgenerate",
            "--output",
            "repeat_descriptors.parquet",
            "-c",
        ],
    );
    restore(
        p,
        "interactive_descriptors.parquet",
        "interactive_header.toml",
        "interactive.c",
    );
    restore(
        p,
        "repeat_descriptors.parquet",
        "repeat_header.toml",
        "repeat.c",
    );
    assert_eq!(
        fs::read(p.join("interactive.c")).unwrap(),
        fs::read(p.join("repeat.c")).unwrap()
    );
}

fn lbl_source(dir: &Path, text: &Path) -> (PathBuf, PathBuf) {
    let input = dir.join("pool_desc.parquet");
    let header = dir.join("pool_header.toml");
    _rcsfs::descriptor_dataset::import_text(text, &input, &header).unwrap();
    (input, header)
}

#[test]
fn match_log_preserves_all_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let (source, header) = lbl_source(p, &fixture("lbl_interleaved.c"));
    fs::copy(source, p.join("next_desc.parquet")).unwrap();
    fs::copy(&header, p.join("next_header.toml")).unwrap();
    fs::copy(&header, p.join("explicit.toml")).unwrap();
    fs::write(p.join("manifest.json"), "{}").unwrap();

    for (input, extra) in [
        ("pool_desc.parquet", vec![]),
        ("next_desc.parquet", vec![]),
        ("pool_header.toml", vec![]),
        ("next_header.toml", vec![]),
        ("explicit.toml", vec!["--source-header", "explicit.toml"]),
        ("explicit.toml", vec!["--target-header", "explicit.toml"]),
        ("manifest.json", vec!["--manifest", "manifest.json"]),
    ] {
        let log = p.join("rcsfs.log");
        let input = p.join(input);
        let before = fs::read(&input).unwrap();
        fs::hard_link(&input, &log).unwrap();
        let mut args = vec![
            "match-csfs",
            "pool_desc.parquet",
            "next_desc.parquet",
            "--json",
        ];
        args.extend(extra);
        let result = invoke(p, &args);
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("run log conflicts with input"));
        assert_eq!(before, fs::read(input).unwrap());
        fs::remove_file(log).unwrap();
    }
}

#[test]
fn lbl_three_layers_preserve_explicit_block_prefixes() {
    use _rcsfs::descriptor_dataset::{DescriptorRows, header_path};
    use _rcsfs::descriptor_operations::match_indices;
    use sha2::{Digest, Sha256};

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let (input, header) = lbl_source(p, &fixture("lbl_interleaved.c"));
    // Nonalphabetical labels exercise declaration order in both TOML and the manifest.
    fs::write(p.join("split.toml"), "[csfs-split]\nsplit_csfs_parquet='pool_desc.parquet'\ncsfs_header='pool_header.toml'\nprefix='lbl'\n[csfs-split.active_spaces]\nZ='3s,3p'\nB='4s,4p'\nA='6s,6p'\n").unwrap();
    let result = json(p, &["csfs-split", "-c", "split.toml", "--json"]);
    let manifest: Value = serde_json::from_slice(
        &fs::read(p.join(result["prefix_manifest"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["format"], "rcsfs.lbl-prefix.v1");
    let file_hash = |path: &Path| format!("{:x}", Sha256::digest(fs::read(path).unwrap()));
    assert_eq!(manifest["source"]["descriptor_sha256"], file_hash(&input));
    assert_eq!(manifest["source"]["header_sha256"], file_hash(&header));

    // Independent source ordinals, including an inserted block and a second 1/2+ block.
    let expected = [
        vec![vec![1, 4], vec![], vec![7, 9], vec![10]],
        vec![vec![1, 4, 3], vec![5], vec![7, 9, 8], vec![10]],
        vec![vec![1, 4, 3, 0, 2], vec![5], vec![7, 9, 8, 6], vec![10]],
    ];
    let mut pool = DescriptorRows::open(&input, &header).unwrap();
    let mut pool_bytes = Vec::new();
    while let Some(row) = pool.next_descriptor_row().unwrap() {
        pool_bytes.push(row.values.into_iter().map(|v| v as u8).collect::<Vec<_>>());
    }
    for (i, blocks) in expected.iter().enumerate() {
        let layer = &manifest["layers"][i];
        let desc = p.join(layer["descriptor"].as_str().unwrap());
        let hdr = header_path(&desc).unwrap();
        assert_eq!(layer["binding"]["descriptor_sha256"], file_hash(&desc));
        assert_eq!(layer["binding"]["header_sha256"], file_hash(&hdr));
        let reader = DescriptorRows::open(&desc, &hdr).unwrap();
        assert_eq!(
            reader.header().block_lengths,
            blocks
                .iter()
                .map(Vec::len)
                .filter(|&n| n > 0)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            match_indices(&input, &header, &desc, &hdr, true).unwrap(),
            blocks
                .iter()
                .flatten()
                .map(|&n| Some(n as u64))
                .collect::<Vec<_>>()
        );
        let mut output_block = 0;
        for (source, rows) in blocks.iter().enumerate() {
            let rec = &layer["blocks"][source];
            assert_eq!(rec["source_block"], source);
            if rows.is_empty() {
                assert!(rec["output_block"].is_null());
            } else {
                assert_eq!(rec["output_block"], output_block);
                output_block += 1;
            }
            let parent = i
                .checked_sub(1)
                .map_or(&[][..], |j| expected[j][source].as_slice());
            assert_eq!(rec["rows"], rows.len());
            assert_eq!(rec["parent_rows"], parent.len());
            let row_hash = |ordinals: &[usize]| {
                let mut h = Sha256::new();
                for &ordinal in ordinals {
                    h.update(&pool_bytes[ordinal]);
                }
                format!("{:x}", h.finalize())
            };
            assert!(rows.starts_with(parent));
            assert_eq!(rec["rows_sha256"], row_hash(rows));
            assert_eq!(rec["prefix_sha256"], row_hash(parent));
        }
    }

    for i in 1..expected.len() {
        let source = manifest["layers"][i - 1]["descriptor"].as_str().unwrap();
        let target = manifest["layers"][i]["descriptor"].as_str().unwrap();
        let result = json(
            p,
            &[
                "match-csfs",
                source,
                target,
                "--manifest",
                "lblA_desc.lbl-prefix.json",
                "--json",
            ],
        );
        assert_eq!(result["format"], "rcsfs.basis-match.v1");
        assert_eq!(result["index_base"], 0);
        assert_eq!(result["method"], "lbl_prefix");
        assert_eq!(result["origin"], manifest["source"]);
        let blocks = result["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 4);
        let mut args = vec!["match-csfs", source, target, "--json"];
        let mut block_pairs = Vec::new();
        let mut old_offset = 0;
        let mut new_offset = 0;
        for (origin, block) in blocks.iter().enumerate() {
            let old = &expected[i - 1][origin];
            let new = &expected[i][origin];
            assert_eq!(block["origin_block"], origin);
            assert_eq!(block["target"]["start_row"], new_offset);
            assert_eq!(block["target"]["length"], new.len());
            assert_eq!(
                block["rows"],
                serde_json::json!({"kind":"prefix", "common_prefix_rows": old.len()})
            );
            if old.is_empty() {
                assert!(block["source"].is_null());
            } else {
                assert_eq!(block["source"]["start_row"], old_offset);
                assert_eq!(block["source"]["length"], old.len());
                block_pairs.push(format!(
                    "{}={}",
                    block["source"]["block_index"], block["target"]["block_index"]
                ));
            }
            old_offset += old.len();
            new_offset += new.len();
        }
        for pair in &block_pairs {
            args.extend(["--block", pair]);
        }
        let exact = json(p, &args);
        for (origin, block) in exact["blocks"].as_array().unwrap().iter().enumerate() {
            let old = expected[i - 1][origin].len();
            let new = expected[i][origin].len();
            assert_eq!(
                block["rows"],
                serde_json::json!({
                    "kind": "rows", "common": (0..old).map(|i| [i, i]).collect::<Vec<_>>(),
                    "added": (old..new).collect::<Vec<_>>(), "removed": [],
                })
            );
        }
    }

    let verify_manifest = |manifest: &Value| {
        fs::write(p.join("check.json"), serde_json::to_vec(manifest).unwrap()).unwrap();
        invoke(
            p,
            &[
                "match-csfs",
                "lblB_desc.parquet",
                "lblA_desc.parquet",
                "--manifest",
                "check.json",
                "--json",
            ],
        )
    };
    let mut corrupt = manifest.clone();
    corrupt["layers"][2]["blocks"][0]["prefix_sha256"] = Value::String("00".repeat(32));
    let rejected = verify_manifest(&corrupt);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("LBL order mismatch"));
    corrupt["layers"][2]["blocks"][0]["output_block"] = 2.into();
    let rejected = verify_manifest(&corrupt);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("invalid LBL block mapping"));

    // Reusing the same filenames for a single target replaces the three-layer binding.
    let single = json(
        p,
        &[
            "csfs-split",
            "pool_desc.parquet",
            "--header",
            "pool_header.toml",
            "--space",
            "A=6s,6p",
            "--prefix",
            "lbl",
            "--json",
        ],
    );
    let replacement: Value = serde_json::from_slice(
        &fs::read(p.join(single["prefix_manifest"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    assert_eq!(replacement["layers"].as_array().unwrap().len(), 1);
    let largest = p.join("lblA_desc.parquet");
    assert_ne!(
        manifest["layers"][2]["binding"]["descriptor_sha256"],
        file_hash(&largest)
    );
    let stale = verify_manifest(&manifest);
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("does not bind these adjacent"));
    assert_eq!(
        match_indices(
            &input,
            &header,
            &largest,
            &header_path(&largest).unwrap(),
            true
        )
        .unwrap(),
        (0..11).map(Some).collect::<Vec<_>>()
    );
}

#[test]
fn exact_basis_matching_preserves_coupling_and_marks_ambiguous_blocks() {
    use _rcsfs::descriptor_dataset::{header_path, select};
    use serde_json::json as value;

    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let (pool, header) = lbl_source(p, &fixture("descriptor_v3.c"));
    for (name, indices) in [("old.parquet", [0, 2]), ("new.parquet", [1, 2])] {
        let desc = p.join(name);
        select(
            &pool,
            &header,
            &desc,
            &header_path(&desc).unwrap(),
            &indices,
        )
        .unwrap();
    }
    let run = |args: &[&str]| {
        let mut cmd = vec!["match-csfs", "old.parquet", "new.parquet", "--json"];
        cmd.extend(args);
        json(p, &cmd)
    };
    let ambiguous = run(&[]);
    assert!(
        ambiguous["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b["rows"] == value!({"kind":"recompute", "reason":"ambiguous_block"}))
    );
    let exact = run(&["--block", "0=0", "--block", "1=1"]);
    assert_eq!(
        exact["blocks"][0]["rows"],
        value!({"kind":"rows", "common":[], "added":[0], "removed":[0]})
    );
    assert_eq!(
        exact["blocks"][1]["rows"],
        value!({"kind":"rows", "common":[[0,0]], "added":[], "removed":[]})
    );
}

#[test]
fn exact_basis_matching_recomputes_for_orbital_order_conflicts_and_duplicates() {
    use serde_json::json as value;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    lbl_source(p, &fixture("lbl_interleaved.c"));
    let text = fs::read_to_string(fixture("lbl_interleaved.c")).unwrap();
    for (name, changed, reason) in [
        (
            "reversed",
            text.replace("1s   2s", "2s   1s"),
            "incompatible_orbital_order",
        ),
        (
            "duplicate",
            text.replace("  5s ( 1)", "  3s ( 1)"),
            "duplicate_csf_identity",
        ),
    ] {
        let text_path = format!("{name}.c");
        let output = format!("{name}_desc.parquet");
        fs::write(p.join(&text_path), changed).unwrap();
        success(p, &["convert", &text_path, &output]);
        let result = json(
            p,
            &[
                "match-csfs",
                "pool_desc.parquet",
                &output,
                "--block",
                "0=0",
                "--block",
                "3=3",
                "--json",
            ],
        );
        assert_eq!(
            result["blocks"][0]["rows"],
            value!({"kind":"recompute", "reason":reason})
        );
        if name == "duplicate" {
            assert_eq!(result["blocks"][1]["rows"]["common"], value!([[0, 0]]));
        }
    }
}

#[test]
fn lbl_invalid_inputs_preserve_the_whole_batch() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    lbl_source(p, &fixture("lbl_interleaved.c"));
    let destinations = [
        "lblA_desc.parquet",
        "lblA_header.toml",
        "lblB_desc.parquet",
        "lblB_header.toml",
        "lblB_desc.lbl-prefix.json",
    ];
    for name in destinations {
        fs::write(p.join(name), name).unwrap();
    }
    let run = |space: &str, expected: &str| {
        let output = invoke(
            p,
            &[
                "csfs-split",
                "pool_desc.parquet",
                "--header",
                "pool_header.toml",
                "--space",
                "A=3s,3p",
                "--space",
                space,
                "--prefix",
                "lbl",
            ],
        );
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && error.contains(expected),
            "{error}"
        );
        for name in destinations {
            assert_eq!(fs::read_to_string(p.join(name)).unwrap(), name);
        }
    };
    run("B=6s", "non-nested");
    run("B=2s,6p", "non-nested");
    let text = fs::read_to_string(fixture("lbl_interleaved.c"))
        .unwrap()
        .replace("  5s ( 1)", "  3s ( 1)");
    fs::write(p.join("duplicate.c"), text).unwrap();
    fs::remove_file(p.join("pool_desc.parquet")).unwrap();
    fs::remove_file(p.join("pool_header.toml")).unwrap();
    lbl_source(p, &p.join("duplicate.c"));
    run("B=6s,6p", "duplicate CSF identity in source block 0");
}

#[test]
fn lbl_retains_distinct_couplings_and_allows_equal_layers() {
    use _rcsfs::descriptor_dataset::header_path;
    use _rcsfs::descriptor_operations::match_indices;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let (input, header) = lbl_source(p, &fixture("descriptor_v3.c"));
    let result = json(
        p,
        &[
            "csfs-split",
            "pool_desc.parquet",
            "--header",
            "pool_header.toml",
            "--space",
            "S=3s",
            "--space",
            "M=4s",
            "--space",
            "L=4s",
            "--json",
        ],
    );
    let manifest: Value = serde_json::from_slice(
        &fs::read(p.join(result["prefix_manifest"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    for layer in &manifest["layers"].as_array().unwrap()[1..] {
        let file = p.join(layer["descriptor"].as_str().unwrap());
        assert_eq!(
            match_indices(&input, &header, &file, &header_path(&file).unwrap(), true).unwrap(),
            [Some(0), Some(1), Some(2)]
        );
    }
    for block in manifest["layers"][2]["blocks"].as_array().unwrap() {
        assert_eq!(block["parent_rows"], block["rows"]);
        assert_eq!(block["prefix_sha256"], block["rows_sha256"]);
    }
}

#[test]
fn lbl_rejects_zero_first_partition_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    lbl_source(p, &fixture("lbl_interleaved.c"));
    success(
        p,
        &[
            "zero-first",
            "pool_desc.parquet",
            "pool_desc.parquet",
            "partition_desc.parquet",
        ],
    );
    let out = invoke(
        p,
        &[
            "csfs-split",
            "partition_desc.parquet",
            "--header",
            "partition_header.toml",
            "--space",
            "AS1=3s,3p",
        ],
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("zero-order counts"));
    for name in [
        "partitionAS1_desc.parquet",
        "partitionAS1_header.toml",
        "partitionAS1_desc.lbl-prefix.json",
    ] {
        assert!(!p.join(name).exists());
    }
}
