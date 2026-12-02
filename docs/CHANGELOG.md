# 修改历史 (Changelog)

本文档记录 rCSFs 项目的重要修改和改进。

---

## [4.3.1] — 待发布

- `match-csfs` 在写运行日志前检查两侧描述符、配套 header 和前缀清单。日志与任一输入指向同一文件时，命令会报错退出，保留输入内容。

## [4.3.0]

- 原生 `csfs-split` 按声明顺序拆分嵌套活性空间，在每个显式块内保留上一层完整前缀，
  按源顺序追加新增行，逐层读回校验并生成带文件摘要的前缀清单。
- 新增 `match-csfs` 和 Python `match_pool_csfs`，校验相邻 LBL 层的前缀或 ML 子集的全池行号，
  输出统一的显式块定位、共同、新增及移除行映射。

- CSF 生成与 V3 描述符处理支持主量子数 `1 ≤ n ≤ 30`，Python 接口通过
  `rcsfs.MAX_PRINCIPAL_QUANTUM_NUMBER` 提供上限。
- Rust 的 `DescriptorRows` 通过 `header()` 借用已验证的头信息。需要取得所有权时，
  使用 `into_header()` 消耗读取器。直接访问 `reader.header` 的调用方需迁移。
- Rust 的 `InteractionMethod` 支持今后增加算法，其他 crate 中的 `match` 需处理通配分支。
- 参考组态和活性空间统一检查小写光谱轨道符号及量子数，用户输入的 `3f` 对所有核选择均报错。
  完整 CSF 输入也校验 core 和 peel 中的轨道，包括从未占据的壳层。
- Rust 调用方使用 `Orbital::try_new(n, l)` 构造轨道，通过 `n()`、`l()` 读取量子数。
  `CSFDescriptorGenerator::try_new` 和 `try_new_with_version` 在构造时校验 peel 表并返回 `Result`，
  分别替代原来的 `new` 和 `new_with_version`。

## [4.1.0] — 2026-11-22

- 所有 descriptor/header 输出保存最终 Parquet 的 SHA-256 及各显式块的物理 2J、宇称、零基起始行和长度。
  读取时核对双向绑定和块索引，旧 V3 文件需从原始输入重新生成。

## [4.0.0]

- Rust 按源行号恢复 V3 记录时保留已提供的块边界。修改内存 CSF 的中间耦合后，
  描述符编码使用更新后的值。逐行解析支持空占据行、空态行和 `0+` 表示的闭核记录。
- 唯一性回归测试逐项核对需要额外 `w` 标签的歧义态，并继续检查同一组态中的所有可编码态。
- 移除直接生成 CSFG 的 Rust 模块、Python 接口 `generate_csfgs`、CLI 命令 `csfggenerate` 和配套 TOML 配置。
  旧实现保存在 Git 标签 `v3.2.0`。

## [3.2.0]

- 默认描述符文件名改用 `_desc.parquet`。旧 `_descriptors.parquet` 输入仍可读取，
  两种命名共用同名的 `_header.toml` 规则。显式配置的输出文件名按原值写入。

- 生成、读取和转换统一使用 V3 描述符。每个轨道保存占据、物理 seniority、`2J+1`
  和累计 `2K+1`，全局列保存总 `2J+1` 和宇称。V1/V2 文件须从原始 CSF 文本或生成输入重建。
- 文本转换按完整耦合链解析留白，文本恢复按规范打印。Python 分组签名继续使用物理 `2J`，
  精确匹配和去重使用对齐到同一有序轨道表后的完整 V3 整数行。
- V3 header 要求 `header_info.electron_count`，表示包含满占据 core 在内的总电子数。
  描述符绑定最终 header 的字节哈希，并校验电子数、耦合链和显式分块。

## [3.1.0] - 2026-11-18

- 保留来源截断行数，拒绝非法角动量分母，支持筛选带空 peel 占据的闭核记录。
  生成及拆分遇到发布冲突时回滚本次文件。校准 Int8 输出容量估算，修正最终合并的
  输入字节数及基准的 scratch 和清理耗时统计。源码包包含发布自检使用的多块 CSF 夹具。

- Generate a bound V2 descriptor Parquet and header TOML by default. Disk
  generation writes the descriptor pair directly and estimates its space.
- Read, select, merge, match, partition and split CSFs through numerical
  descriptors. Preserve explicit block order and distinguish missing couplings
  from printed zeros.
- `interacting` streams candidate V2 rows against each reference block.
  `interacting` and `zero-first` validate and compare numeric channels directly,
  preserving physical seniority and the distinction between missing and zero.
- `zero-first` writes the ordered zero-order counts to the bound header's
  `block_info.zero_order_counts` field for use by suite MPI programs.
  `read_zero_order_counts` checks the descriptor schema and header binding and
  returns the partition without materializing CSF rows.
- Use `convert` or `convert_csfs` to import text and `restore-csfs` or
  `restore_csfs_from_descriptors` to export it. The old three-string Parquet
  format, `gen-descriptors` and generation output toggles have been removed.

- 移除专供 Fortran 使用的原生描述符 reader、C ABI、`descriptor-ffi` feature 及 `native-reader/` 独立构建入口；该读取库已由 grasp-atomic-suite 内置并独立维护。rCSFs 保留 `descriptor_transport` / `descriptor_schema` 格式契约，以及原有描述符生成、读取、解码和文本恢复功能。清理相应 CI、打包清单和文档入口。

- header 新增可选的 `header_info.electron_count`，表示包含满占据 core 在内的总电子数；磁盘生成直接从占据配置写出，内存生成、文本转换及 `read_csfs` 从原始头部与第一个完整 CSF 提取，保持旧 header 和无法推断电子数的文本输入兼容。描述符继续绑定包含该字段的最终 header 字节哈希；补充 core、分块、截断、CLI 发布、多列表及字段篡改的回归测试。

- 取消 `ci.yml` 的 push 自动触发，保留 pull request 检查和手动运行；`publish.yml` 继续仅由手动操作触发。

## [3.0.1] - 2026-11-10

本次准备并提交源码补丁版本；本次操作不发布 PyPI、crates.io 或 GitHub Release。

- 统一终端摘要排版：各命令用 `=` 分隔，标题和输出文件分组用 `-` 分隔，J/宇称表头使用 `-`/`+` 标记列边界；命令、分组及拆分产物之间统一留一个空行。

- 精简原生 CLI 终端输出：按命令显示关键数量、最终 J/宇称分布、拆分结果、输出路径和耗时；计数使用千位逗号，文件大小自动换算为 B/KB/MB/GB 等十进制单位。详细参数、资源统计和底层诊断追加到运行日志，告警与错误仍显示；单独子命令、估算和 CSFG 批处理统一记录日志。JSON 保留完整统计和原始数值；磁盘生成的终端 J 分布使用去重后的数量。

- 修复 Windows Python 测试中的运行时夹具：规范 CSF 显式写入 LF，TOML 路径正确转义，日志断言覆盖 LF/CRLF 原始配置。修正基准报告中嵌套 Windows 路径的分隔符规范化，并增加 Linux 上的 Windows 文本默认行为回归检查。

- 简化 CI：原生 Rust 测试同时构建 CLI，移除独立 CLI build 和默认 Python features 下的重复 Rust 测试；保留 Python 扩展构建及 Python API/CLI 测试，继续覆盖 Linux、Windows、macOS。

- 修复 Windows 磁盘生成预检：使用系统 API 查询用户可用字节和卷身份，正确合并同卷 scratch、staging、发布产物的空间需求；保留无法查询时显式选择 unchecked 的策略。Windows 硬链接检查复用卷和文件身份。
- 移除未使用且与 pytest 9.2 冲突的 pytest-speed，CI 与本地共享 test 依赖组（含打包测试必需的 Maturin），并在编译前检查 pytest 启动和测试导入。清理 Windows 测试的 unused_mut 警告。

- 修复 Windows 原生 CLI 输出目录检查：当前目录与目标父目录均规范化后比较，避免 verbatim 路径前缀导致误拒绝；测试夹具固定 LF，避免 Windows checkout 转换为 CRLF。

- GitHub Actions 整理为 `ci.yml`（Linux/Windows/macOS Rust 与 Python 编译测试）和 `publish.yml`（内置三平台构建、验证及可选发布）；移除独立 native/build workflow，保持手动发布及默认关闭上传。

- wheel 同时包含独立原生 Rust CLI 和 PyO3 库；移除 `rcsfs.cli`、Python console-script 入口及其配置/日志模块，保留全部 Python 库接口。安装后 `rcsfs` 和 `uv run rcsfs` 直接执行原生程序。
- 增加 PEP 517/660 混合构建后端：分别审计 CLI 与扩展，核对平台标签，合并 `.data/scripts` 并重建 RECORD；支持源码包重建和 editable 安装，同步发布工作流与归档/运行校验。
- CLI 测试迁移到真实原生进程，补充批次日志的工作目录、时间、合并参数和普通错误终态，并在批处理执行前拒绝空活动空间。文本输出样式和批次日志采用原生 CLI 的结构化格式。

## [3.0.0] - 2026-11-09

本次准备并提交源码版本，尚未发布 PyPI/GitHub Release。

### 兼容性变化

- 包主版本提升至 3.0.0：描述符仍采用 V2 的 `4M+2` 列布局，但 `v` 改为真实 seniority，数值存储改为 Int8。旧打印标签型或 Int32 描述符须重新生成。
- 新描述符必须带有 `seniority_encoding=physical`、`descriptor_dtype=int8` 和 `max_two_j=126`；恢复入口同时校验标识和实际列类型，拒绝静默转换。
- Rust 描述符行接口改用 `i8`，`decode_v2_into` 需要有序 Peel 轨道表以还原 seniority 打印策略。Python 函数调用参数保持兼容，输出列类型改变。

### 功能与验证

- 描述符数值缓冲、Arrow/Parquet 逻辑列、磁盘生成暂存段和去重载荷改为 Int8；量子数 2J/2K 统一限制为 0..126，转换前校验，保留 -1 缺省值与 ±1 宇称。新增 `descriptor_dtype=int8` 和 `max_two_j=126` 格式标识，旧 Int32 描述符需重新生成。记录计数、索引、运算暂存和 Parquet 物理 INT32 编码预算仍使用原宽类型。
- 描述符 `sub{i}_v` 改为真实 seniority，空/满壳层为 0；恢复 CSF 时查共享允许态表还原应打印的标签，保留原有态次序及规范文本。
- 新增 Python/Rust `seniority_to_printed_v` 转换函数。V2 列布局不变，Parquet 新增必需的 `seniority_encoding=physical`；旧打印标签型描述符需重新生成，相关模型输入应重新评估。
- 清理 Rust 核心的 11 条 Clippy 警告及 Python 绑定的一处冗余闭包：简化等价写法，以具名结构体表达多列表准备结果，并保留跨平台磁盘空间转换与乘法的溢出检查。
- 实现可独立安装的 Rust 原生 `rcsfs` CLI：使用 `--no-default-features --features cli` 构建，无需 Python 运行时；保留 Python 库和原有 Python CLI。
- 原生版接入生成、CSFG 分层、描述符、恢复、zero-first、活动空间/J 分割和相互作用上界筛选，新增 `convert`、`info` 和转录文件入口；支持 TOML 参数覆盖、批处理、配置模板、JSON 输出及批处理结果日志。
- 共享描述符恢复和 Parquet 元数据实现，隔离 PyO3 绑定；转换和划分的进度输出统一到 stderr，避免污染 CLI JSON。
- 增加无 Python 的可执行程序回归测试和独立的平台构建工作流，更新依赖许可清单与中英文 README 的实际安装/PATH 用法。

## [2.1.1] - 2026-10-30

本次为源码版本提交，尚未发布 2.1.1。

- CSFG 支持共享 `conf`、编号 `[[csfggenerate]]` 和 `[csfg-split.active_spaces]`，通过 Rust 直接生成完整分层 `.g/.l`；兼容 `csfs-split` 配置别名，提供输出冲突预检和全批次暂存。

## [2.1.0] - 2026-10-30

新增直接 CSFG 生成与源码分层；本次为源码版本提交，尚未发布 PyPI/GitHub Release。

### 生成模块目录与命名整理（2026-10-30）

- 将有关联的 CSF/CSFG 实现统一放入 `src/configuration_generation/`，以 `shared_generation/`、`csf_generation/`、`csfg_generation/` 区分共享算法及两套生成流程。
- 将 `pipeline.rs`、`plan.rs`、`writer.rs`、`states.rs` 等文件改为具体职责名称；将生成用 PyO3 绑定归入对应子目录，`mod.rs` 仅保留声明与导出。
- 保留 Rust `csf_generation`/`csf_generation::csfg` 兼容导出，Python 函数、命令和 TOML 契约不变；结构与路径映射见 [当时的源码布局](https://github.com/YenochQin/rCSFs/blob/v3.2.0/docs/GENERATION_SOURCE_LAYOUT.md)。

### 直接生成 GRASPG CSFG（2026-10-30）

- 新增 `rcsfs csfggenerate`、`[csfggenerate]` 与 `generate_csfgs(...)`，输出配套 `rcsfg.out/rlabel.out`。
- 在占据配置层规划五类代表项，验证展开覆盖后复用 Rust 角动量递归；保留 GRASPG 的轨道、块及标记前缀顺序。
- 首版支持共同连续相关空间的 S/SD 模型；现有完整 CSF 生成接口、V2 描述符和多列表语义保持不变。
- 新增小模型的原版格式 fixture、并行一致性、物理约束和输出发布测试；Gd 大模型的文件对照与计时见 [报告](benchmarks/csfg_gd_20261030.md)。
- 首版为内存路径，未提供复杂 VV/CV/CC 范围并集、任意径向限制或 SCF/RCI 物理验证。

### 更新 GitHub 托管 runner（2026-10-28）

- 将 macOS 构建从 `macos-14` 迁移到 `macos-15`，目标仍为 Apple Silicon。
- 将 Linux 构建、预检、产物汇总和发布任务统一迁移到 `ubuntu-24.04`。
- 保留 `windows-2022`、CPython 3.15 和 Linux `manylinux_2_28` wheel 目标；新 runner 的实际构建结果需由后续 CI 验证。

### 2.0.1 版本准备（2026-10-28）

- 将 Cargo 包版本、锁文件中的本包版本和 Python 版本回退值统一为 2.0.1。
- 更新中英文安装示例、发布指南和工作流版本提示，重新生成依赖许可汇总中的锁文件指纹。
- 此次只准备并推送源码版本；PyPI 与 GitHub Release 发布仍由独立流程执行。

### 移除描述符比较调试工具（2026-10-28）

- 删除 `scripts/compare_descriptor_outputs.py` 及其专用测试；描述符生成、恢复和对应回归测试保持不变。

### Python CLI、脚本与测试检查项修复（2026-10-28）

- 配置中的错误容器类型使用 `TypeError`，CLI 单命令与批处理入口均将其转换为退出码 2 的参数错误，保持原有用户提示。
- 日志使用 `datetime.UTC`，批处理回调通过 `functools.partial` 绑定当前命令参数。
- 整理导入与发布测试上下文管理器，补充非法 TOML 容器类型的 CLI 回归测试。
- 清理 `scripts/` 和 `tests/` 中剩余 40 条 Ruff 检查项；补充基准清单与描述符比较工具的输入类型测试，保留有效数据处理行为。

### Python 3.15 环境与绑定升级（2026-10-28）

- 将源码的 Python 下限、分类标签和类型检查目标调整为 3.15；本仓库使用独立 `.venv`，与 Tools 的环境分开同步。
- 升级 PyO3 至 0.30.1、pyo3-arrow 至 0.20.0，并配套升级 Arrow/Parquet 59，更新 Cargo 锁文件及依赖许可汇总。
- 将 Polars 下限提高到已验证的 2.1.0，修复旧版 Series 方法分派在 Python 3.15 下返回 `None` 的兼容问题；补充独立测试环境所需的 PyArrow 26 开发依赖。
- 构建与发布校验改为普通 `cp315-cp315` wheel，增加旧 ABI 和自由线程 ABI 的拒绝测试。
- 同步开发与发布说明；本次是未发布的迁移，发布前仍需递增包版本。

### 一次构建、双目标发布工作流（2026-10-21）

- `publish.yml` 统一为 Publish packages，PyPI 与 GitHub Release 两个选项默认关闭，Release 默认草稿。
- 两个上传任务复用本次运行中同一份已验证产物，各自依赖 prepare，互不阻塞。
- GitHub Release 自动使用本次运行和版本标签；移除需要手动 run_id 的独立草稿工作流。
- 保留来源、摘要和标签冲突检查；仅明确关闭 draft 时正式发布 GitHub Release。

### 1.3.2 发布准备（2026-10-21）

- 将 Cargo 包、锁文件中的本包版本及 Python 版本回退值同步为 1.3.2。
- 更新安装文档、发布指南和手动工作流的版本提示。
- 更新许可汇总的 Cargo.lock 指纹；第三方依赖版本及许可文本未改变。

### GitHub Release 草稿工作流（2026-10-21）

- 新增手动 `github-release.yml`，复用成功且未上传 PyPI 的演练产物，不重新构建。
- 核验运行来源、源码版本、归档摘要与平台集合；草稿记录源码提交和文件 SHA-256。
- 仅创建草稿，拒绝覆盖同名 Release 或指向不同提交的标签。

### 面向包使用者的安装说明（2026-10-21）

- 中英文 README 改为优先介绍 PyPI 安装、`pyproject.toml` 依赖声明和直接 CLI 调用。
- 快速开始使用用户自己的 CSF 文件路径；源码构建及工作区开发移至专门入口。
- 补充 uv 项目初始化、依赖管理和 CLI 运行示例；README 移除私有配套仓库及共享环境路径。

### 手动 PyPI 发布配置（2026-10-20）

- 新增仅手动触发的 `publish.yml`，限定 `main` 和源码中的准确版本号。
- 默认仅构建和校验；明确勾选 `publish` 后，才通过 `pypi` 环境使用 Trusted Publishing。
- 复用跨平台构建，汇总三个 wheel 和一份 Linux 源码包，拒绝缺失平台、混合版本和错误 ABI。
- 上传独立 job 仅使用本次运行中已验证的产物，不重新构建；未配置自动上传触发器。

### Windows 发布构建修复（2026-10-20）

- 将非 Unix 平台的 `process_cpu_millis` 回退函数设为 crate 内可见，与 Unix 分支一致，
  修复最终编码阶段导入该函数时出现的 Rust `E0603` 编译错误。
- Windows 的 CPU 计时仍返回 `None`；不改变 CSF 生成结果或文件格式。

### PyPI 发布准备（2026-10-20）

- 统一 Maturin 构建版本要求，补齐标准包元数据、项目链接和科学计算分类。
- 保持候选版本 1.3.1；将 Cargo.lock 纳入版本控制以固定发布依赖。
- 经维护者确认，将 MIT 模板遗留署名修正为 Yi (Yenoch) Qin，打包 GRASP MIT 来源声明。
- 汇总锁定 Rust 依赖的许可与署名，保留缺失许可文件的上游来源，检查汇总与 Cargo.lock 一致。
- 限定源码包内容，增加元数据、包清单、平台标签及实际 wheel 功能检查。
- 新增手动或专用检查分支触发、仅构建的 Linux/Windows/macOS 工作流及发布指南；未配置 PyPI 上传。
- 将四份缺少历史来源信息的报告排除出来源检查参数列表，保留其他检查，消除永久跳过项。

### 配置批处理运行日志（2026-10-09）

- `rcsfs -c FILE` 自动在运行目录追加 `rcsfs_{conf}.log`，无 `conf` 时使用
  `rcsfs.log`；重复运行保留旧记录，无需新增配置项。
- 保存原始 TOML、实际步骤参数、CLI 摘要/错误、完整返回统计、开始/结束时间、
  各步骤及总耗时、成功/失败/中断状态，保留 CSF 数量、AS 拆分数量和生成资源信息。
- 日志预检保护输入、输出及配置文件（含软/硬链接别名）；日志不可写时不启动处理。
- 补充实际生成/拆分、追加、JSON 终端输出、失败/中断、路径冲突和状态清理的回归验证。

### 共享 `conf` 与 AS 文件名连接符（2026-10-08）

- CSF 默认生成名、拆分输入推导和拆分输出统一在 `conf` 与 `as` 之间加入 `_`：
  `conf = "e1_cv1"` 对应 `e1_cv1_as0raw.c`、`e1_cv1_as6raw.parquet` 及配套 header。
- 兼容原有 `conf = "e1_cv1_"`，复用尾部 `_`，避免生成双下划线；显式文件名继续优先。
- 更新配置模板、使用示例，增加多次内存生成与 AS0–AS6 拆分的回归测试。

### J 块拆分默认覆盖输出（2026-10-07）

- `split_csfs_by_j`、原生 Python 绑定及 `rcsfs jsplit` 默认覆盖已有 `.c`
  和复制的 `.w` 输出，重复运行不再因已有生成文件而报 `FileExistsError`。
- Python `overwrite` 默认值与 `[jsplit]` 配置模板改为 `true`；仍支持显式
  `overwrite=False` / TOML `overwrite = false` 拒绝覆盖，`--overwrite` 保持兼容。
- 输出在输入完整校验、暂存完成后原子替换；输入及轨道源文件的别名保护保留。

### 磁盘生成描述符绑定源 header（2026-10-07）

- 磁盘生成的最终 V2 描述符自动记录 `source_header_sha256` 与
  `source_header_filename`，单参考列表和多列表合并均使用已写完的 header。
- `[csfsgenerate]` 的 `generate_descriptors = true` 可直接生成满足下游 ML
  哈希校验的描述符，无需再运行 `gen-descriptors`；描述符数值与行序不变。
- 配置了顶层 `conf` 时，省略 `descriptor` 默认输出 `{conf}_desc.parquet`；
  显式 TOML 路径或命令行参数仍优先。无需同时设置 `generate_parquet = true`。
- 补充磁盘/内存 CLI 发布、重复生成更新绑定、直接 API 与 header 改动拒绝的回归测试。

### J 块拆分边界校验修复（2026-10-07）

- 拒绝第二字符为 `*` 但不等于 `" *"` 的非规范分隔符，避免将非法块边界
  当作 CSF 记录内容发布。
- 保留文件发布失败的底层 I/O 错误类型，预检及发布时的文件冲突均映射为
  `FileExistsError`；异常分类不再依赖路径或系统错误信息中的文本。
- 在创建下一个输出文件前检查 10,000 块上限；补充文件冲突、部分发布及
  临时文件清理、`.w` 别名、统计字段和配置批处理的回归测试。

### 移除 V1 描述符（2026-10-07）

- 删除 V1 三字段编码器和归一化模块，所有 Rust/Python/CLI 描述符生成路径
  统一输出可逆 V2：每轨道四字段与两个全局字段，原始 `Int32`。
- 删除 Python `normalize` 参数、CLI `--normalize` 和 TOML `normalize` 键；
  `descriptor_version` 仅接受 `2`，旧版本请求明确提示从原始 CSF 重新生成。
- 交互式内存生成路径迁移到 V2。`read_csfs` 的耦合分组签名从 V2 派生，
  保留用于分组的接口；该签名不作为 CSF 唯一标识。
- 此次不引入 V2 特征归一化方案；下游调用者移除原 `normalize=False` 参数。

### J 块拆分（2026-01-21）

- 新增 `rcsfs jsplit` 命令（别名 `split-j`、`rasfsplit`）与 Python API
  `split_csfs_by_j(input_csf, output_dir=None, prefix=None, *, copy_w=True,
  overwrite=False)`，复刻 GRASP `rasfsplit.f90` 的 `.c` 文件拆分：把含多个
  `J^P` 对称块的 CSF 文件流式拆成每块一个单块文件，命名为
  `<prefix>_<2J>.c`（如 `J=4 → name_8.c`、`J=5/2 → name_5.c`、`J=0 →
  name_0.c`）。
- 输入同目录存在 `<stem>.w` 轨道文件时，默认随每个输出字节级复制一份
  （`name_8.c → name_8.w`）；文件缺失则跳过并在统计中记 `w_file: null`，
  `copy_w=False` / `--no-copy-w` 可关闭。`.m`/`.cm` 混合系数文件的拆分不在
  本库范围内。
- 单遍流式处理（逐行复制到每块的暂存 writer），内存与文件大小无关；所有
  输出暂存于目标目录并在全部写完后统一发布，默认拒绝覆盖已有文件
  （`overwrite=True` / `--overwrite` 替换）。块内记录 `2J^P` 必须一致，
  同一 `2J` 出现两个块时报错（两个块无法同时占用 `<prefix>_<2J>.c`，
  应先按宇称分文件）。
- CLI 输出遵循统一输出位置策略：最终文件写入调用目录，输入可在别处；
  `[jsplit]` TOML 表与 `init-config` 模板可用 `input_csf`、`prefix`、
  `copy_w`、`overwrite`、`json` 键。

### 活动空间子表配置（2026-10-06）

- 支持 `[csfs-split.active_spaces]` 中逐行填写 `AS0 = "1s"`、`AS1 = "2s"`
  等轨道范围，保留填写顺序、共享 `conf` 命名和命令行覆盖行为。
- 兼容原有 `active_spaces = ["AS1=2s", ...]` 数组及旧拆分命令别名，
  `init-config` 模板改用子表写法。

### CLI 输出与临时目录统一（2026-09-30）

- 所有 CLI 最终文件固定写入运行命令的当前目录，输出参数只接受当前目录中的文件名；
  输入文件仍可位于其他目录。`zero-first` 的默认输出也跟随运行目录。
- 移除 `output_dir` / `--output-dir`、`work_dir` / `--work-dir`、
  `keep_parquet` / `--keep-parquet`。所有临时目录建在当前目录，成功或失败后自动清理。

### 共享 `conf` 与 AS 层号命名（2026-09-30）

- `as = 0` 和拆分标签 `AS0` 表示未激发的 MR 空间，可生成和拆分
  `{conf}as0raw.c`；负数仍被拒绝。
- 配置含顶层 `conf` 时，拆分文件始终按 `{conf}asNraw.c` 命名，旧的 `prefix = "split"`
  不再产生 `splitASN.c`；无 `conf` 的旧配置仍可使用 `prefix`。
- 顶层 `conf` 与 `[csfsgenerate]` / `[[csfsgenerate]]` 中的 `as` 自动推导
  `{conf}as{as}raw.c` 及对应 Parquet/header；显式文件路径继续优先。
- `[csfs-split]` 自动读取最后一个生成表的 Parquet/header，并把 `AS1`、`AS2` 等
  输出命名为 `{conf}as1raw.c`、`{conf}as2raw.c`，写入运行命令的当前目录；
  仍可指定输入文件。

### 重复运行时覆盖输出（2026-09-29）

- CLI 的生成、拆分、描述符、恢复、零阶拆分与相互作用筛选命令重复运行时替换已有输出；
  `rcsfs -c` 也重新生成前序步骤的 Parquet，不复用旧结果。
- 已完成的单个文件在目标路径原子替换；多文件发布不是整体事务。
  `init-config` 仍保留现有 TOML 表，不覆盖已有配置。

### 多次 CSF 生成与独立 Parquet 输出（2026-09-29）

- 批量配置接受多个 `[[csfsgenerate]]` 表，按顺序生成各自的输出；重复的输出路径在
  运行前报错。它们与合并参考列表的 `[[csfsgenerate.lists]]` 含义不同。
- `generate_parquet = true` / `--generate-parquet` 单独导出 CSF Parquet 和 header，
  无需发布描述符。批量运行中的 `[csfs-split]` 引用前面生成的路径时自动启用该输出。

### 按配置表顺序运行多个命令（2026-09-29）

- `rcsfs -c rcsfs.toml` 按文件中的表顺序运行所有已配置命令；先验证配置，
  任一步失败就停止。生成与拆分连用时提前检查 Parquet 和 header 的配置衔接。
- `csfs-split` 在输入有效时自动创建 `output_dir`。

### CSF 生成命令配置模式（2026-09-29）

- `rcsfs csfsgenerate` 始终进入交互流程；成功后将本次输入与命令选项写入当前目录的
  `rcsfs.toml`，直接替换已有文件，不读取旧内容。
- `rcsfs csfsgenerate -c` 或 `--config` 读取当前目录的 `rcsfs.toml`；
  在选项后提供路径时读取指定文件。其他子命令仍按原规则自动读取当前目录配置。

### TOML 多列表 CSF 生成（2026-09-25）

- `[csfsgenerate]` 可用有序的 `[[csfsgenerate.lists]]` 提交多个独立参考列表；
  核与输出路径共享，各列表必须明确写出参考组态、活动空间、`2J` 范围和激发数。
  旧的单列表平铺配置继续可用，混用两种写法会报错。
- 多列表统一 Peel 列、逐组生成，并自动使用完整 V2 记录的精确去重；
  无描述符请求也使用磁盘流水线。估算与实际生成按同一组数、列宽和去重策略计算，
  闭核或电子总数不一致时拒绝合并。

### P4 并行 descriptor 编码与 CLI 安全发布（2026-09-23）

- Parquet descriptor 按列在 Rayon 工作线程编码，完成的列块由单一写入器按顺序
  追加到一个文件；每次只有一个行组在途，并在分配前为编码缓冲和列块预留内存。
  两遍参考差分检查逻辑 V2 行、schema、元数据以及 CSF 文本和 Parquet 行。
- 干净提交 `c91e51e` 的 8 线程测量：B1/B2 descriptor encode 墙钟
  1.526→0.395 / 0.727→0.176 秒，端到端 4.075→3.317 / 1.512→0.979 秒；
  新物理摘要、RSS 与资源峰值见[登记数据](benchmarks/README.md#registered-campaigns)。
- CLI 对每个完整产物用无覆盖 hard link 原子显现；跨卷先复制至目标旁私有临时文件。
  这不是五文件事务；后续发布失败时已完成的文件保留，错误报告列明成功路径与失败目标。
  维护测试覆盖竞争写入与跨卷回退。

### P4 评审修正与七相位复测（2026-09-23）

- segment IPC 的读取/解压现在单列为 `final_encoding_read`；最终编码共七个相位。基准
  harness 同时拒绝过大的正残差与负残差，后者表示相位重叠或重复计时。
- 每个 source batch 在 `FileReader::next()` 前按 segment 声明的最大行数预留；筛选出
  survivor 后先扩容同一 permit，再分配所选列和格式化记录。o1 单线程预算阶梯相应变为
  8 MiB 在生成批次拒绝，12–24 MiB 在 writer/source/final batch 拒绝，28 MiB 通过。
- descriptor 与 CSF Parquet 的 schema、properties、row-group 上限和 writer 内存模型集中到
  一个输出契约模块。两个 writer 都强制每个 row group 最多 8,192 行，使其受管内存预留
  有实际上界；维护测试验证 89,786 行输入产生多个且均不超限的 row group。
- 上述修正已在干净提交 `fbcf884` 上按 clean-source 门禁复测：尾部 B1/B2 由两遍路径的
  8.536/2.575 秒降到 3.422/1.209 秒（2.49×/2.13×），累计相对 `7ad18b1` 为
  3.53×/3.19×。descriptor encode 仍占尾部 45%/60%，支持继续投入并行列块编码。

### P4：单遍构建最终产物，取消描述符回读（2026-09-22）

- 新增 `build_final_outputs_from_segments`：只读一遍 segment，每行的整数直接进入
  descriptor Parquet，同一批行的解码/校验/格式化同时供 CSF 文本与 CSF Parquet 使用。
  旧路径是"写 descriptor Parquet → 回读解压 → 生成文本"，即每行被编码一次、解码一次、
  格式化一次且跨两遍磁盘 I/O；现在没有回读。
- 准备阶段（解码、校验、格式化）在 `threads` 指定的线程池中按批并行；descriptor
  Parquet 仍是单写者、CSF 文本仍是单笔，块分隔符与连续 `idx` 由按序的发布侧发出，
  因此批次与线程边界不可能把行放进错误的块。
- 该轮实现把筛选、准备和两个产物族的 encode/write 分开计时；后续评审又补上独立的
  `final_encoding_read`，形成当前七相位口径。分开计时是刻意的：prepare 的 CPU 是墙钟的
  数倍，encode 与 write 基本是单线程——不把“并行准备 + 串行编码”说成并行编码。
- 旧的两遍尾部保留为参考实现，并由新测试 `the_combined_final_pass_publishes_what_merge_and_restore_published`
  逐字节差分：descriptor Parquet 与 CSF 文本完全一致，CSF Parquet 按逻辑行一致（其
  row group 边界随批次划分，不属于契约）。该差分在实现过程中立即抓到过一个自造缺陷。
- 未实施并已在计划中标注：并行 Parquet 列编码、CLI staging→目的地的 rename 发布、
  部分发布失败的报告策略——都属 P4 的发布优化子步骤。其中并行编码的**能力已用探针
  验证**：`parquet` crate 提供 `ArrowRowGroupWriterFactory` + `ArrowColumnChunk::append_to_row_group`
  这条受支持的"多线程编码"路径（`temp/parquet_probe`），产物逻辑内容与 `ArrowWriter`
  一致、字节布局不同；先前"无受支持入口"的说法是错的，已在计划中更正。

历史计量使用干净树 `45618fc`、8 线程及默认的 `verified_unique`。原报告保存在 `5a6bf0e`。

- **撤回**先前的"尾部 2.36–2.47×"：当时的相位计时不含两个 writer 的 close/footer、文本
  flush、发布，也不含逐行筛选/收集与释放格式化字符串这两段随数据增长的工作（B1 的相位
  之和比调用墙钟少 1.6 秒）。`45618fc` 按六个相位计时（select、prepare、每个产物族的
  encode/write），并把 `setup`/`header_write` 也计入，相位之和与调用墙钟相差 1–6%；
  后续又发现 segment read/decompression 未单列，故当前实现改为七相位并要求重测。
- `45618fc` 的历史结果：尾部 B1 8.536 → 3.682 秒（**2.32×**）、B2 2.575 → 1.203 秒
  （**2.14×**）；端到端 B1 9.263 → 4.472 秒、B2 2.914 → 1.594 秒；累计相对基线
  `7ad18b1` 的 8 线程为 **3.22× / 3.03×**（开 zstd 时 2.97× / 2.85×）。这些数字已被
  2026-09-23 的计时与 row-group 修正降级为历史证据，不能代表当前代码。
- 发布内容未变：CSF 文本、descriptor 与 header 的 SHA-256 与修正前、与 `exact` 策略
  逐一相同；只有 CSF Parquet 的摘要随批次划分变化（row group 边界不属契约，其逻辑行由
  Rust 差分逐行比对）。该跨活动对照已由
  `tests/benchmark_reports_test.py::test_the_one_pass_tail_published_what_the_two_pass_tail_published`
  作为回归测试固定下来。
- 相位分离证实"并行准备 + 串行编码"：prepare 为 7.8× 并行度，encode 与 write 为 1.0×；
  descriptor encode 因此成为尾部最大单项（B1 1.369 秒 = 尾部的 37%），即未实施的并行
  Parquet 列块编码所指向的收益点。


### P2a/P6b：在 47e04ea 上用独立进程 harness 复测（2026-09-22）

- 补齐两项登记缺口：每个组合的**独立进程 RSS**（codec 实验）与 B1/B2 **四个发布产物的
  SHA-256 内容摘要**（P6b 差分）。codec 与 dedup 四份 JSON 均在干净树 `47e04ea` 重测，
  计时与 `bbcd714`/`3588df1` 轮在同机同扩展上一致（扩展字节相同：其间提交只改了文档、
  harness 与测试）。
- **内容差分证据**：B1/B2 上两种去重策略、两种 codec 的全部运行发布完全相同的字节，
  四个产物的 SHA-256 逐一相同，见[去重基准登记数据](benchmarks/README.md#registered-campaigns)。
  摘要跨 codec 也相同，印证 codec 只是存储选择。
- **RSS 结论（新）**：压缩 codec 的进程 RSS **更低**而不是更高（B1 250.6 → 230.0/234.4
  MiB，B2 395.3 → 346.6/338.3 MiB，中位数），受管内存不变；已验证路径的 RSS 不高于
  精确路径（B2 389.3 对 433.0 MiB）。
- **P2a 结论修订**：第一轮"zstd 优于 lz4"的依据（去重与合并两个解压点）随 P6b 消失。
  复测只剩合并一个解压点：B1 上 zstd 仍更快；B2 上 zstd 的中位数被一次 6.19 秒离群
  抬高，其预热与最快单次（3.23 / 3.315 秒）低于 lz4 的全部单次，但单次波动远大
  （极差 2.87 秒对 0.03 秒）。本机三样本不足以裁决 lz4/zstd，取舍留给目标机器；
  默认保持不压缩。
- P2a 的"峰值内存"验收项与 P6b 的"B1/B2 内容差分"验收项据此勾选；P6b 剩余未验收项
  只有"自动回退"的评审豁免。

### P2a/P6b 评审修正

- 基准的每个 warm-up 与测量组合改在独立 spawned process 中运行，使 `ru_maxrss`
  成为单次运行峰值；旧 codec/dedup 报告的 RSS 是共享进程高水位，已明确降级为不可比较，
  等待在干净提交上重测。
- 每次运行记录 CSF 文本、CSF Parquet、descriptor 和 header 的 SHA-256；exact 与
  verified-unique 的 B1/B2 登记只有文件长度、没有内容摘要，计划状态已改为待重测。
- `CsfGenerationEstimate` 补齐运行时已经返回的 `deduplication` 字段，入口注释不再声称
  默认执行 exact；不可达的自动回退要求保持未勾选，等待评审豁免或未来可达边界。
- 源码指纹不再跟随未跟踪符号链接，并拒绝 `git status` 警告、Git 探测失败及递归目录中
  的不可读对象，避免读取仓库外数据或把不完整源码误判为干净。

### P6b：去重快速路径的计量（2026-09-22）

- 干净树 `bbcd714`、8 线程、每组合预热 1 次测量 3 次：跳过精确去重链路后，B1
  13.747 → 9.287 秒（−32.4%），B2 4.832 → 2.971 秒（−38.5%）；节省全部落在去重阶段
  （B1 4.549 → 0.005 秒，B2 1.683 → 0.001 秒），生成/合并/还原三段不变。
- scratch 峰值减半（B1 2142.5 → 1073.3 MiB，B2 1001.9 → 506.1 MiB）；去重阶段的临时
  写入从 1069.8/496.0 MiB 降到 0.3/0.1 MiB（剩下的就是幸存位图本身）。
- 与 P2a 的 zstd segment 组合后，scratch 峰值降到 segment 量级：B1 12.0 MiB、B2
  4.5 MiB（相对 exact+none 分别减少 99.4% / 99.6%）——即 P2b 重述后的验收形态；代价是
  合并阶段的解压（B1 +5.4%、B2 +10.5% 端到端）。
- 每次运行两种策略的计数与发布文件长度一致；该版 harness 未记录内容摘要，因此 B1/B2
  的内容差分仍待新版 harness 重测，不能用文件长度代替内容相等。

### P6b：在已证明的内部路径跳过精确去重（2026-09-22）

- 磁盘生成默认走 `verified_unique`：内部生成器不会产出重复行（P6a 证明），因此幸存
  位图直接写满，**不再写根去重桶、也不再逐行比较**——每行因此少写两遍、少读两遍。
  仍然保留的是 merge 按发布顺序读取 segment 的一遍，那是发布本身需要的。
- 策略由构造决定而不是调用者选项：`RCSFS_DEDUPLICATION=exact` 只能请求"更慢、重新
  核对证明"的精确路径，方向是收紧。统计、估算与 CLI JSON 新增 `deduplication` 字段，
  因为两种零的含义不同：`verified_unique` 是构造为零，`exact` 是比较得出的零。
- 容量模型按策略计费：已验证路径不再预留根桶与递归桶（此前会为不存在的桶预留多达
  数倍的 scratch，从而拒绝本可以完成的作业）；assumption 列表写明所选策略。
- 差分：Rust 侧对同一 transcript 跑两条路径并逐字节比较 CSF 文本、descriptor 行、计数
  与块结构；重复 segment 的反例证明两条路径确实不同（精确路径删重复、已验证路径保留），
  从而说明快速路径的适用范围来自构造。Python 侧在注册 fixture 上做同样的逐字节差分，
  新版基准脚本在一次调用中同时跑两种策略并在四个发布产物的 SHA-256 不一致时拒绝写出
  报告；旧 B1/B2 报告在此改动前生成，需重测后才具备这项证据。

### P2a：压缩实验结论（2026-09-22）

- 干净树 `3588df1`、8 线程、每 codec 预热 1 次测量 3 次：segment 写入量 B1
  1073.0 MiB → 25.0 MiB（lz4）/ 11.7 MiB（zstd），B2 506.0 MiB → 8.2 / 4.5 MiB；
  scratch 峰值随之减半（B1 2142.5 → 1081.2 MiB，B2 1001.9 → 500.4 MiB），剩余部分
  全部是根去重桶。
- 端到端代价全部在读取侧：zstd 为 +4.2%（B1）/ +7.1%（B2），lz4 为 +16.7% / +23.1%
  （去重与合并阶段的解压 CPU）。生成阶段（写入侧）的墙钟与 CPU 三个 codec 基本相同，
  说明这些密集 Int32 载荷的压缩成本低于少写约 1 GiB 的收益。**zstd 优于 lz4**。
- 受管内存峰值与 codec 无关（B1 62.0 MiB、B2 130.4 MiB 三组完全相同），scratch 文件数
  也不变（B1 289、B2 274）。默认值保持不压缩；容量模型仍按未压缩计费。

### P2a：临时 segment 的 Arrow IPC codec 开关（2026-09-22）

- 新增 `RCSFS_SEGMENT_CODEC`（`none`/`lz4`/`zstd`）：临时 Arrow IPC segment 可选用
  Arrow 级压缩。默认仍为不压缩——压缩是待测量的决策，不是既定默认；`arrow-ipc` 的
  `lz4`/`zstd` feature 已启用，无法兑现的取值直接报错，而不是悄悄写未压缩文件却
  记录为已压缩。
- `segment_codec` 出现在生成统计、估算报告与 CLI JSON 中，基准脚本逐次运行核对
  扩展实际报告的 codec，不一致即失败——报告里写一个没真正启用的 codec 会让 P2a 的
  压缩比变成虚构。
- 容量模型继续按未压缩 segment 计费（新增一条 assumption 说明），因此开启压缩的运行
  仍落在估算上界之内，模型不会被单次测量的比例“调优”。
- 测试：Rust 侧验证每个 codec 都能到达写入器、能被读回、且确实压缩（`none` 与
  `lz4`/`zstd` 的字节数对比），以及 codec 不改变任何已发布字节（同一输入的 CSF 文本、
  descriptor 行、计数一致）；Python 侧覆盖默认值、编解码往返与非法取值的明确拒绝。

### 测试环境：pytest 必须加载工作树而不是已安装的 wheel（2026-09-22）

- `[tool.maturin] python-source = "."` 让仓库根目录本身就是包根，但裸 `pytest`
  脚本不会把当前目录放进 `sys.path`，于是 `import rcsfs` 解析到共享环境
  site-packages 里的 wheel——本仓库的测试因此一直在测"上次 `uv sync` 时"的代码，
  而不是工作树。实测：裸 `pytest` 加载 `graspkit-tools/.venv/.../rcsfs/_rcsfs*.so`，
  `python -m pytest` 才加载 `rCSFs/rcsfs/_rcsfs*.so`。
- 在 `[tool.pytest.ini_options]` 中固定 `pythonpath = ["."]`，使 CLAUDE.md 中
  "pytest 加载 in-tree 扩展"的说法真正成立；未刷新 in-tree 扩展时测试会立刻暴露，
  而不是悄悄通过。全套 Python 测试在修正后仍全部通过。

### P6a：内部生成路径的唯一性证明与穷举程序（2026-09-22）

- V2 唯一性论证保存在 `5a6bf0e`，证明内部生成路径
  （transcript → 占据枚举 → 固定组态生成 → V2 行编码）产出的行两两不同——跨配置由
  "枚举 key ⇔ 占据向量"与"行的 n 列就是占据向量"给出，配置内由"态表在 (2J, seniority)
  上单射"与"隐藏耦合由行唯一决定"给出。据此**精确去重在该路径上是空操作**。
- 决策：**P3 不适用**（不实施根桶并行化）；P2b 不为已证明无用的根桶格式投入；
  P6b 具备启动门槛，实施时保留精确去重作为未证明路径的安全网。生产路径在 P6b 落地前
  行为不变。
- 新增 `tests/p6a_uniqueness_test.rs`：用生产生成器与编码器对有界系统做穷举差分
  （单子壳层全部态表、1–4 子壳层耦合链、`FIRST`/隐藏耦合、仅占据不同、多参考），
  逐条比较原始生成 / 配置内去重 / 全 run 去重的内容与顺序，并把冲突记录作为反例报出；
  反面控制证明检查非空跑（同一配置排两次时报出 100 对重复，局部层一条都发现不了）。
- 新增 `tests/p6a_disk_uniqueness_test.py`：注册 fixture `o1_cc1as1`（89,786 条，奇总 2J）
  与 `e1_cc1as1`（452,373 条，偶总 2J）完整走磁盘路径，断言 `duplicate_count == 0`、
  产物行数与生成数一致、P5a 计数等于实际产出。
- 新增 `states.rs` 维护测试：穷举全部可达 `2j_max` 与电子数，断言每张态表的
  `(2J, seniority)` 两两不同，并钉住支持的 `(2j, 电子/空穴占据)` 集合——新增态表会让
  它失败，逼使唯一性论证被重新审视。

### 第五轮评审修正：未跟踪目录与身份类型（2026-09-22）

- 修正未跟踪目录内改动不被指纹察觉的缺陷：`git status` 默认把一个未跟踪目录折叠成
  一行 `?? dir/`，其内容变化既不改变条目也不改变指纹，`--allow-dirty-source` 下的
  运行中漂移因此会被错误接受。现在使用 `--untracked-files=all` 逐文件列出；即使
  仍收到目录条目也**递归哈希**而不是写入固定占位符，无法读取的路径直接拒绝登记
  （固定占位符会让两棵不同的树得到相同指纹）。回归测试使用真实临时 git 仓库，并
  验证过它在旧实现下失败（条目为 `newdir/` 而非 `newdir/a.rs`）。
- `source identity` 改为 `GitIdentity`/`ExtensionIdentity`/`SourceIdentity` 三个
  TypedDict，完整性关键字段（commit/tree/dirty/fingerprint/扩展哈希）有类型可查，
  不再以嵌套 `dict[str, Any]` 传递。
- `_run_git` 与 `_run_git_raw` 合并为一个带 `raw` 开关的函数。
- 修正 `_parse_status_z` 中 rename 的注释顺序（实现在先、注释写反）。

### 第四轮评审修正：源码身份的前后快照（2026-09-22）

- 源码身份改为**运行前采集并立即门禁**：脏树在开始任何 warmup 或测量之前就被拒绝，
  长任务不再为无法登记的结果白跑；报告记录的是运行前快照（进程实际加载的代码与扩展
  不会在运行中改变）。
- 运行结束后再次采集身份并比较 commit、tree、dirty、fingerprint 与扩展哈希；任何一项
  在测量期间变化就**拒绝登记**，因为此时报告会同时描述两个状态。`--allow-dirty-source`
  接受的是"稳定的脏树"，不是"会变的树"。已用一个真实的运行中改动做过端到端验证：
  进程完成后拒绝写出报告并给出前后指纹。
- 两个脚本共用 `add_source_identity_arguments()` 与 `finalize_report()`，参数定义、
  门禁与报告收尾不再各写一份。
- `git status` 改为 `--porcelain=v1 -z` 结构化解析：以 NUL 分隔、不做引号转义，因此
  带空格、引号、换行的文件名与 rename 的源路径都能正确解析，fingerprint 与
  `dirty_paths` 共用同一份条目。

### 第三轮评审修正：产物唯一性、脏源码与死代码（2026-09-22）

- 每种产物只允许一个目标：`check_space` 拒绝同一 artifact kind 出现两次（否则会把一个
  产物的字节数计两遍），`estimate_v2_generation.py` 的 `--destination` 遇到重复 kind
  直接报错；此前文档声称可以重复，实际是后一个路径静默覆盖前一个。
- 脏源码的指纹补全：此前 `git diff HEAD` 不含未跟踪文件、也未套用 `docs/benchmarks`
  排除规则，可能出现"未跟踪源码 + 空 diff 哈希"或被报告内容污染。现在指纹由
  `git status --porcelain`（同一排除规则）构造，含已跟踪改动与每个未跟踪文件的内容
  哈希，并记录 `dirty_paths`；`describe` 不再带 `-dirty` 后缀，改由 `dirty` 字段表达。
  两个基准脚本默认**拒绝在脏工作树上写报告**，`--allow-dirty-source` 才记录为"已标识
  但未提交"的测量。
- 删除尚未接线的压缩抽象（`SegmentCompression`、`RCSFS_SEGMENT_COMPRESSION` 与
  `GenerationOptions::segment_compression`）：仓库内外无任何引用，P2a 会在真正测量时
  连同结论一起引入；`Cargo.toml` 的 arrow-ipc lz4/zstd feature 保留，它是依赖配置而
  非死代码。
- `space.rs` 的三个策略测试合并为一个策略矩阵（三种容量结论 × 三种策略），覆盖
  已知不足必然拒绝、opt-out 仅覆盖无法测量、报告始终给出结论，并断言两种拒绝的
  错误信息可区分。
- 修正 `estimate_disk_generation` 文档中残留的 `metadata` kind 与"opt-out 同时放宽
  不足与未知"的旧描述。

### 第二轮评审修正：空间开关语义与报告可审计性（2026-09-22）

- `allow_unchecked_space` 此前同时放宽"空间不足"与"无法测量"两种情况，导致直接用
  公开 API 的调用者可以在已知空间不足的卷上开始生成。现在该开关只覆盖"无法测量"，
  已知空间不足对任何准备写入的调用都会拒绝；固化了旧行为的测试已替换。
- `ArtifactKind` 拆分为 `Header` 与 `DescriptorMetadata`：此前 header 与描述符
  sidecar 共用一个 `metadata` 目标，CLI 只传入 sidecar，因此发布到另一卷的 header
  从未参与预检。两者现在各自计入自己的目标卷；同一类产物可对应多个目标路径。
- 报告记录源码身份而不只是提交号：`git.tree`、脏树时的 `dirty_diff_sha256`、以及
  进程实际加载的扩展的 SHA-256。脏树判定忽略 `docs/benchmarks`（写报告不应让下一份
  报告声称源码被修改）。新增测试要求这些字段；2026-09-21 的两份基线报告在测试与
  文档中标记为"早于该要求"，其二进制今天无法重建，因此只作历史记录。
- `normalize_path` 现在同时处理 Windows 形式（`C:\...`、`\\server\share`），
  Windows 根按大小写不敏感匹配，POSIX 根保持精确匹配。
- `capacity.rs` 拆出 `space.rs`：前者只回答"需要多少字节"，后者回答"放得下吗、
  放不下怎么办"，标定比例与文件系统逻辑不再相互耦合。
- `cargo fmt --check` 通过。此前也不通过——计划基线 `7ad18b1` 已有 23 处差异，其中 3 处
  在本系列从未改动的 `pipeline.rs`——因此这次对整个 crate 执行了格式化，而不仅是新代码；
  评审指出的未使用 import 与文件尾空行一并消失，P1 遗留的两处警告改为有说明的
  `allow(dead_code)`。

### 评审修正：漏生成记录与预检绕过（2026-09-22）

- 修正状态前缀合并会漏生成记录的缺陷：合并多个小前缀时 `pending` 在每个非空前缀
  上被前移，任务区间只覆盖最后一个前缀却计入整组记录数。新增"任意任务切分下每个
  非空前缀都被覆盖且仅覆盖一次"的回归测试（已验证该测试能复现旧缺陷），并把状态
  前缀测试输入换成会真正触发前缀拆分的组态——原输入每个 (组态, 2J) 至多一条记录，
  从未进入该路径。
- 生成结束时校验实际记录数等于计数总量，每个超标组态校验其任务记录数等于计数结果；
  错误的切分会直接失败而不是产出更短的文件。
- 估算路径不再拒绝"计数回退"的组态：无法用 DP 精确计数（中间耦合可能超出输出字段）
  时改为按 2J 拆分并把仍超标的单个目标报告为不可拆分长尾，而不是让规划整体失败。
- 空间预检按卷而不是按目录分组：同一卷上的 scratch、staging 与发布副本按阶段取合计
  最大值，避免各自通过而合计不足。destinations 以产物种类（csf_text/csf_parquet/
  descriptor/metadata）传入，由模型决定各卷应承担多少字节。
- 空间检查分为两种语义：估算只**报告**结果（空间不足时 `sufficient=false`、无法测量时
  `null`，都仍然给出答案），而**真正要写入的调用会拒绝**无法完成的运行
  （`allow_unchecked_space` / CLI `--allow-unchecked-space` 才继续）。CLI 在创建任何
  暂存目录之前根据报告做出该决定，未知值不再被当作通过。
- `estimate_disk_generation` 现在把调用者的 `memory_budget_mib` 施加到占据枚举上，
  低预算估算与实际生成在同一阶段以同样原因失败。
- CLI 在失败时也删除自己创建的 scratch 目录，失败后的重试不再与残留目录冲突。
- 基准脚本共用 `scripts/benchmark_support.py`（注册校验、环境与文件系统元数据、路径
  归一化），报告写入前把机器绝对路径替换为 `<system-temp>`/`<repo-root>`/`<path>`；
  预算或空间拒绝记录为 `outcome: "rejected"` 并从计时汇总中排除。
- 计数代码从 `csf_generation/mod.rs` 移入 `counting.rs`，mod.rs 保留生成基础结构。

### V2 生成容量预估与磁盘预检（2026-09-21）

- 新增 `csf_generation::capacity`：用 P5a 的 checked 计数估算 segment、根桶、
  递归桶、幸存位图、描述符、CSF 文本与 CSF Parquet 的字节数，应用 25% 安全
  余量，并在写入任何 segment 之前检查 scratch 与 staging 卷的可用空间；CLI
  另外检查各最终目标目录，因为发布是复制，且目标路径只有 CLI 知道。
- 新增 `estimate_disk_generation`（Python/PyO3）与 CLI `--estimate-only`：
  执行与真实运行相同的枚举、计数与调度，但不创建 scratch、不写文件。
- 估算模型的所有比例取自登记的 B1/B2 实测，报告以 `assumptions` 列出每个比例
  与未实测项（递归分桶按再整体重写一遍计入，不默认为零）。B2 上估算为实测的
  1.01–1.62 倍。
- 登记 B3 完整输入（`b3_cc1_9spdfg_4exc.rcsfgenerate`）：计数得到 7,031,941
  个组态与 5,814,175,207 条去重前 CSF，与计划 §2.2 的独立数值完全一致；容量
  容量估算见 [B3 登记数据](benchmarks/v2_disk_generation_b3_capacity_20260921.json)。
- 明确失败恢复策略为"重新开始"：scratch 未绑定输入哈希与格式版本，不从其中
  恢复；`plan_stats` 之外新增报告字段 `failure_recovery`。
- 明确受管预算并发超出时的处理是立即返回资源错误（不是等待/背压），并在
  文档中登记 B1/B2 的受管峰值与 RSS 差距。

### V2 生成计数与工作量规划（2026-09-21）

- 新增 `csf_generation::planning`：生成前用动态规划精确计数每个占据组态的
  去重前 CSF 数，再按记录数（而非固定组态数）切分调度任务。任务规模目标
  由计数总量与线程数推导，并限制在内部上下界内；`RCSFS_RECORDS_PER_TASK`
  仅供基准实验固定调度。
- 超过目标的单个组态先按 2J 目标、再按稳定状态前缀拆分；无法继续拆分的
  长尾仍会被调度并单独报告，不会被丢弃或隐藏在统计里。
- 计数使用 checked 算术，溢出返回错误而不是截断为零；计数与真实生成在小
  规模覆盖集合上逐项对照，包括被生成器拒绝的组态。
- 既有 4096 组态/range 的固定切分（`configurations_per_range`）被移除；
  新的切分只改变执行方式，不改变发布顺序，B1 上 250k/50k/4M 三种任务粒度
  输出的 CSF 文本、header 与描述符行完全一致。
- 结果新增 `plan_stats`：任务数、任务规模目标、每任务估计记录数的
  min/p50/p95/max、零产组态数与不可拆分长尾，以及阶段
  `workload_planning`。

### V2 磁盘生成观测与资源预算（2026-09-21）

- TOML/config `csfsgenerate` 的描述符生成默认选择磁盘路径并直接写可逆
  V2；该路径不自动回退到 V1，V2 与 `normalize=true` 的组合会明确报错。
  交互式 in-memory 兼容路径仍保留旧 V1 行为。
- 增加 `stage_stats` 和 `resource_stats`：报告枚举、CSF 生成、去重、描述符
  合并和 CSF 还原的阶段耗时、CPU 时间、记录数、逻辑字节数，以及受管内存
  预算和峰值。
- 增加统一的 `GenerationOptions` 和 `memory_budget_mib`（CLI
  `--memory-budget-mib`、TOML `[generate]`、Python keyword-only API、PyO3
  binding/stub），预算不足时返回明确错误。该预算是受管内存记账，不是 RSS
  硬限制。
- 增加 range started/completed/CSF 行数进度报告、V2 disk round-trip 与资源
  预算回归测试，并保留 CLI JSON 的既有字段。

### Structural interaction upper bound (2026-09-15)

- Add a Rust/Python `select_interacting_csfs` file API and a
  `rcsfs interacting` CLI, defaulting to `rcsf.out` and 8 workers. The
  first-stage method applies the
  two-electron occupation bound in parallel while preserving block and record
  order, exact-reference skipping, and atomic output publication.
- Mark every result `exact=False`: recoupling and Coulomb/Breit angular tests
  are not implemented yet, so selected CSFs are a conservative upper bound.
- Add deterministic worker-count, header/block validation, alias protection,
  adjacent equal-symmetry block, Python API, and CLI regression coverage.

### Repository test scope (2026-09-14)

- Remove the three external GRASP comparison tests and their unused Fortran driver.
- Keep maintained tests self-contained and focused on rCSFs code; put temporary test code and external probes under `temp/`.

### Generation Parquet review fixes (2026-09-14)

- Align the generation CLI, Python wrapper, extension, and Rust callers after CSV removal.
- Reject existing or aliased generation destinations and publish staged Parquet outputs with exclusive creation.
- Restore versioned descriptor TOML metadata and validate TOML configuration value types.
- Cover real interactive/config generation, metadata, destination collisions, and concurrent file creation.


### Python 交互生成与验收收尾（2026-09-12）

- 产品入口改为 `rcsfs csfsgenerate [output]`，默认 `rcsf.out`；问答经内存 transcript 进入共享 Rust 流水线，cargo examples 保留作开发回归。
- 移除 Rust/Python/CLI 的记录数上限；保留整数溢出和格式边界检查。
- 增加单占据任务的有序态前缀并行，保持串行记录顺序。
- 修复直接描述符导出的全局轨道补零、sidecar 列序和稀疏耦合字段映射，使其与既有文本描述符路径一致。旧 CSV 哈希不再适用，CSF 文本哈希保持不变。
- 新增真实 Python CLI 的 e1/o1 1/2/4 线程哈希回归，以及原始/归一化描述符逐项回归。


### CLI 生成与并行阶段进展（2026-09-10）

- 新增 `generate_transcript_csfs` CLI：直接读取 `rcsfgenerate` transcript，执行
  占据枚举、并行 CSF 生成和确定性 J/宇称块合并。
- CLI 支持可选 CSV 描述符输出及 `--normalize` 归一化；描述符从完整整数记录派生。
- 新增 `generate_csfs_parallel`，支持 Rayon 线程数配置并保持任务顺序。
- `e1_cc1as1` 已通过 1/2 线程逐字节回归，`o1_cc1as1` 已通过 1/2/4 线程逐字节回归。
- 修复 roundtrip 测试并行运行时临时目录名称碰撞。
- transcript 描述符 CSV 现在伴随版本化 TOML sidecar，记录编码、归一化状态、记录数和轨道顺序。

### CSF 串行生成开发接口

- 新增串行全内存测量示例 `benchmark_generation` 与可重跑的隔离 Fortran
  计时脚本；登记完整输出逐字节校验、阶段耗时、RSS 和记录体逻辑 I/O。
- 新增 `CompleteCsfFile::write_record_to`，可从整数 chunk 逐条导出三行文本，
  不写文件头/块分隔符，也不逐条 flush。

- 新增 `csf_generation::generate_csfs`，从固定相对论占据组态直接枚举整数 CSF，
  包含原版态表、seniority、角动量耦合和按 J 分块的顺序。
- 新增 `csf_generation::enumerate_occupations`，对应原版 `BLANDA`：解析
  `rcsfgenerate` 交互输入记录、按 `slug.f90` 的上下界枚举非相对论占据、施加
  `blanda.f90` 的参考宇称判据、拆分相对论分量，并按 `TEST/LIKA` 降序归并多个
  参考组态。已有列表扩展模式及 Python 生成接口尚未实现。
- 新增 `generate_csfs` TOML 开发示例、记录上限和 Fortran `GEN` 差分测试。
- 登记 `e1_cc1as1`、`o1_cc1as1` 两份交互输入记录，其逐 J 块记录数与原版
  `rcsfgenerate` 输出完全一致（452,373 / 89,786 条），并写入回归测试。
- 严格 CSF writer 拒绝写出空列表，避免生成无法由严格 parser 读取的文件。

### 修复

- 完整整数 CSF 解析器逐条验证规范格式，拒绝会被静默改写的占据数、J 值、
  字段空白和未使用列；同时拒绝 CRLF 和末行缺少 LF，保证解析/写出无损。
- `roundtrip_csf` 示例仅创建新输出文件，拒绝覆盖已有文件或输入文件的链接。
- 完整 CSF 解析回归测试迁至 `tests/complete_csf_test.rs`，共享稳定 fixture。

### ✨ 新功能

- `read_csfs()` 新增 `strict=True`；默认拒绝末尾不足三行的 CSF，显式设置
  `strict=False` 时才沿用丢弃不完整末尾记录的转换行为。
- `read_csfs()` 新增可选的 `include_coupling_signature=True`，通过 descriptor
  共用的定宽解析器追加非空 `List(Int32)` 列；列表按已占据 peel subshell 顺序
  保存 coupling `2J`，末项为总 `2J`，并可直接在 Polars 中切片和分组。
- 默认关闭 coupling signature，原有 schema 与快速路径不变；可与
  `include_block_id=True` 组合使用，在 block 内比较不含 parity 的 coupling key。
- Windows x64 development build 微基准（`tests/fixtures/sample.csf`，28 CSFs，
  预热 20 次后调用 2,000 次）：disabled/default 为 0.462 ms/call、进程峰值
  working set 81.9 MiB；enabled 的 1/8/default workers 分别为
  1.108/0.823/0.654 ms/call，峰值 87.6/89.5/88.5 MiB。该小文件结果主要反映
  调用与线程池开销，不代表大文件吞吐量。
- 新增 `read_csfs(...) -> tuple[CsfHeaderData, polars.DataFrame]`，通过 Arrow C
  Stream 将 Rust 构造的 Arrow 数据直接交给 Polars，无需写入和重新读取
  Parquet；返回的 header 字典与 `convert_csfs` 写出的 TOML 结构一致。
- 支持包含多个 J 值块的 CSF 文件：`*` 分隔符不会进入 DataFrame；设置
  `include_block_id=True` 时增加零起始的 `UInt32` 块编号列。
- 新增 Polars 运行时依赖以及多 block、参数校验、异常输入和不完整末尾数据测试。
- 为 PyO3 扩展新增 `_rcsfs.pyi`，集中定义公开 `TypedDict`，并将 Python API
  更新为 Python 3.14 的 `X | None` 注解风格；严格 `basedpyright` 检查不再产生
  `Unknown`、裸 `dict` 或缺失类型参数错误。

## [1.3.1-beta.1] - 2026-07-17

### ✨ 新功能

#### ✅ CSF 零阶/一阶划分（zero-first partition）

**功能描述**:
- 新增 CSF 对称块（J^P）内的零阶/一阶空间划分能力，对标 GRASP2018 的 `rcsfzerofirst`
  Fortran 工具，但走 Parquet 中介路径。
- 每个块内：零阶参考 CSF 锁定到块首，完整列表中不在零阶的 CSF（一阶补集）追加其后。
- 匹配键为三行记录 `(line1, line2, line3)` 的精确字符串相等，与 `lodcsl_Part.f90` 一致。

**新增内容**:
- `src/csf_partition.rs`：Rust 核心，流式读取两个 Parquet + 按 `block_lengths` 切块 +
  `HashSet` 反匹配 + 写回 CSF 文本。
- `src/lib.rs`：注册 `partition_csfs` PyO3 函数。
- `src/csfs_conversion.rs`：`HeaderData`/`BlockInfo`/`HeaderInfo` 设为 `pub`，供 partition 复用。
- `rcsfs/__init__.py`：`partition_csfs` Python 包装 + `PartitionStats` TypedDict。
- `rcsfs/cli.py`：`zero-first` 子命令（CSF 进 → Parquet 中介 → CSF 出，含临时文件管理）。
- `tests/csf_partition_test.rs`：6 个 Rust 集成测试。
- `tests/cli_test.py`：5 个 CLI 测试。

**CLI 用法**:
```
uv run rcsfs zero-first zero.csf full.csf [reordered.csf]
```

**验证结果**:
- ✅ `uv run cargo test` 全绿（6 partition + 23 integration + 22 normalization + 1 doctest）。
- ✅ `uv run pytest` 全绿（10 个测试，含 5 个新 CLI 测试）。
- ✅ `uv run ruff check .` 通过。
- ✅ 端到端实测：`sample.csf` 拆分为 zero(4)+full(28)，输出 28 CSF（4 锁定到首 + 24 补集），
  header 一致、无丢失/重复。

---

## [1.2.2-beta.1] - 2026-04-28

### ⚡ 性能优化

#### ✅ Descriptor 并行生成结果侧列式缓冲

**问题描述**:
- 旧的并行 descriptor pipeline 中，worker 返回 `Vec<(idx, Vec<i32>)>`。
- writer 线程需要逐行执行归一化和列构建，`normalize=True` 时容易成为瓶颈。
- descriptor 输出本身是多列 `col_0..col_N`，逐行结果在写入前还需要再转换成列式结构。

**优化方案**:
- 将并行 worker 的输出改为 batch 级列式 buffer。
- raw 路径输出 `Vec<Vec<i32>>`，writer 直接转换为 `Int32Array`。
- normalized 路径在 worker 侧并行完成 per-CSF 归一化，输出 `Vec<Vec<f32>>`，writer 直接转换为 `Float32Array`。
- 保持 reader 到 worker 的输入结构不变，未启用 RecordBatch work item，避免引入历史上已观察到的性能回退风险。

**影响文件**:
- `src/csfs_descriptor.rs`
- `tests/integration_test.rs`
- `scripts/compare_descriptor_outputs.py`

**验证结果**:
- ✅ `cargo test` 全部通过。
- ✅ `pytest tests/rcsfs_test.py` 全部通过。
- ✅ 使用 385,600 个 CSFs 的真实数据验证，normalized descriptor 与 `1.2.1-beta3` 正确基线完全一致：
  - shape: `(385600, 87)`
  - schema equal: `True`
  - columns equal: `True`
  - exact equal: `True`
  - overall max abs diff: `0.0`
  - changed columns: `0`
- ✅ 同一份真实数据 descriptor 生成耗时从约 `2.4s` 降至约 `0.8s`。
- ✅ 服务器压力测试通过：14,585,607 个 CSFs、168 列 normalized descriptor，耗时 `1m38.4s`；运行期间调用全部 CPU，btop 观察多数核心保持 `75%+` 使用率；输出与旧基线完全一致：
  - shape: `(14585607, 168)`
  - schema equal: `True`
  - columns equal: `True`
  - exact equal: `True`
  - overall max abs diff: `0.0`
  - changed columns: `0`

### 🧪 测试工具

#### ✅ 新增 descriptor parquet 对比脚本

新增 `scripts/compare_descriptor_outputs.py`，用于比较新旧 descriptor parquet：

- 检查 shape、schema、列名是否一致。
- 检查逐元素完全相等。
- 输出最大绝对差异和容差内是否一致。
- 当存在差异时，按 `col_N` 映射到 subshell 和字段名。
- 可选输出对应 raw CSF parquet 行，便于定位解析差异。

---

## [1.1dev2] - 进行中

### 🐛 Bug 修复

#### ✅ 问题 1: Rayon 线程池重复配置导致多次调用失败

**问题描述**:
- `build_global()` 只能在程序生命周期内调用一次
- 用户多次调用 `convert_csfs()` 并指定 `num_workers` 时，后续调用会失败

**修复方案**:
```rust
// 修复前
rayon::ThreadPoolBuilder::new()
    .num_threads(n)
    .build_global()?;

// 修复后
match rayon::ThreadPoolBuilder::new()
    .num_threads(n)
    .build_global()
{
    Ok(_) => println!("配置 Rayon 线程池，使用 {} 个 worker", n),
    Err(_) => eprintln!("警告: Rayon 线程池已配置，忽略 num_workers={} 参数", n),
}
```

**影响文件**:
- `src/csfs_conversion.rs:128-145`

**测试验证**:
```python
# 第一次调用
stats1 = convert_csfs("file.csf", "output1.parquet", num_workers=4)
# 输出: 配置 Rayon 线程池，使用 4 个 worker

# 第二次调用（之前会失败，现在正常）
stats2 = convert_csfs("file.csf", "output2.parquet", num_workers=8)
# 输出: 警告: Rayon 线程池已配置，忽略 num_workers=8 参数
```

**验证结果**:
- ✅ 处理 428 万 CSF 成功
- ✅ 多次调用不会崩溃
- ✅ 警告信息清晰

---

#### ✅ 问题 3: 资源泄漏风险

**问题描述**:
- 如果后续操作失败或 panic，文件句柄可能泄漏
- `writer.close()` 在后面调用，但如果中途出错，文件可能不会正确关闭
- 不完整的输出文件可能残留在磁盘上

**修复方案**:
添加了 RAII 包装器 `ParquetFileGuard`，确保：
1. 文件句柄正确关闭
2. 出错时自动清理不完整的输出文件
3. panic 时也能正确清理资源

**影响文件**:
- `src/csfs_conversion.rs:16-61` (添加 `ParquetFileGuard` 结构体)
- `src/csfs_conversion.rs:212-217` (并行版本使用 guard)
- `src/csfs_conversion.rs:451-452` (顺序版本使用 guard)
- `src/csfs_conversion.rs:334, 340` (并行版本使用 guard 方法)
- `src/csfs_conversion.rs:563, 572` (顺序版本使用 guard 方法)

**修改内容**:
```rust
/// RAII wrapper for ArrowWriter that ensures proper cleanup on errors.
struct ParquetFileGuard<'a> {
    writer: Option<ArrowWriter<File>>,
    path: &'a Path,
    cleanup_on_drop: bool,
}

impl<'a> ParquetFileGuard<'a> {
    fn new(writer: ArrowWriter<File>, path: &'a Path) -> Self {
        Self {
            writer: Some(writer),
            path,
            cleanup_on_drop: true,
        }
    }

    fn finish(mut self) -> Result<(), ParquetError> {
        self.cleanup_on_drop = false;
        if let Some(writer) = self.writer.take() {
            writer.close()?;
        }
        Ok(())
    }
}

impl<'a> Drop for ParquetFileGuard<'a> {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = std::fs::remove_file(self.path);
        }
        let _ = self.writer.take().map(|w| w.close());
    }
}
```

**验证结果**:
- ✅ 文件句柄在任何情况下都能正确关闭
- ✅ 错误时不完整的输出文件会被自动清理
- ✅ 即使 panic 也能正确释放资源

---

#### ✅ 问题 5: 边界条件处理 - 无限循环风险

**问题描述**:
- 当 `lines_read > 0` 但 `num_full_csfs == 0` 时，存在无限循环风险
- 没有最大迭代次数保护
- 不完整的数据没有明确的处理策略

**修复方案**:
在 `convert_csfs_to_parquet` 和 `convert_csfs_to_parquet_parallel` 函数中添加了边界条件检查：

```rust
// 修复前
let num_full_csfs = batch_lines.len() / 3;
if num_full_csfs == 0 {
    if lines_read == 0 {
        break;
    }
    continue;  // 可能无限循环
}

// 修复后
let num_full_csfs = batch_lines.len() / 3;
if num_full_csfs == 0 {
    if lines_read == 0 {
        break;
    }
    // 防止无限循环：如果读取了行但无法组成完整 CSF
    if batch_lines.len() < 3 {
        eprintln!(
            "警告: 文件末尾有 {} 行不完整的数据，将被忽略",
            batch_lines.len()
        );
        break;
    }
    continue;
}
```

**影响文件**:
- `src/csfs_conversion.rs:258-273` (并行版本)
- `src/csfs_conversion.rs:511-528` (顺序版本)

**验证结果**:
- ✅ 防止无限循环
- ✅ 对文件末尾不完整数据发出明确警告
- ✅ 程序能够正常退出

---

#### ✅ 问题 4: 统一错误处理

**问题描述**:
- 某些函数返回 `Result<T, String>`
- 某些函数返回 `Result<T, Box<dyn Error>>`
- 错误消息混合使用中文和英文
- 错误上下文丢失（文件路径、行号等）

**修复方案**:
统一使用 `anyhow::Result` (即 `Result<T, anyhow::Error>`)：

1. **添加 anyhow 导入**:
```rust
use anyhow::{Context, Result};
```

2. **统一错误类型转换**:
```rust
// 修复前
fn foo() -> Result<T, String> {
    bar().map_err(|e| format!("Failed: {}", e))?;
}

// 修复后
fn foo() -> Result<T> {
    bar().with_context(|| "Failed")?;
}
```

**影响文件**:
- `src/csfs_conversion.rs`: 添加 `use anyhow::{Context, Result};`
- `src/csfs_descriptor.rs`:
  - 添加 `use anyhow::{Context, Result};`
  - `read_peel_subshells_from_header()`: `Result<Vec<String>>`
  - `j_to_double_j()`: `Result<i32>`
  - `parse_csf()`: `Result<Vec<i32>>`
  - `generate_descriptors_from_parquet()`: `Result<BatchDescriptorStats>`
  - `generate_descriptors_from_parquet_parallel()`: `Result<BatchDescriptorStats>`
  - 所有线程返回类型改为 `Result<T, anyhow::Error>`
  - PyO3 绑定函数使用 `e.to_string()` 转换错误
- `src/descriptor_normalization.rs`:
  - 添加 `use anyhow::{Context, Result};`
  - `normalize_electron_count()`: `Result<f32>`
  - `get_subshell_properties()`: `Result<[i32; 3]>`
  - `get_subshells_properties()`: `Result<Vec<i32>>`
  - `compute_properties_reciprocals()`: `Result<Vec<f32>>`
  - `normalize_descriptor()`: `Result<Vec<f32>>`
  - `batch_normalize_descriptors()`: `Result<Vec<Vec<f32>>>`

**修改模式**:
- `.map_err(|e| format!(...))` → `.with_context(|| ...)`
- `.ok_or("...")` → `.ok_or_else(|| anyhow::anyhow!(...))`
- `return Err(format!(...))` → `return Err(anyhow::anyhow!(...))`
- PyO3: `.map_err(|e| PyIOError::new_err(e))` → `.map_err(|e| PyIOError::new_err(e.to_string()))`

**验证结果**:
- ✅ 代码成功编译，无错误
- ✅ 统一的错误类型处理
- ✅ 保留完整的错误上下文
- ✅ 更好的错误信息追踪

---

### ✅ 无需修复

#### 问题 2: Python GIL 释放方式

**结论**: 原代码使用 `py.detach()` 是正确的

**原因**: 项目使用 PyO3 0.27.2，在此版本中：
- `py.detach()` = ✅ 推荐方式（PyO3 0.20+）
- `py.allow_threads()` = ⚠️ 已废弃

CODE_REVIEW.md 的建议基于旧版 PyO3，不适用于当前版本。

---

## 相关文档

- [历史代码审查报告（删除前版本）](https://github.com/YenochQin/rCSFs/blob/463ffda77499ed957e54c062d482d6908200ada4/docs/CODE_REVIEW.md)
- 历史性能优化日志见提交 `9376f93`。
- [CSF 描述符指南](./CSF_DESCRIPTOR_GUIDE.md)
