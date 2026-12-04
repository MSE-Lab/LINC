"""GenomeLoadStage 单元测试。"""
import os

import pytest

from linc.core.entities import GenomeStatus
from linc.utils import data_quality_report as dqr
from linc.engine.genome_load_stage import (
    DuplicateSequenceIdError,
    GenomeIdConflictError,
    GenomeLoadStage,
    InvalidSequenceError,
    build_input_signature,
    discover_fasta_files,
)


def _write_fasta(path: str, records: list) -> None:
    """records: list of (header, sequence) tuples。"""
    with open(path, "w", encoding="utf-8") as fh:
        for header, sequence in records:
            fh.write(f">{header}\n{sequence}\n")


def test_run_parses_single_valid_genome(tmp_path):
    file_path = tmp_path / "genome01.faa"
    _write_fasta(
        str(file_path),
        [("gene1 desc", "MKV"), ("gene2 desc", "MKVLA")],
    )

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])

    assert set(result.keys()) == {"G00001"}
    genome = result["G00001"]
    assert genome.status == GenomeStatus.LOADED
    assert genome.genome_id == "G00001"
    assert genome.source_file_name == "genome01"
    assert len(genome.genes) == 2


def test_gene_id_format_and_sequential_local_id(tmp_path):
    file_path = tmp_path / "genomeA.fasta"
    _write_fasta(str(file_path), [("x", "MK"), ("y", "MKL"), ("z", "MKLA")])

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])
    genome = result["G00001"]

    gene_ids = [g.gene_id for g in genome.genes]
    assert gene_ids == ["G00001|1", "G00001|2", "G00001|3"]
    for gene in genome.genes:
        assert gene.genome_id == "G00001"


def test_original_header_preserved_on_gene(tmp_path):
    # 核心修复: Gene 必须保留原始 FASTA header(取首 token), 不再因内部
    # genome_id/local_id 重编码而丢失原始序列 ID。
    file_path = tmp_path / "genomeA.fasta"
    _write_fasta(
        str(file_path),
        [("protXYZ some description", "MK"), ("protABC", "MKL")],
    )

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])
    genome = result["G00001"]

    assert [g.original_header for g in genome.genes] == ["protXYZ", "protABC"]


def test_duplicate_original_header_within_genome_raises(tmp_path):
    # 基因组内重复的序列 ID 不再仅 warning, 而是中断。
    file_path = tmp_path / "dup.faa"
    _write_fasta(str(file_path), [("same", "MK"), ("same", "MKL")])

    stage = GenomeLoadStage()
    with pytest.raises(DuplicateSequenceIdError) as exc_info:
        stage.run([str(file_path)])

    assert list(exc_info.value.duplicates) == ["same"]
    assert exc_info.value.duplicates["same"] == ["dup", "dup"]
    assert "same" in str(exc_info.value)


def test_duplicate_id_judged_by_first_token_before_whitespace(tmp_path):
    # 重复判定按 header 第一个空白前的 token: 描述不同也算重复。
    file_path = tmp_path / "dup.faa"
    _write_fasta(
        str(file_path),
        [("gene1 hypothetical protein", "MK"), ("gene1 transposase", "MKL")],
    )

    with pytest.raises(DuplicateSequenceIdError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert "gene1" in exc_info.value.duplicates


def test_duplicate_original_header_across_genomes_raises(tmp_path):
    path_a = tmp_path / "a.faa"
    path_b = tmp_path / "b.faa"
    _write_fasta(str(path_a), [("gene1", "MK"), ("gene2", "MKL")])
    _write_fasta(str(path_b), [("gene1", "MKV")])

    with pytest.raises(DuplicateSequenceIdError) as exc_info:
        GenomeLoadStage().run([str(path_a), str(path_b)])

    assert exc_info.value.duplicates == {"gene1": ["a", "b"]}


def test_distinct_ids_across_and_within_genomes_pass(tmp_path):
    path_a = tmp_path / "a.faa"
    path_b = tmp_path / "b.faa"
    _write_fasta(str(path_a), [("a|gene1", "MK"), ("a|gene2", "MKL")])
    _write_fasta(str(path_b), [("b|gene1", "MKV")])

    result = GenomeLoadStage().run([str(path_a), str(path_b)])

    assert set(result) == {"G00001", "G00002"}


def test_duplicate_with_existing_genome_raises_on_append(tmp_path):
    from linc.core.entities import Gene, Genome

    new_path = tmp_path / "genome02.faa"
    _write_fasta(str(new_path), [("gene1", "MK")])
    historical = {
        "G00001": Genome(
            genome_id="G00001",
            file_path="hist.faa",
            source_file_name="genome01",
            genes=[
                Gene(
                    gene_id="G00001|1", genome_id="G00001", length=2,
                    original_header="gene1",
                )
            ],
            status=GenomeStatus.LOADED,
        )
    }

    with pytest.raises(DuplicateSequenceIdError) as exc_info:
        GenomeLoadStage().run([str(new_path)], existing_genomes=historical)

    assert exc_info.value.duplicates == {"gene1": ["genome01[history]", "genome02"]}


def test_empty_header_raises(tmp_path):
    file_path = tmp_path / "empty_header.faa"
    file_path.write_text(">\nMKV\n>g2\nMK\n", encoding="utf-8")

    with pytest.raises(DuplicateSequenceIdError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert exc_info.value.duplicates == {}
    assert exc_info.value.empty_headers == ["empty_header: record #1"]


def test_duplicate_error_message_truncates_long_lists(tmp_path):
    file_path = tmp_path / "many_dup.faa"
    records = []
    for i in range(15):
        records.extend([(f"id{i}", "MK"), (f"id{i}", "MKL")])
    _write_fasta(str(file_path), records)

    with pytest.raises(DuplicateSequenceIdError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert len(exc_info.value.duplicates) == 15
    assert "5 more duplicate ID(s) not shown" in str(exc_info.value)


def test_gene_length_and_sequence_match_fasta_body(tmp_path):
    file_path = tmp_path / "genomeB.fa"
    # 序列跨多行,解析时应拼接为一整条
    with open(file_path, "w", encoding="utf-8") as fh:
        fh.write(">g1\nMKVL\nAQST\n")

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])
    gene = result["G00001"].genes[0]

    assert gene.sequence == "MKVLAQST"
    assert gene.length == 8


def test_genome_id_is_internal_code_not_filename(tmp_path):
    # genome_id 不再取自文件名(可能含任意
    # 字符), 而是内部顺序短编号; 原始文件名保存在 source_file_name。
    file_path = tmp_path / "my_genome_007.faa"
    _write_fasta(str(file_path), [("g", "M")])

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])

    assert set(result.keys()) == {"G00001"}
    assert result["G00001"].source_file_name == "my_genome_007"


def test_multiple_genomes_get_sequential_codes_sorted_by_filename(tmp_path):
    path_b = tmp_path / "b.faa"
    path_a = tmp_path / "a.faa"
    _write_fasta(str(path_a), [("a1", "MK")])
    _write_fasta(str(path_b), [("b1", "MK")])

    stage = GenomeLoadStage()
    # 故意乱序传入, 编号分配应与传入顺序无关, 按文件名排序后分配
    result = stage.run([str(path_b), str(path_a)])

    assert result["G00001"].source_file_name == "a"
    assert result["G00002"].source_file_name == "b"


def test_nonexistent_file_marks_failed_without_raising(tmp_path):
    missing_path = str(tmp_path / "does_not_exist.faa")

    stage = GenomeLoadStage()
    result = stage.run([missing_path])

    genome = result["G00001"]
    assert genome.status == GenomeStatus.FAILED
    assert genome.source_file_name == "does_not_exist"
    assert genome.genes == []


def test_empty_file_marks_failed(tmp_path):
    file_path = tmp_path / "empty.faa"
    file_path.write_text("", encoding="utf-8")

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])

    genome = result["G00001"]
    assert genome.status == GenomeStatus.FAILED
    assert genome.genes == []


def test_existing_genomes_filename_conflict_raises(tmp_path):
    # --append 场景: 新文件名若与历史 genomes 的 source_file_name 冲突,
    # 应同样视为无法自行消歧的歧义, 直接中断。
    from linc.core.entities import Genome

    file_path = tmp_path / "genome01.faa"
    _write_fasta(str(file_path), [("g1", "MK")])

    historical = {"G00001": Genome(genome_id="G00001", file_path="hist.faa", source_file_name="genome01")}

    stage = GenomeLoadStage()
    with pytest.raises(GenomeIdConflictError) as exc_info:
        stage.run([str(file_path)], existing_genomes=historical)

    assert "genome01" in exc_info.value.conflicts


def test_existing_genomes_no_conflict_succeeds_and_continues_numbering(tmp_path):
    from linc.core.entities import Genome

    file_path = tmp_path / "genome02.faa"
    _write_fasta(str(file_path), [("g1", "MK")])

    historical = {"G00001": Genome(genome_id="G00001", file_path="hist.faa", source_file_name="genome01")}

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)], existing_genomes=historical)

    # 新 genome_id 应接续历史最大编号分配, 不与历史冲突
    assert set(result.keys()) == {"G00002"}
    assert result["G00002"].source_file_name == "genome02"


def test_existing_failed_genome_does_not_block_same_filename_and_gets_new_id(tmp_path):
    # 历史中 FAILED 的基因组没有产出任何结果, 不参与文件名冲突检测;
    # 同名的修好文件会被分配新编号(接续历史最大编号, 含 FAILED 的), 不复用旧编号。
    from linc.core.entities import Genome

    file_path = tmp_path / "foo.faa"
    _write_fasta(str(file_path), [("g1", "MK")])

    historical = {
        "G00001": Genome(
            genome_id="G00001", file_path="a.faa", source_file_name="bar", status=GenomeStatus.LOADED,
        ),
        "G00002": Genome(
            genome_id="G00002", file_path="foo.faa", source_file_name="foo", status=GenomeStatus.FAILED,
        ),
    }

    result = GenomeLoadStage().run([str(file_path)], existing_genomes=historical)

    assert set(result.keys()) == {"G00003"}
    assert result["G00003"].source_file_name == "foo"
    assert result["G00003"].status == GenomeStatus.LOADED


def test_existing_loaded_genome_same_filename_still_raises(tmp_path):
    from linc.core.entities import Genome

    file_path = tmp_path / "foo.faa"
    _write_fasta(str(file_path), [("g1", "MK")])

    historical = {
        "G00001": Genome(
            genome_id="G00001", file_path="foo.faa", source_file_name="foo", status=GenomeStatus.LOADED,
        ),
    }

    with pytest.raises(GenomeIdConflictError) as exc_info:
        GenomeLoadStage().run([str(file_path)], existing_genomes=historical)

    assert "foo" in exc_info.value.conflicts


def test_one_failed_genome_does_not_block_others(tmp_path):
    good_path = tmp_path / "good.faa"
    _write_fasta(str(good_path), [("g1", "MK")])
    missing_path = str(tmp_path / "missing.faa")

    stage = GenomeLoadStage()
    # 按文件名排序后分配编号: good < missing
    result = stage.run([str(good_path), missing_path])

    good = next(g for g in result.values() if g.source_file_name == "good")
    missing = next(g for g in result.values() if g.source_file_name == "missing")
    assert good.status == GenomeStatus.LOADED
    assert missing.status == GenomeStatus.FAILED
    assert len(good.genes) == 1


def test_discover_fasta_files_finds_all_supported_extensions(tmp_path):
    (tmp_path / "a.fasta").write_text(">x\nM\n", encoding="utf-8")
    (tmp_path / "b.fa").write_text(">x\nM\n", encoding="utf-8")
    (tmp_path / "c.faa").write_text(">x\nM\n", encoding="utf-8")
    (tmp_path / "d.txt").write_text("not a fasta", encoding="utf-8")

    found = discover_fasta_files(str(tmp_path))

    found_names = sorted(os.path.basename(p) for p in found)
    assert found_names == ["a.fasta", "b.fa", "c.faa"]


def test_discover_fasta_files_returns_sorted_list(tmp_path):
    (tmp_path / "z.faa").write_text(">x\nM\n", encoding="utf-8")
    (tmp_path / "a.faa").write_text(">x\nM\n", encoding="utf-8")

    found = discover_fasta_files(str(tmp_path))

    assert found == sorted(found)


def test_discover_fasta_files_empty_directory_returns_empty_list(tmp_path):
    found = discover_fasta_files(str(tmp_path))
    assert found == []


def test_duplicate_genome_filename_raises_and_aborts(tmp_path):
    # foo.fa 与 foo.faa 的文件名 stem 相同, 应检测到冲突并直接中断整个
    # run(), 而不是静默覆盖或只保留其中一个。
    fa_path = tmp_path / "foo.fa"
    faa_path = tmp_path / "foo.faa"
    _write_fasta(str(fa_path), [("g1", "MK")])
    _write_fasta(str(faa_path), [("g1", "MK")])

    stage = GenomeLoadStage()
    with pytest.raises(GenomeIdConflictError) as exc_info:
        stage.run([str(fa_path), str(faa_path)])

    assert "foo" in exc_info.value.conflicts
    assert set(exc_info.value.conflicts["foo"]) == {str(fa_path), str(faa_path)}


def test_no_conflict_when_filenames_are_distinct(tmp_path):
    # 对照: 文件名 stem 不同时不应触发冲突检测, run() 正常返回。
    foo_path = tmp_path / "foo.faa"
    bar_path = tmp_path / "bar.faa"
    _write_fasta(str(foo_path), [("foo1", "MK")])
    _write_fasta(str(bar_path), [("bar1", "MK")])

    stage = GenomeLoadStage()
    result = stage.run([str(foo_path), str(bar_path)])

    source_names = {g.source_file_name for g in result.values()}
    assert source_names == {"foo", "bar"}


def test_leading_sequence_before_first_header_is_ignored(tmp_path):
    # 文件开头在第一个 ">" 之前出现的序列行应被忽略, 不计入任何基因,
    # 也不应与后续正常记录的序列产生拼接。
    file_path = tmp_path / "leading.faa"
    file_path.write_text("MKVLSTRAY\n>g1\nMKV\n", encoding="utf-8")

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])
    genome = result["G00001"]

    assert genome.status == GenomeStatus.LOADED
    assert len(genome.genes) == 1
    assert genome.genes[0].sequence == "MKV"


def test_consecutive_headers_produce_empty_record_is_skipped(tmp_path):
    # 连续两个 ">" 行(header 之间无序列)会产生空序列记录, 应被跳过,
    # 不生成 length=0 的 Gene, 也不打乱后续基因的 local_id 连续性。
    file_path = tmp_path / "empty_record.faa"
    file_path.write_text(">g1\n>g2\nMKV\n", encoding="utf-8")

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])
    genome = result["G00001"]

    assert genome.status == GenomeStatus.LOADED
    assert len(genome.genes) == 1
    assert genome.genes[0].sequence == "MKV"
    assert genome.genes[0].gene_id == "G00001|1"
    assert genome.genes[0].original_header == "g2"


def test_file_with_only_empty_records_marks_failed(tmp_path):
    # 若文件里所有记录序列都为空(全部被跳过), 最终应没有任何基因,
    # 与"空文件"一致地标记为 FAILED, 而不是产出 0 个 Gene 的 LOADED 状态。
    file_path = tmp_path / "all_empty.faa"
    file_path.write_text(">g1\n>g2\n", encoding="utf-8")

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])
    genome = result["G00001"]

    assert genome.status == GenomeStatus.FAILED
    assert genome.genes == []


def test_build_input_signature_returns_sorted_basename_size_mtime_tuples(tmp_path):
    # 签名元素为 (basename, size, mtime) 三元组, 按 basename 排序
    #。
    path_b = tmp_path / "b.faa"
    path_a = tmp_path / "a.faa"
    path_b.write_text(">x\nMK\n", encoding="utf-8")
    path_a.write_text(">x\nMKV\n", encoding="utf-8")

    signature = build_input_signature([str(path_b), str(path_a)])

    assert [item[0] for item in signature] == ["a.faa", "b.faa"]
    assert all(len(item) == 3 for item in signature)


def test_build_input_signature_changes_when_file_content_and_size_change(tmp_path):
    # 内容被替换且大小发生变化时, 签名应跟着变化(能拦住该误用场景, 与
    # 仅比 basename 的旧逻辑形成对比)。
    path = tmp_path / "genome01.faa"
    path.write_text(">x\nMK\n", encoding="utf-8")
    sig_before = build_input_signature([str(path)])

    path.write_text(">x\nMKVLSTRAYQWERTY\n", encoding="utf-8")
    sig_after = build_input_signature([str(path)])

    assert sig_before != sig_after
    assert sig_before[0][0] == sig_after[0][0] == "genome01.faa"


# ---- 序列内容规范化与校验 ----

def test_trailing_star_is_stripped(tmp_path):
    file_path = tmp_path / "star.faa"
    _write_fasta(str(file_path), [("g1", "MKVL*"), ("g2", "MKV")])

    gene = GenomeLoadStage().run([str(file_path)])["G00001"].genes[0]

    assert gene.sequence == "MKVL"
    assert gene.length == 4


def test_only_one_trailing_star_is_stripped_so_double_star_is_invalid(tmp_path):
    file_path = tmp_path / "double_star.faa"
    _write_fasta(str(file_path), [("g1", "MKVL**")])

    with pytest.raises(InvalidSequenceError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert exc_info.value.issues == [("double_star", "g1", "*")]


def test_lowercase_is_uppercased(tmp_path):
    file_path = tmp_path / "lower.faa"
    _write_fasta(str(file_path), [("g1", "mkvlaq")])

    gene = GenomeLoadStage().run([str(file_path)])["G00001"].genes[0]

    assert gene.sequence == "MKVLAQ"


def test_mixed_ascii_lowercase_and_non_ascii_only_flags_non_ascii(tmp_path):
    # 混合"小写 ASCII + 非 ASCII"序列: 小写 ASCII 应被转大写(不应因未转大写
    # 被误报非法), 只有真正的非 ASCII 字符被标记非法。
    file_path = tmp_path / "mixed.faa"
    _write_fasta(str(file_path), [("g1", "abcß")])

    with pytest.raises(InvalidSequenceError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert exc_info.value.issues == [("mixed", "g1", "ß")]


def test_internal_whitespace_is_removed(tmp_path):
    file_path = tmp_path / "ws.faa"
    file_path.write_text(">g1\nMKV LA\tQ\nST\n", encoding="utf-8")

    gene = GenomeLoadStage().run([str(file_path)])["G00001"].genes[0]

    assert gene.sequence == "MKVLAQST"
    assert gene.length == 8


def test_normalization_logs_summary_warning(tmp_path, caplog):
    file_path = tmp_path / "norm.faa"
    _write_fasta(str(file_path), [("g1", "mkv*"), ("g2", "MKL")])

    with caplog.at_level("WARNING"):
        GenomeLoadStage().run([str(file_path)])

    assert any("Sequences normalized automatically" in r.getMessage() for r in caplog.records)


def test_clean_input_does_not_log_normalization_warning(tmp_path, caplog):
    file_path = tmp_path / "clean.faa"
    _write_fasta(str(file_path), [("g1", "MKV"), ("g2", "MKL")])

    with caplog.at_level("WARNING"):
        GenomeLoadStage().run([str(file_path)])

    assert not any("Sequences normalized automatically" in r.getMessage() for r in caplog.records)


def test_middle_star_raises_invalid_sequence_error(tmp_path):
    file_path = tmp_path / "mid.faa"
    _write_fasta(str(file_path), [("ok", "MKV"), ("bad", "MK*VL")])

    with pytest.raises(InvalidSequenceError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert exc_info.value.issues == [("mid", "bad", "*")]
    message = str(exc_info.value)
    assert "mid" in message and "bad" in message and "'*'" in message


@pytest.mark.parametrize("bad_seq, bad_chars", [("MK-VL", "-"), ("MK.VL", "."), ("MK1VL", "1")])
def test_illegal_characters_raise_invalid_sequence_error(tmp_path, bad_seq, bad_chars):
    file_path = tmp_path / "illegal.faa"
    _write_fasta(str(file_path), [("g1", bad_seq)])

    with pytest.raises(InvalidSequenceError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert exc_info.value.issues == [("illegal", "g1", bad_chars)]


def test_extended_alphabet_bzjxuo_is_accepted(tmp_path):
    file_path = tmp_path / "ext.faa"
    _write_fasta(str(file_path), [("g1", "MKBZJXUO")])

    gene = GenomeLoadStage().run([str(file_path)])["G00001"].genes[0]

    assert gene.sequence == "MKBZJXUO"


def test_non_ascii_character_is_invalid_not_uppercased_into_valid(tmp_path):
    # 'ß'.upper() == 'SS' 会把非法字符变合法, 非 ASCII 序列不得做大写转换。
    file_path = tmp_path / "nonascii.faa"
    _write_fasta(str(file_path), [("g1", "MKß")])

    with pytest.raises(InvalidSequenceError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert exc_info.value.issues == [("nonascii", "g1", "ß")]


def test_invalid_sequences_are_collected_across_genomes(tmp_path):
    path_a = tmp_path / "a.faa"
    path_b = tmp_path / "b.faa"
    _write_fasta(str(path_a), [("a1", "MK1"), ("a2", "MKL")])
    _write_fasta(str(path_b), [("b1", "M-K")])

    with pytest.raises(InvalidSequenceError) as exc_info:
        GenomeLoadStage().run([str(path_a), str(path_b)])

    assert exc_info.value.issues == [("a", "a1", "1"), ("b", "b1", "-")]


def test_invalid_sequence_error_message_truncates_long_lists(tmp_path):
    file_path = tmp_path / "many_bad.faa"
    _write_fasta(str(file_path), [(f"id{i}", "MK1") for i in range(15)])

    with pytest.raises(InvalidSequenceError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert len(exc_info.value.issues) == 15
    assert "5 more not shown" in str(exc_info.value)


def test_invalid_sequence_with_empty_header_reports_record_position(tmp_path):
    file_path = tmp_path / "nohdr.faa"
    file_path.write_text(">\nMK1\n", encoding="utf-8")

    with pytest.raises(InvalidSequenceError) as exc_info:
        GenomeLoadStage().run([str(file_path)])

    assert exc_info.value.issues == [("nohdr", "record #1", "1")]


def test_sequence_that_is_only_a_star_is_skipped_as_empty(tmp_path):
    file_path = tmp_path / "onlystar.faa"
    _write_fasta(str(file_path), [("g1", "*"), ("g2", "MKV")])

    genome = GenomeLoadStage().run([str(file_path)])["G00001"]

    assert [g.original_header for g in genome.genes] == ["g2"]
    assert genome.genes[0].gene_id == "G00001|1"


def test_nucleotide_like_genome_only_warns(tmp_path, caplog):
    file_path = tmp_path / "dna.faa"
    _write_fasta(str(file_path), [(f"g{i}", "ACGTACGTNN") for i in range(10)])

    with caplog.at_level("WARNING"):
        genome = GenomeLoadStage().run([str(file_path)])["G00001"]

    assert genome.status == GenomeStatus.LOADED
    assert any("Suspected nucleotide sequences" in r.getMessage() for r in caplog.records)


def test_protein_genome_does_not_trigger_nucleotide_warning(tmp_path, caplog):
    file_path = tmp_path / "prot.faa"
    _write_fasta(str(file_path), [(f"g{i}", "MKVLAQSTRY") for i in range(10)])

    with caplog.at_level("WARNING"):
        GenomeLoadStage().run([str(file_path)])

    assert not any("Suspected nucleotide sequences" in r.getMessage() for r in caplog.records)


def test_non_utf8_file_marks_failed_and_others_load(tmp_path):
    bad_path = tmp_path / "bad_encoding.faa"
    bad_path.write_bytes(b">g1\xff\xfe\nMKV\n")
    good_path = tmp_path / "good.faa"
    _write_fasta(str(good_path), [("g2", "MKV")])

    result = GenomeLoadStage().run([str(bad_path), str(good_path)])

    bad = next(g for g in result.values() if g.source_file_name == "bad_encoding")
    good = next(g for g in result.values() if g.source_file_name == "good")
    assert bad.status == GenomeStatus.FAILED
    assert bad.genes == []
    assert good.status == GenomeStatus.LOADED



# ---------------------------------------------------------------- 数据质量事件(quality_events)


def _events_of(stage, category):
    return [e for e in stage.quality_events if e.category == category]


def _write_text(path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def test_quality_events_empty_for_clean_input(tmp_path):
    file_path = tmp_path / "genomeA.faa"
    _write_fasta(str(file_path), [("g1", "MKV"), ("g2", "MKVLA")])

    stage = GenomeLoadStage()
    stage.run([str(file_path)])

    assert stage.quality_events == []


def test_quality_events_empty_before_run():
    assert GenomeLoadStage().quality_events == []


def test_normalized_sequence_event_lists_applied_operations(tmp_path):
    file_path = tmp_path / "genomeA.faa"
    _write_fasta(str(file_path), [("g1 desc", "mkv*"), ("g2", "MKV")])

    stage = GenomeLoadStage()
    stage.run([str(file_path)])

    events = _events_of(stage, dqr.SEQUENCE_NORMALIZED)
    assert len(events) == 1
    event = events[0]
    assert event.stage == dqr.STAGE_LOAD
    assert event.genome_id == "G00001"
    assert event.genome_name == "genomeA"
    assert event.item == "g1"
    assert event.count == 1
    assert event.detail == "upper-cased, trailing '*' stripped"


def test_normalized_sequence_event_reports_internal_whitespace(tmp_path):
    file_path = tmp_path / "genomeA.faa"
    _write_text(str(file_path), ">g1\nMK V\n>g2\nMKV\n")

    stage = GenomeLoadStage()
    stage.run([str(file_path)])

    events = _events_of(stage, dqr.SEQUENCE_NORMALIZED)
    assert [(e.item, e.detail) for e in events] == [("g1", "internal whitespace removed")]


def test_normalized_sequence_events_are_capped_per_genome(tmp_path):
    file_path = tmp_path / "genomeA.faa"
    _write_fasta(str(file_path), [(f"g{i}", "mkv") for i in range(60)])

    stage = GenomeLoadStage()
    stage.run([str(file_path)])

    events = _events_of(stage, dqr.SEQUENCE_NORMALIZED)
    assert len(events) == dqr.MAX_ITEMS_PER_GROUP + 1
    assert [e.item for e in events[:3]] == ["g0", "g1", "g2"]
    assert events[-1].item == ""
    assert events[-1].count == 10
    assert events[-1].genome_id == "G00001"


def test_record_empty_after_normalization_is_reported(tmp_path):
    file_path = tmp_path / "genomeA.faa"
    _write_fasta(str(file_path), [("g1", "MKV"), ("g2", "*")])

    stage = GenomeLoadStage()
    stage.run([str(file_path)])

    skipped = _events_of(stage, dqr.RECORD_SKIPPED_EMPTY_AFTER_NORMALIZATION)
    assert [e.item for e in skipped] == ["g2"]
    assert skipped[0].genome_name == "genomeA"


def test_empty_sequence_records_are_reported_with_header_token(tmp_path):
    file_path = tmp_path / "genomeA.faa"
    _write_text(str(file_path), ">e1 desc\n>g1\nMKV\n>\n>g2\nMKL\n>last\n")

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])

    skipped = _events_of(stage, dqr.RECORD_SKIPPED_EMPTY)
    assert [e.item for e in skipped] == ["e1", "(empty header)", "last"]
    assert len(result["G00001"].genes) == 2


def test_stray_sequence_lines_before_first_header_are_counted_once(tmp_path):
    file_path = tmp_path / "genomeA.faa"
    _write_text(str(file_path), "MKV\nLKV\n>g1\nMKL\n")

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])

    events = _events_of(stage, dqr.STRAY_SEQUENCE_BEFORE_HEADER)
    assert len(events) == 1
    assert events[0].count == 2
    assert events[0].item == ""
    assert events[0].genome_id == "G00001"
    assert len(result["G00001"].genes) == 1


def test_missing_file_is_reported_as_genome_failed(tmp_path):
    good = tmp_path / "genomeB.faa"
    _write_fasta(str(good), [("g1", "MKV")])
    missing = tmp_path / "genomeA.faa"

    stage = GenomeLoadStage()
    result = stage.run([str(missing), str(good)])

    failed = _events_of(stage, dqr.GENOME_FAILED)
    assert result["G00001"].status == GenomeStatus.FAILED
    assert len(failed) == 1
    assert failed[0].genome_id == "G00001"
    assert failed[0].genome_name == "genomeA"
    assert "does not exist" in failed[0].detail


def test_non_utf8_file_is_reported_as_genome_failed(tmp_path):
    bad = tmp_path / "genomeA.faa"
    bad.write_bytes(b">g1\n\xff\xfe\xfa\n")
    good = tmp_path / "genomeB.faa"
    _write_fasta(str(good), [("g2", "MKV")])

    stage = GenomeLoadStage()
    result = stage.run([str(bad), str(good)])

    failed = _events_of(stage, dqr.GENOME_FAILED)
    assert result["G00001"].status == GenomeStatus.FAILED
    assert result["G00002"].status == GenomeStatus.LOADED
    assert len(failed) == 1
    assert "cannot read file" in failed[0].detail
    assert "UnicodeDecodeError" in failed[0].detail


def test_file_without_valid_sequences_reports_failure_and_skipped_records(tmp_path):
    file_path = tmp_path / "genomeA.faa"
    _write_text(str(file_path), ">e1\n>e2\n")

    stage = GenomeLoadStage()
    result = stage.run([str(file_path)])

    assert result["G00001"].status == GenomeStatus.FAILED
    assert [e.item for e in _events_of(stage, dqr.RECORD_SKIPPED_EMPTY)] == ["e1", "e2"]
    failed = _events_of(stage, dqr.GENOME_FAILED)
    assert len(failed) == 1
    assert failed[0].detail == "no valid sequences parsed"


def test_suspected_nucleotide_genome_is_reported_with_count(tmp_path):
    file_path = tmp_path / "genomeA.fna"
    _write_fasta(str(file_path), [("g1", "ACGT"), ("g2", "ACGTACGT"), ("g3", "ACGTAC")])

    stage = GenomeLoadStage()
    stage.run([str(file_path)])

    events = _events_of(stage, dqr.SUSPECTED_NUCLEOTIDE)
    assert len(events) == 1
    assert events[0].count == 3
    assert events[0].item == ""
    assert "3/3" in events[0].detail
    assert "ACGTUN" in events[0].detail


def test_protein_genome_has_no_suspected_nucleotide_event(tmp_path):
    file_path = tmp_path / "genomeA.faa"
    _write_fasta(str(file_path), [("g1", "MKVLAAG"), ("g2", "MKVLAAGH")])

    stage = GenomeLoadStage()
    stage.run([str(file_path)])

    assert _events_of(stage, dqr.SUSPECTED_NUCLEOTIDE) == []


def test_quality_events_are_reset_on_each_run(tmp_path):
    dirty = tmp_path / "dirty.faa"
    _write_fasta(str(dirty), [("g1", "mkv")])
    clean = tmp_path / "clean.faa"
    _write_fasta(str(clean), [("g2", "MKV")])

    stage = GenomeLoadStage()
    stage.run([str(dirty)])
    assert len(stage.quality_events) == 1

    stage.run([str(clean)])

    assert stage.quality_events == []


def test_quality_events_stay_empty_when_run_raises(tmp_path):
    dirty = tmp_path / "dirty.faa"
    _write_fasta(str(dirty), [("g1", "mkv")])
    invalid = tmp_path / "invalid.faa"
    _write_fasta(str(invalid), [("g2", "MK1V")])

    stage = GenomeLoadStage()
    stage.run([str(dirty)])
    assert stage.quality_events

    with pytest.raises(InvalidSequenceError):
        stage.run([str(invalid)])

    assert stage.quality_events == []


def test_quality_events_use_continued_genome_ids_when_appending(tmp_path):
    first = tmp_path / "first.faa"
    _write_fasta(str(first), [("g1", "MKV")])
    second = tmp_path / "second.faa"
    _write_fasta(str(second), [("g2", "mkv")])

    history = GenomeLoadStage().run([str(first)])
    stage = GenomeLoadStage()
    stage.run([str(second)], existing_genomes=history)

    events = _events_of(stage, dqr.SEQUENCE_NORMALIZED)
    assert [(e.genome_id, e.genome_name, e.item) for e in events] == [("G00002", "second", "g2")]
