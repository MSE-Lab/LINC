"""FileRepository 单元测试。"""
import gzip
import pickle

import pytest

from linc.adapters.storage.file_repo import (
    FileRepository,
    SchemaVersionMismatchError,
    StateCorruptedError,
)
from linc.core.entities import CompleteSSN, Genome, GenomeIntraResult, IncrementalResult, OrthologFamily
from linc.ports.storage_port import RepositoryPort


def test_file_repository_satisfies_protocol(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    assert isinstance(repo, RepositoryPort)


def test_has_methods_false_before_save_true_after(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    assert repo.has_genomes() is False
    repo.save_genomes({"g1": Genome(genome_id="g1", file_path="g1.faa")})
    assert repo.has_genomes() is True


def test_genomes_roundtrip_across_instances(tmp_path):
    state_dir = str(tmp_path / "state")
    repo1 = FileRepository(state_dir)
    genome = Genome(genome_id="g1", file_path="g1.faa", genes=[])
    repo1.save_genomes({"g1": genome})

    # 新建一个实例模拟跨进程重新加载
    repo2 = FileRepository(state_dir)
    loaded = repo2.load_genomes()
    assert loaded["g1"].genome_id == "g1"


def test_intra_results_roundtrip(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    assert repo.load_intra_results() == {}
    result = GenomeIntraResult(genome_id="g1")
    repo.save_intra_results({"g1": result})
    assert repo.has_intra_results()
    assert repo.load_intra_results()["g1"].genome_id == "g1"


def test_join_result_roundtrip(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    assert repo.load_join_result() is None
    result = IncrementalResult(cluster_counter=5)
    repo.save_join_result(result)
    assert repo.has_join_result()
    assert repo.load_join_result().cluster_counter == 5


def test_complete_ssn_roundtrip(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    assert repo.load_complete_ssn() is None
    ssn = CompleteSSN()
    repo.save_complete_ssn(ssn)
    assert repo.has_complete_ssn()
    assert repo.load_complete_ssn() is not None


def test_families_roundtrip(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    assert repo.load_families() == []
    family = OrthologFamily(family_id="OG0000000", component_id=0, member_genes={"g1|1"})
    repo.save_families([family])
    assert repo.has_families()
    assert repo.load_families()[0].family_id == "OG0000000"


def test_input_signature_roundtrip(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    assert repo.load_input_signature() is None
    repo.save_input_signature(["a.faa", "b.faa"])
    assert repo.load_input_signature() == ["a.faa", "b.faa"]


def test_corrupted_state_file_raises_not_treated_as_missing(tmp_path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "genomes.pkl").write_bytes(b"not a valid pickle stream !!!")

    repo = FileRepository(str(state_dir))
    with pytest.raises(StateCorruptedError):
        repo.load_genomes()


def test_save_uses_atomic_replace_leaves_no_tmp_file(tmp_path):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    repo.save_genomes({"g1": Genome(genome_id="g1", file_path="g1.faa")})
    assert not (state_dir / "genomes.pkl.tmp").exists()
    assert (state_dir / "genomes.pkl").exists()


def test_saved_state_file_is_gzip_compressed(tmp_path):
    """状态文件(含分片与清单)应以 gzip 压缩写入, 而非原始 pickle。"""
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    # 构造一段高重复度的长序列, 验证压缩后总文件体积确实小于未压缩 pickle。
    long_sequence = "MK" * 5000
    genome = Genome(
        genome_id="g1",
        file_path="g1.faa",
        genes=[],
    )
    repo.save_genomes({"g1": genome, "_padding": long_sequence})

    manifest_path = state_dir / "genomes.pkl"
    shard_paths = list((state_dir / "genomes").glob("*.pkl"))
    assert manifest_path.exists()
    assert len(shard_paths) == 2

    # 清单与每个分片文件头都应是 gzip magic number, 而不是 pickle 的 opcode。
    for path in [manifest_path, *shard_paths]:
        with open(path, "rb") as fh:
            assert fh.read(2) == b"\x1f\x8b"

    raw_pickle_size = len(pickle.dumps({"g1": genome, "_padding": long_sequence}))
    compressed_size = sum(p.stat().st_size for p in [manifest_path, *shard_paths])
    assert compressed_size < raw_pickle_size


def test_load_falls_back_to_plain_pickle_for_legacy_uncompressed_files(tmp_path):
    """向后兼容: 本次改动之前写入的旧版非压缩pickle文件仍应能正常加载,
    不应被误判为损坏。"""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    genome = Genome(genome_id="g1", file_path="g1.faa")
    legacy_path = state_dir / "genomes.pkl"
    with open(legacy_path, "wb") as fh:
        pickle.dump({"g1": genome}, fh)

    repo = FileRepository(str(state_dir))
    loaded = repo.load_genomes()
    assert loaded["g1"].genome_id == "g1"


def test_gzip_roundtrip_matches_manual_gzip_write(tmp_path):
    """确认 FileRepository 写入的文件能被标准 gzip 工具正常解压, 不是自定义格式。

    注: 文件内容是 `{"__schema_version__": N, "payload": obj}` 包装格式
    (schema 版本标记), 这里需要
    先解出 "payload" 才是真正的 `IncrementalResult` 对象。
    """
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    result = IncrementalResult(cluster_counter=7)
    repo.save_join_result(result)

    path = state_dir / "join_result.pkl"
    with gzip.open(path, "rb") as fh:
        raw = pickle.load(fh)
    assert raw["__schema_version__"] == FileRepository.SCHEMA_VERSION
    assert raw["payload"].cluster_counter == 7


def test_append_audit_log_accumulates_across_calls(tmp_path):
    """append_audit_log 应只追加,
    不覆盖历史记录。"""
    repo = FileRepository(str(tmp_path / "state"))
    assert repo.load_append_history() == []

    repo.append_audit_log({"timestamp": "t1", "new_genome_ids": ["g2"]})
    repo.append_audit_log({"timestamp": "t2", "new_genome_ids": ["g3", "g4"]})

    history = repo.load_append_history()
    assert history == [
        {"timestamp": "t1", "new_genome_ids": ["g2"]},
        {"timestamp": "t2", "new_genome_ids": ["g3", "g4"]},
    ]


def test_append_audit_log_persists_across_instances(tmp_path):
    """跨进程持久化验证: 重新构造一个 FileRepository 实例仍能读到历史记录。"""
    state_dir = str(tmp_path / "state")
    repo1 = FileRepository(state_dir)
    repo1.append_audit_log({"timestamp": "t1", "new_genome_ids": ["g2"]})

    repo2 = FileRepository(state_dir)
    assert repo2.load_append_history() == [{"timestamp": "t1", "new_genome_ids": ["g2"]}]


def test_append_audit_log_is_human_readable_json_lines(tmp_path):
    """存储格式应为 JSON Lines(每行一条独立 JSON 对象), 而非 pickle。"""
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    repo.append_audit_log({"timestamp": "t1", "new_genome_ids": ["g2"]})
    repo.append_audit_log({"timestamp": "t2", "new_genome_ids": ["g3"]})

    path = state_dir / "append_history.jsonl"
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    import json
    assert json.loads(lines[0]) == {"timestamp": "t1", "new_genome_ids": ["g2"]}


def test_schema_version_mismatch_raises_clear_error(tmp_path):
    """持久化文件标记的 schema_version
    与当前代码不一致时, 应抛出 `SchemaVersionMismatchError`(而不是让程序
    继续用缺字段/错类型的旧数据跑下去, 在下游某个随机位置抛出语义不清的
    AttributeError)。"""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    genome = Genome(genome_id="g1", file_path="g1.faa")
    wrapped = {"__schema_version__": 999, "payload": {"g1": genome}}
    with gzip.open(state_dir / "genomes.pkl", "wb") as fh:
        pickle.dump(wrapped, fh)

    repo = FileRepository(str(state_dir))
    with pytest.raises(SchemaVersionMismatchError):
        repo.load_genomes()


def test_schema_version_mismatch_is_subclass_of_state_corrupted_error(tmp_path):
    """`SchemaVersionMismatchError` 应是 `StateCorruptedError` 的子类,
    使 cli.py 中既有的 `except StateCorruptedError` 分支能一并捕获,
    无需额外修改异常处理代码。"""
    assert issubclass(SchemaVersionMismatchError, StateCorruptedError)


def test_legacy_file_without_schema_version_marker_loads_with_warning(tmp_path, caplog):
    """向后兼容: 本次引入 schema_version 标记之前
    写入的旧版文件(无 `__schema_version__` 包装)不应被判定为版本不兼容,
    仅打印 warning 并原样按当前版本继续使用。"""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    genome = Genome(genome_id="g1", file_path="g1.faa")
    # 模拟本次改动之前的写入方式: 不包 __schema_version__ 包装, 直接 pickle
    # 原始数据。
    with gzip.open(state_dir / "genomes.pkl", "wb") as fh:
        pickle.dump({"g1": genome}, fh)

    repo = FileRepository(str(state_dir))
    loaded = repo.load_genomes()
    assert loaded["g1"].genome_id == "g1"


def test_run_id_is_persisted_and_reused_across_saves(tmp_path):
    """同一个 FileRepository 实例内
    多次 save_*() 应共用同一个 run_id, 且跨进程(新实例)复用 resume 场景下
    会读到同一个已落盘的 run_id, 而不是每次都重新生成。"""
    state_dir = str(tmp_path / "state")
    repo1 = FileRepository(state_dir)
    repo1.save_genomes({})
    run_id_1 = repo1._get_or_create_run_id()

    repo1.save_input_signature([("a.faa", 1, 1.0)])
    assert repo1._get_or_create_run_id() == run_id_1

    repo2 = FileRepository(state_dir)
    assert repo2._get_or_create_run_id() == run_id_1


def test_run_id_mismatch_raises_state_corrupted_error(tmp_path):
    """若 state 目录中某个文件的
    run_id 与目录当前的 run_id 不一致(典型场景: 文件被从别处拷贝拼接过),
    加载时应抛出 `StateCorruptedError`, 而不是静默当作同一次运行使用。"""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    genome = Genome(genome_id="g1", file_path="g1.faa")
    wrapped = {
        "__schema_version__": FileRepository.SCHEMA_VERSION,
        "__run_id__": "run-from-another-execution",
        "payload": {"g1": genome},
    }
    with gzip.open(state_dir / "genomes.pkl", "wb") as fh:
        pickle.dump(wrapped, fh)

    repo = FileRepository(str(state_dir))
    with pytest.raises(StateCorruptedError):
        repo.load_genomes()


def test_run_id_consistent_across_multiple_files_in_same_run(tmp_path):
    """同一次运行内保存的多个文件应携带相同的 run_id, 正常加载不应报错。"""
    state_dir = str(tmp_path / "state")
    repo = FileRepository(state_dir)
    repo.save_genomes({})
    repo.save_config({"cutoff_i": 0.5})

    # 正常加载不应抛出任何异常。
    assert repo.load_genomes() == {}
    assert repo.load_config() == {"cutoff_i": 0.5}


def test_config_roundtrip_across_instances(tmp_path):
    """算法参数应可持久化并跨进程
    加载, 供 --resume/--append 校验一致性。"""
    state_dir = str(tmp_path / "state")
    repo1 = FileRepository(state_dir)
    assert repo1.load_config() is None
    repo1.save_config({"cutoff_i": 0.5, "inflation": 1.5})

    repo2 = FileRepository(state_dir)
    assert repo2.load_config() == {"cutoff_i": 0.5, "inflation": 1.5}


def test_corrupted_run_id_raises_state_corrupted_error(tmp_path):
    """run_id.pkl 损坏(空文件)时, _peek_run_id/_get_or_create_run_id 应抛
    StateCorruptedError, 而不是裸的 pickle.EOFError/UnpicklingError。"""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "run_id.pkl").write_bytes(b"")  # 空文件 -> pickle 反序列化失败

    repo = FileRepository(str(state_dir))
    with pytest.raises(StateCorruptedError):
        repo._peek_run_id()
    with pytest.raises(StateCorruptedError):
        repo._get_or_create_run_id()


def test_run_id_wrong_type_raises_state_corrupted_error(tmp_path):
    """run_id.pkl 是合法 pickle 但内容不是 str 时, 同样抛 StateCorruptedError。"""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    with open(state_dir / "run_id.pkl", "wb") as fh:
        pickle.dump(123, fh)

    repo = FileRepository(str(state_dir))
    with pytest.raises(StateCorruptedError):
        repo._peek_run_id()


# ---- 多文件原子批量提交 ----

def _fail_replace_when_dst_endswith(monkeypatch, suffix: str):
    """让 os.replace 在目标路径以 suffix 结尾时抛 OSError(模拟此处崩溃)。"""
    import os

    real_replace = os.replace

    def fake_replace(src, dst, *args, **kwargs):
        if str(dst).endswith(suffix):
            raise OSError(f"simulated crash while replacing {dst}")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fake_replace)


def _seed_old_state(repo: FileRepository) -> None:
    repo.save_genomes({"old": Genome(genome_id="old", file_path="old.faa")})
    repo.save_join_result(IncrementalResult(cluster_counter=1))
    repo.save_config({"v": "old"})


def _new_batch() -> dict:
    return {
        "genomes": {"new": Genome(genome_id="new", file_path="new.faa")},
        "join_result": IncrementalResult(cluster_counter=9),
        "config": {"v": "new"},
    }


def test_commit_state_batch_applies_all_entries_and_leaves_no_residue(tmp_path):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    _seed_old_state(repo)

    repo.commit_state_batch(_new_batch())

    assert set(repo.load_genomes()) == {"new"}
    assert repo.load_join_result().cluster_counter == 9
    assert repo.load_config() == {"v": "new"}
    assert not (state_dir / "commit_pending.json").exists()
    assert list(state_dir.glob("*.new")) == []


def test_commit_state_batch_rejects_unknown_key(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    with pytest.raises(KeyError):
        repo.commit_state_batch({"not_a_state_key": 1})


def test_crash_before_commit_point_keeps_old_state_and_cleans_new_files(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    _seed_old_state(repo)

    # 崩溃发生在写提交标记时: 此时所有 .new 已写好, 但提交点尚未达成。
    _fail_replace_when_dst_endswith(monkeypatch, "commit_pending.json")
    with pytest.raises(OSError):
        repo.commit_state_batch(_new_batch())
    monkeypatch.undo()

    # 旧状态原样可读, 没有任何一个文件被替换。
    fresh = FileRepository(str(state_dir))
    assert set(fresh.load_genomes()) == {"old"}
    assert fresh.load_join_result().cluster_counter == 1
    assert fresh.load_config() == {"v": "old"}

    assert fresh.recover_pending_commit() is True
    assert list(state_dir.glob("*.new")) == []
    assert not (state_dir / "commit_pending.json.tmp").exists()
    assert set(fresh.load_genomes()) == {"old"}
    assert fresh.recover_pending_commit() is False


def test_crash_after_commit_point_is_rolled_forward_on_recover(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    _seed_old_state(repo)

    # 崩溃发生在阶段二: genomes 已改名生效, join_result 改名时崩溃。
    _fail_replace_when_dst_endswith(monkeypatch, "join_result.pkl")
    with pytest.raises(OSError):
        repo.commit_state_batch(_new_batch())
    monkeypatch.undo()

    assert (state_dir / "commit_pending.json").exists()
    # 恢复前确实是新旧混杂状态(这正是要消除的风险)。
    mixed = FileRepository(str(state_dir))
    assert set(mixed.load_genomes()) == {"new"}
    assert mixed.load_join_result().cluster_counter == 1

    recovering = FileRepository(str(state_dir))
    assert recovering.recover_pending_commit() is True

    assert set(recovering.load_genomes()) == {"new"}
    assert recovering.load_join_result().cluster_counter == 9
    assert recovering.load_config() == {"v": "new"}
    assert not (state_dir / "commit_pending.json").exists()
    assert list(state_dir.glob("*.new")) == []


def test_recover_pending_commit_is_idempotent_and_noop_on_clean_state(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    assert repo.recover_pending_commit() is False
    _seed_old_state(repo)
    assert repo.recover_pending_commit() is False
    assert repo.recover_pending_commit() is False
    assert set(repo.load_genomes()) == {"old"}


def test_corrupted_commit_marker_raises_state_corrupted_error(tmp_path):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    (state_dir / "commit_pending.json").write_text("not json {{{", encoding="utf-8")

    with pytest.raises(StateCorruptedError):
        repo.recover_pending_commit()


# ---- 只读检测未完成提交 / 只读模式 ----

def test_has_pending_commit_false_on_clean_state(tmp_path):
    repo = FileRepository(str(tmp_path / "state"))
    assert repo.has_pending_commit() is False
    _seed_old_state(repo)
    assert repo.has_pending_commit() is False


def test_has_pending_commit_true_when_marker_exists(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    _seed_old_state(repo)

    # 崩溃在阶段二: 标记与剩余 .new 都还在。
    _fail_replace_when_dst_endswith(monkeypatch, "join_result.pkl")
    with pytest.raises(OSError):
        repo.commit_state_batch(_new_batch())
    monkeypatch.undo()

    assert (state_dir / "commit_pending.json").exists()
    assert FileRepository(str(state_dir)).has_pending_commit() is True


def test_has_pending_commit_true_for_stray_new_file(tmp_path):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    _seed_old_state(repo)
    (state_dir / "families.pkl.new").write_bytes(b"partial")

    assert repo.has_pending_commit() is True


def test_has_pending_commit_true_for_marker_tmp_file(tmp_path):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    (state_dir / "commit_pending.json.tmp").write_text("{}", encoding="utf-8")

    assert repo.has_pending_commit() is True


def test_has_pending_commit_does_not_modify_disk(tmp_path):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    _seed_old_state(repo)
    (state_dir / "families.pkl.new").write_bytes(b"partial")
    (state_dir / "commit_pending.json.tmp").write_text("{}", encoding="utf-8")
    before = sorted(p.name for p in state_dir.iterdir())

    assert repo.has_pending_commit() is True

    assert sorted(p.name for p in state_dir.iterdir()) == before


def test_read_only_repository_does_not_create_state_dir(tmp_path):
    state_dir = tmp_path / "missing_state"

    repo = FileRepository(str(state_dir), read_only=True)

    assert not state_dir.exists()
    assert repo.has_genomes() is False
    assert repo.has_pending_commit() is False


def test_read_only_load_does_not_create_run_id_file(tmp_path):
    state_dir = tmp_path / "state"
    writer = FileRepository(str(state_dir))
    writer.save_genomes({"g": Genome(genome_id="g", file_path="g.faa")})
    run_id_file = state_dir / "run_id.pkl"
    assert run_id_file.exists()
    run_id_file.unlink()

    reader = FileRepository(str(state_dir), read_only=True)
    genomes = reader.load_genomes()

    assert set(genomes) == {"g"}
    assert not run_id_file.exists()


def test_read_only_load_still_detects_run_id_mismatch(tmp_path):
    state_dir = tmp_path / "state"
    writer = FileRepository(str(state_dir))
    writer.save_genomes({"g": Genome(genome_id="g", file_path="g.faa")})
    with open(state_dir / "run_id.pkl", "wb") as fh:
        pickle.dump("another-run-id", fh)

    reader = FileRepository(str(state_dir), read_only=True)
    with pytest.raises(StateCorruptedError):
        reader.load_genomes()



# ---- fsync 掉电持久性 ----

def _record_fsync_and_replace(monkeypatch):
    """记录 os.fsync(区分文件/目录)与 os.replace(目标文件名)的先后顺序。"""
    import os
    import stat

    events = []
    real_fsync = os.fsync
    real_replace = os.replace

    def fake_fsync(fd):
        kind = "dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        events.append(("fsync", kind))
        return real_fsync(fd)

    def fake_replace(src, dst, *args, **kwargs):
        events.append(("replace", os.path.basename(dst)))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", fake_fsync)
    monkeypatch.setattr(os, "replace", fake_replace)
    return events


def test_save_fsyncs_file_before_replace_and_dir_after(tmp_path, monkeypatch):
    repo = FileRepository(str(tmp_path / "state"))
    repo._get_or_create_run_id()  # run_id.pkl 的创建不属于本用例关注的顺序
    events = _record_fsync_and_replace(monkeypatch)

    repo.save_config({"k": 1})

    assert events == [
        ("fsync", "file"),
        ("replace", "config.pkl"),
        ("fsync", "dir"),
    ]


def test_commit_state_batch_fsync_order(tmp_path, monkeypatch):
    repo = FileRepository(str(tmp_path / "state"))
    repo._get_or_create_run_id()
    events = _record_fsync_and_replace(monkeypatch)

    repo.commit_state_batch({
        "genomes": {"g1": Genome(genome_id="g1", file_path="g1.faa")},
        "config": {"k": 1},
    })

    assert events == [
        # 阶段一: 先写并 fsync 新分片及分片目录, 再各自 fsync 清单/非分片 .new 与 state 目录
        ("fsync", "file"),
        ("fsync", "dir"),
        ("fsync", "file"),
        ("fsync", "file"),
        ("fsync", "dir"),
        # 提交点: 标记内容 fsync -> 改名 -> fsync 目录
        ("fsync", "file"),
        ("replace", "commit_pending.json"),
        ("fsync", "dir"),
        # 阶段二: 逐个改名, 全部完成后 fsync 目录
        ("replace", "genomes.pkl"),
        ("replace", "config.pkl"),
        ("fsync", "dir"),
    ]
    assert not (tmp_path / "state" / "commit_pending.json").exists()


def test_run_id_file_is_fsynced_on_creation(tmp_path, monkeypatch):
    import os

    repo = FileRepository(str(tmp_path / "state"))
    events = _record_fsync_and_replace(monkeypatch)

    repo._get_or_create_run_id()

    assert events == [("fsync", "file"), ("fsync", "dir")]
    assert os.path.exists(tmp_path / "state" / "run_id.pkl")


def test_directory_fsync_oserror_does_not_fail_save(tmp_path, monkeypatch):
    import os
    import stat

    repo = FileRepository(str(tmp_path / "state"))
    real_fsync = os.fsync

    def fake_fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("directory fsync not supported")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fake_fsync)

    repo.save_genomes({"g1": Genome(genome_id="g1", file_path="g1.faa")})
    repo.commit_state_batch({"config": {"k": 2}})

    assert set(FileRepository(str(tmp_path / "state")).load_genomes()) == {"g1"}
    assert FileRepository(str(tmp_path / "state")).load_config() == {"k": 2}


def test_fsynced_files_are_valid_gzip_and_roundtrip(tmp_path):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    repo.save_genomes({"g1": Genome(genome_id="g1", file_path="g1.faa")})
    repo.commit_state_batch({"config": {"k": 3}})

    for name in ("genomes.pkl", "config.pkl"):
        with gzip.open(state_dir / name, "rb") as fh:
            wrapped = pickle.load(fh)
        assert wrapped["__schema_version__"] == FileRepository.SCHEMA_VERSION
    assert FileRepository(str(state_dir)).load_config() == {"k": 3}
    assert not any(p.name.endswith((".tmp", ".new")) for p in state_dir.iterdir())


def test_state_files_are_written_with_configured_gzip_level(tmp_path, monkeypatch):
    seen_levels = []
    real_gzip_file = gzip.GzipFile

    class _RecordingGzipFile(real_gzip_file):
        def __init__(self, *args, **kwargs):
            if kwargs.get("mode") == "wb":
                seen_levels.append(kwargs.get("compresslevel"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(gzip, "GzipFile", _RecordingGzipFile)

    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    repo.save_genomes({"g1": Genome(genome_id="g1", file_path="g1.faa")})
    repo.commit_state_batch({"config": {"k": 1}})

    assert FileRepository.GZIP_COMPRESS_LEVEL == 3
    # 1 个基因组分片 + 1 个 genomes 清单 + 1 个 config = 3 次 gzip 写入
    assert seen_levels == [FileRepository.GZIP_COMPRESS_LEVEL] * 3
    assert FileRepository(str(state_dir)).load_config() == {"k": 1}


def test_gzip_level_does_not_affect_reading_files_written_with_other_levels(tmp_path):
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    repo.save_genomes({"g1": Genome(genome_id="g1", file_path="g1.faa")})

    path = state_dir / "genomes.pkl"
    with gzip.open(path, "rb") as fh:
        wrapped = pickle.load(fh)
    with gzip.GzipFile(str(path), "wb", compresslevel=9) as gz:
        pickle.dump(wrapped, gz)

    assert set(FileRepository(str(state_dir)).load_genomes()) == {"g1"}


# ---- 按基因组不可变分片存储 ----

def test_sharded_append_reuses_historical_shards_without_rewriting(tmp_path, monkeypatch):
    """跨进程增量追加时, 历史基因组与 intra_results 分片应直接复用、不被重写。"""
    state_dir = tmp_path / "state"
    repo1 = FileRepository(str(state_dir))
    repo1.commit_state_batch({
        "genomes": {
            "G00001": Genome(genome_id="G00001", file_path="a.faa"),
            "G00002": Genome(genome_id="G00002", file_path="b.faa"),
        },
        "intra_results": {
            "G00001": GenomeIntraResult(genome_id="G00001", n_genes=10),
            "G00002": GenomeIntraResult(genome_id="G00002", n_genes=20),
        },
    })

    old_genome_shards = {
        p.name: p.stat().st_mtime_ns for p in (state_dir / "genomes").glob("*.pkl")
    }
    old_intra_shards = {
        p.name: p.stat().st_mtime_ns for p in (state_dir / "intra_results").glob("*.pkl")
    }
    assert len(old_genome_shards) == 2
    assert len(old_intra_shards) == 2

    # 新建实例模拟跨进程 --append: 加载历史对象后仅加入 G00003
    repo2 = FileRepository(str(state_dir))
    hist_genomes = repo2.load_genomes()
    hist_intra = repo2.load_intra_results()

    written_paths = []
    real_write = FileRepository._write_wrapped

    def _recording_write(self, target_path, obj):
        written_paths.append(target_path)
        return real_write(self, target_path, obj)

    monkeypatch.setattr(FileRepository, "_write_wrapped", _recording_write)

    repo2.commit_state_batch({
        "genomes": {
            **hist_genomes,
            "G00003": Genome(genome_id="G00003", file_path="c.faa"),
        },
        "intra_results": {
            **hist_intra,
            "G00003": GenomeIntraResult(genome_id="G00003", n_genes=30),
        },
    })

    # 历史分片文件名和 mtime 均未变化, 仅新增了 G00003 的 2 个分片
    for name, mtime in old_genome_shards.items():
        assert (state_dir / "genomes" / name).stat().st_mtime_ns == mtime
    for name, mtime in old_intra_shards.items():
        assert (state_dir / "intra_results" / name).stat().st_mtime_ns == mtime

    shard_writes = [
        p for p in written_paths
        if p.startswith(str(state_dir / "genomes") + "/")
        or p.startswith(str(state_dir / "intra_results") + "/")
    ]
    assert len(shard_writes) == 2
    assert all("G00003." in p for p in shard_writes)

    reloaded = FileRepository(str(state_dir))
    assert set(reloaded.load_genomes()) == {"G00001", "G00002", "G00003"}
    assert reloaded.load_intra_results()["G00003"].n_genes == 30


def test_sharded_overwrite_same_genome_id_writes_new_shard_and_cleans_old(tmp_path):
    """同一 genome_id 重算新对象(--force 等场景)应写新分片并清理旧分片。"""
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    repo.save_intra_results({"G00001": GenomeIntraResult(genome_id="G00001", n_genes=10)})
    old_shards = [p.name for p in (state_dir / "intra_results").glob("*.pkl")]
    assert len(old_shards) == 1

    # 模拟 --resume --force 在新进程中不读取旧缓存直接重算保存
    repo2 = FileRepository(str(state_dir))
    repo2.save_intra_results({"G00001": GenomeIntraResult(genome_id="G00001", n_genes=99)})

    new_shards = [p.name for p in (state_dir / "intra_results").glob("*.pkl")]
    assert len(new_shards) == 1
    assert new_shards != old_shards
    assert FileRepository(str(state_dir)).load_intra_results()["G00001"].n_genes == 99


def test_sharded_crash_recovery_cleans_orphan_and_obsolete_shards(tmp_path, monkeypatch):
    """批量提交在提交点前/后崩溃, 恢复后都只保留生效清单引用的分片。"""
    # 场景 1: 提交点前崩溃 -> 保留旧分片, 清理未提交的新分片
    dir_before = tmp_path / "before"
    repo1 = FileRepository(str(dir_before))
    _seed_old_state(repo1)
    old_shard = next((dir_before / "genomes").glob("*.pkl")).name

    _fail_replace_when_dst_endswith(monkeypatch, "commit_pending.json")
    with pytest.raises(OSError):
        repo1.commit_state_batch(_new_batch())
    monkeypatch.undo()

    # 恢复前新分片虽已写入目录, 但旧分片未受损
    assert len(list((dir_before / "genomes").glob("*.pkl"))) == 2
    fresh1 = FileRepository(str(dir_before))
    assert fresh1.recover_pending_commit() is True
    assert [p.name for p in (dir_before / "genomes").glob("*.pkl")] == [old_shard]
    assert set(fresh1.load_genomes()) == {"old"}

    # 场景 2: 提交点后崩溃 -> 前滚生效并清理过期的旧分片
    dir_after = tmp_path / "after"
    repo2 = FileRepository(str(dir_after))
    _seed_old_state(repo2)
    old_shard_2 = next((dir_after / "genomes").glob("*.pkl")).name

    _fail_replace_when_dst_endswith(monkeypatch, "join_result.pkl")
    with pytest.raises(OSError):
        repo2.commit_state_batch(_new_batch())
    monkeypatch.undo()

    fresh2 = FileRepository(str(dir_after))
    assert fresh2.recover_pending_commit() is True
    remaining = [p.name for p in (dir_after / "genomes").glob("*.pkl")]
    assert len(remaining) == 1 and remaining[0] != old_shard_2
    assert set(fresh2.load_genomes()) == {"new"}


def test_sharded_missing_or_corrupted_shard_raises_state_corrupted_error(tmp_path):
    """清单引用的分片缺失、损坏或 run_id 不匹配时应抛 StateCorruptedError。"""
    state_dir = tmp_path / "state"
    repo = FileRepository(str(state_dir))
    repo.save_genomes({"G00001": Genome(genome_id="G00001", file_path="a.faa")})
    shard_path = next((state_dir / "genomes").glob("*.pkl"))

    # 1. 分片损坏
    shard_path.write_bytes(b"corrupted shard bytes")
    with pytest.raises(StateCorruptedError):
        FileRepository(str(state_dir)).load_genomes()

    # 2. 分片 run_id 不一致
    with gzip.open(shard_path, "wb") as fh:
        pickle.dump(
            {
                "__schema_version__": FileRepository.SCHEMA_VERSION,
                "__run_id__": "foreign-run-id",
                "payload": Genome(genome_id="G00001", file_path="a.faa"),
            },
            fh,
        )
    with pytest.raises(StateCorruptedError):
        FileRepository(str(state_dir)).load_genomes()

    # 3. 分片缺失
    shard_path.unlink()
    with pytest.raises(StateCorruptedError):
        FileRepository(str(state_dir)).load_genomes()


def test_sharded_backward_compatible_with_legacy_monolithic_file_and_empty_dict(tmp_path):
    """旧版单文件 genomes.pkl 仍可正常加载, 再次保存自动切换为分片; 空字典存取与只读模式正常。"""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    legacy_genome = Genome(genome_id="G00001", file_path="a.faa")
    with gzip.open(state_dir / "genomes.pkl", "wb") as fh:
        pickle.dump(
            {
                "__schema_version__": FileRepository.SCHEMA_VERSION,
                "payload": {"G00001": legacy_genome},
            },
            fh,
        )

    reader = FileRepository(str(state_dir), read_only=True)
    loaded = reader.load_genomes()
    assert loaded["G00001"].genome_id == "G00001"
    assert not (state_dir / "genomes").exists()

    # 写入后自动转为分片布局
    writer = FileRepository(str(state_dir))
    writer.save_genomes(loaded)
    assert len(list((state_dir / "genomes").glob("*.pkl"))) == 1
    assert FileRepository(str(state_dir), read_only=True).load_genomes()["G00001"].genome_id == "G00001"

    # 保存空字典应清理旧分片且保持 has_genomes() 为 True
    writer.save_genomes({})
    assert writer.has_genomes() is True
    assert writer.load_genomes() == {}
    assert list((state_dir / "genomes").glob("*.pkl")) == []
