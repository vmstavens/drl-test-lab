import pytest

from workflows import over_the_peg as otp


@pytest.mark.parametrize("phase", ("prepare", "check", "qualify", "train"))
def test_preview_leaves_workspace_uncreated(phase, tmp_path, capsys):
    workspace = tmp_path / "unused"
    otp.main([phase, "--workspace", str(workspace)])
    assert "DRY RUN" in capsys.readouterr().out
    assert not workspace.exists()


def test_rejects_mismatched_bundle_before_writing_workspace(tmp_path):
    transfer = tmp_path / "handoff"
    transfer.mkdir()
    (transfer / otp.BUNDLE).write_bytes(b"not the pinned bundle")
    workspace = tmp_path / "experiment"
    with pytest.raises(ValueError, match=otp.BUNDLE):
        otp.prepare(workspace, transfer, otp.read_json(otp.PROFILE))
    assert not workspace.exists()


def test_cpu_checks_use_the_routing_checkout_and_its_own_python(tmp_path, monkeypatch):
    source = tmp_path / "source"
    python = source / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    provenance = tmp_path / "otp-preparation-local/relocation-provenance.json"
    provenance.parent.mkdir()
    provenance.touch()
    monkeypatch.setenv("JAX_PLATFORMS", "cuda")
    monkeypatch.setenv("PYTHONPATH", "/another/checkout")
    monkeypatch.setattr(otp, "verify_source", lambda *_: None)

    def run(command, *, cwd, env, check):
        assert command == [str(python), "-m", "pytest", "-q", *otp.CPU_TESTS]
        assert cwd == source and check
        assert env["JAX_PLATFORMS"] == "cpu"
        assert "PYTHONPATH" not in env

    monkeypatch.setattr(otp.subprocess, "run", run)
    otp.run_phase(tmp_path, "check", otp.read_json(otp.PROFILE), execute=True)


def test_bundled_handoff_uses_pinned_files_without_fetching_lfs(capsys):
    folder = otp.ROOT / "artifacts/over-the-peg"
    otp.main(["prepare"])
    assert str(folder) in capsys.readouterr().out
    hashes = otp.read_json(otp.PROFILE)["sha256"]
    otp.verify_files(folder, hashes, otp.HANDOFF_SCRIPTS)
    manifest = (folder / "SHA256SUMS").read_text()
    for name in (otp.BUNDLE, otp.INPUTS):
        assert f"{hashes[name]}  {name}" in manifest
