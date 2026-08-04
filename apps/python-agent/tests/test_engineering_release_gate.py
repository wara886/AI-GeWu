from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_ROOT.parents[1]


def test_release_gate_covers_python_agent_eval_and_vue():
    source = (APP_ROOT / "scripts" / "release_gate.py").read_text(encoding="utf-8")

    assert '"unit-tests"' in source
    assert '"agent-eval-tests"' in source
    assert '"vue-tests"' in source
    assert '"vue-build"' in source
    assert '"vue-build-freshness"' in source
    assert "AGENT_EVAL_ROOT.is_dir()" in source
    assert '"release-baseline"' in source
    assert "repository-license" in source
    assert "LICENSE_PATH" in source
    assert '"working-tree-whitespace"' in source
    assert '"branch-whitespace"' in source
    assert 'quality_base, "HEAD"' in source


def test_ci_uses_the_same_offline_release_gate():
    workflow = (REPO_ROOT / ".github" / "workflows" / "python-agent.yml").read_text(
        encoding="utf-8"
    )

    assert "actions/setup-node@v4" in workflow
    assert "npm ci" in workflow
    assert "npm audit --audit-level=moderate" in workflow
    assert "python scripts/release_gate.py" in workflow


def test_repository_declares_apache_2_license():
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "END OF TERMS AND CONDITIONS" in license_text
    assert "Apache License 2.0" in readme_text
