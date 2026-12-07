import subprocess


def test_generated_artifacts_are_ignored():
    artifacts = [
        "data/raw/a.png", "data/processed/split.json", "checkpoints/last",
        "nested/model.pt", "nested/model.pth", "model.ckpt", "data/archive.zip",
    ]
    result = subprocess.run(
        ["git", "check-ignore", *artifacts], check=True, capture_output=True, text=True
    )
    assert result.stdout.splitlines() == artifacts
