"""Unit tests for the NeoFinance CLI entrypoint and local diagnostics."""

from neofinance import cli


def test_parse_args_defaults():
    args = cli.parse_args([])
    assert args.host is None
    assert args.port is None
    assert args.share is False
    assert args.byok_only is False
    assert args.no_browser is False
    assert args.check is False


def test_parse_args_flags():
    args = cli.parse_args(["--host", "0.0.0.0", "--port", "8080", "--byok-only", "--no-browser", "--check"])
    assert args.host == "0.0.0.0"
    assert args.port == 8080
    assert args.byok_only is True
    assert args.no_browser is True
    assert args.check is True


def test_detect_compute_device_returns_label():
    label = cli.detect_compute_device()
    assert any(token in label for token in ("CUDA", "Apple Silicon", "CPU"))


def test_cli_check_mode_succeeds(capsys):
    rc = cli.main(["--check"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "NeoFinance — Local Environment Check" in captured
    assert "Compute Device:" in captured
    assert "Bundled Models:" in captured
