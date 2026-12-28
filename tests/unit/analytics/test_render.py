"""Unit tests for the local chart-render helper.

Asserts a file is produced from canonical payloads (run_pareto / run_correlations)
and that the helper renders FROM the payload rather than recomputing analytics.
"""

from __future__ import annotations

import importlib.util

import pytest

MATPLOTLIB_AVAILABLE = importlib.util.find_spec("matplotlib") is not None

pytestmark = pytest.mark.skipif(
    not MATPLOTLIB_AVAILABLE, reason="matplotlib not installed"
)


@pytest.fixture(autouse=True)
def _cwd_is_tmp(tmp_path, monkeypatch) -> None:
    """Charts are confined to the cwd; run every test from its own tmp dir."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture()
def pareto_payload() -> dict[str, object]:
    """A backend-realistic run_pareto contract instance."""
    return {
        "run_id": "run_123",
        "project_id": "proj_abc",
        "measures": {
            "quality": "accuracy_score",
            "cost": "cost",
            "latency": "latency_ms",
        },
        "frontier": [
            {
                "config_id": "cfg_1",
                "rank_on_frontier": 1,
                "metrics": {"accuracy_score": 0.9, "cost": 0.02, "latency_ms": 800},
                "is_knee": True,
                "tradeoff_summary": "Best balance.",
            },
            {
                "config_id": "cfg_2",
                "rank_on_frontier": 2,
                "metrics": {"accuracy_score": 0.95, "cost": 0.05, "latency_ms": 1200},
                "is_knee": False,
                "tradeoff_summary": "Highest quality.",
            },
        ],
        "dominated": [
            {
                "config_id": "cfg_3",
                "dominated_by": "cfg_1",
                "reason": "Worse on both axes.",
                "metrics": {"accuracy_score": 0.8, "cost": 0.04, "latency_ms": 1500},
            }
        ],
        "shape": "convex",
        "warnings": [],
    }


@pytest.fixture()
def correlations_payload() -> dict[str, object]:
    """A frozen-v0 run_correlations contract instance."""
    return {
        "run_id": "run_123",
        "method": "pearson",
        "sample_size": 42,
        "measure_correlations": [
            {
                "x": "quality",
                "y": "cost",
                "r": 0.62,
                "p_value": 0.01,
                "strength": "moderate",
            },
            {
                "x": "quality",
                "y": "latency",
                "r": -0.31,
                "p_value": 0.2,
                "strength": "weak",
            },
        ],
        "parameter_correlations": [],
        "warnings": [],
    }


class TestRenderPareto:
    def test_writes_png_file(self, pareto_payload, tmp_path) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        out = tmp_path / "pareto.png"
        try:
            path = render_chart(pareto_payload, "run_pareto", str(out))
        except ChartRenderError as exc:  # pragma: no cover - assertion aid
            pytest.fail(f"realistic backend pareto payload should render: {exc}")

        assert path == str(out.resolve())
        assert out.exists()
        assert out.stat().st_size > 0
        # PNG magic bytes.
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_writes_svg_when_requested(self, pareto_payload, tmp_path) -> None:
        from traigent.analytics.render import render_chart

        out = tmp_path / "pareto.svg"
        path = render_chart(pareto_payload, "run_pareto", str(out))

        assert out.exists()
        assert "<svg" in out.read_text(encoding="utf-8")[:2000]
        assert path == str(out.resolve())

    def test_default_output_path_under_cwd(
        self, pareto_payload, tmp_path, monkeypatch
    ) -> None:
        from traigent.analytics.render import render_chart

        monkeypatch.chdir(tmp_path)
        path = render_chart(pareto_payload, "run_pareto")

        assert path.endswith(".png")
        assert "run_123" in path
        from pathlib import Path

        assert Path(path).exists()

    def test_empty_frontier_raises(self, tmp_path) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        payload = {"run_id": "r", "frontier": [], "dominated": []}
        with pytest.raises(ChartRenderError, match="no plottable points"):
            render_chart(payload, "run_pareto", str(tmp_path / "x.png"))

    def test_does_not_recompute__skips_points_missing_metrics(self, tmp_path) -> None:
        """A frontier point with no usable metrics is skipped, not invented."""
        from traigent.analytics.render import render_chart

        payload = {
            "run_id": "r",
            "measures": {
                "quality": "accuracy_score",
                "cost": "cost",
                "latency": "latency_ms",
            },
            "frontier": [
                {
                    "config_id": "good",
                    "metrics": {
                        "accuracy_score": 0.9,
                        "cost": 0.01,
                        "latency_ms": 100,
                    },
                },
                {"config_id": "bad", "metrics": {"cost": 0.02, "latency_ms": 110}},
            ],
            "dominated": [],
        }
        out = tmp_path / "p.png"
        # Renders fine using only the one plottable point; the incomplete point
        # is dropped rather than back-filled with a computed value.
        path = render_chart(payload, "run_pareto", str(out))
        assert out.exists()
        assert path == str(out.resolve())


class TestRenderCorrelations:
    def test_writes_file_from_correlations(
        self, correlations_payload, tmp_path
    ) -> None:
        from traigent.analytics.render import render_chart

        out = tmp_path / "corr.png"
        path = render_chart(correlations_payload, "run_correlations", str(out))

        assert out.exists()
        assert out.stat().st_size > 0
        assert path == str(out.resolve())

    def test_empty_correlations_raises(self, tmp_path) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        payload = {"run_id": "r", "measure_correlations": []}
        with pytest.raises(ChartRenderError, match="no plottable"):
            render_chart(payload, "run_correlations", str(tmp_path / "x.png"))


class TestRenderValidation:
    def test_unsupported_kind_raises(self, tmp_path) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        with pytest.raises(ChartRenderError, match="Unsupported chart kind"):
            render_chart({}, "histogram", str(tmp_path / "x.png"))  # type: ignore[arg-type]

    def test_unsupported_extension_raises(self, pareto_payload, tmp_path) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        with pytest.raises(ChartRenderError, match="output_path must end in"):
            render_chart(pareto_payload, "run_pareto", str(tmp_path / "x.pdf"))

    def test_non_mapping_payload_raises(self, tmp_path) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        with pytest.raises(ChartRenderError, match="must be a mapping"):
            render_chart(["not", "a", "dict"], "run_pareto")  # type: ignore[arg-type]


class TestOutputConfinement:
    """The destination is confined to the output root and never follows a link."""

    def test_absolute_path_outside_root_refused(
        self, pareto_payload, tmp_path, monkeypatch
    ) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        cwd = tmp_path / "cwd"
        cwd.mkdir()
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        existing = elsewhere / "existing.png"
        existing.write_bytes(b"ORIGINAL")
        monkeypatch.chdir(cwd)

        with pytest.raises(ChartRenderError, match="must stay inside"):
            render_chart(pareto_payload, "run_pareto", str(existing))
        assert existing.read_bytes() == b"ORIGINAL"

    def test_dotdot_escape_refused(self, pareto_payload, tmp_path, monkeypatch) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        cwd = tmp_path / "cwd"
        cwd.mkdir()
        monkeypatch.chdir(cwd)

        with pytest.raises(ChartRenderError):
            render_chart(pareto_payload, "run_pareto", "../escape.png")
        assert not (tmp_path / "escape.png").exists()

    def test_missing_parent_dirs_not_created(self, pareto_payload, tmp_path) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        with pytest.raises(ChartRenderError, match="directory does not exist"):
            render_chart(pareto_payload, "run_pareto", "a/b/c/x.svg")
        assert not (tmp_path / "a").exists()

    def test_relative_path_inside_root_written(self, pareto_payload, tmp_path) -> None:
        from traigent.analytics.render import render_chart

        (tmp_path / "charts").mkdir()
        path = render_chart(pareto_payload, "run_pareto", "charts/p.png")
        assert path == str((tmp_path / "charts" / "p.png").resolve())
        assert (tmp_path / "charts" / "p.png").read_bytes()[:4] == b"\x89PNG"

    def test_output_root_option(self, pareto_payload, tmp_path) -> None:
        from traigent.analytics.render import render_chart

        root = tmp_path / "out"
        root.mkdir()
        path = render_chart(pareto_payload, "run_pareto", "p.png", output_root=root)
        assert path == str((root / "p.png").resolve())

    @pytest.mark.skipif(not hasattr(__import__("os"), "symlink"), reason="symlinks")
    def test_default_name_symlink_not_followed(
        self, pareto_payload, tmp_path, monkeypatch
    ) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        cwd = tmp_path / "cwd"
        cwd.mkdir()
        victim = tmp_path / "victim.txt"
        victim.write_text("keep", encoding="utf-8")
        (cwd / "run_pareto.run_123.png").symlink_to(victim)
        monkeypatch.chdir(cwd)

        with pytest.raises(ChartRenderError):
            render_chart(pareto_payload, "run_pareto")
        assert victim.read_text(encoding="utf-8") == "keep"

    @pytest.mark.skipif(not hasattr(__import__("os"), "symlink"), reason="symlinks")
    def test_symlinked_directory_component_refused(
        self, pareto_payload, tmp_path, monkeypatch
    ) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        cwd = tmp_path / "cwd"
        cwd.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (cwd / "link").symlink_to(outside, target_is_directory=True)
        monkeypatch.chdir(cwd)

        with pytest.raises(ChartRenderError):
            render_chart(pareto_payload, "run_pareto", "link/p.png")
        assert list(outside.iterdir()) == []


class TestSymlinkedRoot:
    """A cwd/output_root reached through a symlink still accepts its own spelling."""

    def test_absolute_path_under_raw_symlinked_root(
        self, pareto_payload, tmp_path
    ) -> None:
        from traigent.analytics.render import render_chart

        real = tmp_path / "real"
        real.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(real, target_is_directory=True)

        path = render_chart(
            pareto_payload, "run_pareto", str(alias / "p.png"), output_root=alias
        )
        assert path == str((real / "p.png").resolve())
        assert (real / "p.png").read_bytes()[:4] == b"\x89PNG"

    def test_absolute_path_under_resolved_root_with_alias_root(
        self, pareto_payload, tmp_path
    ) -> None:
        from traigent.analytics.render import render_chart

        real = tmp_path / "real"
        real.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(real, target_is_directory=True)

        render_chart(
            pareto_payload, "run_pareto", str(real / "q.png"), output_root=alias
        )
        assert (real / "q.png").exists()

    def test_symlinked_cwd_absolute_path(
        self, pareto_payload, tmp_path, monkeypatch
    ) -> None:
        from traigent.analytics.render import render_chart

        real = tmp_path / "real"
        real.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(real, target_is_directory=True)
        monkeypatch.chdir(alias)  # real getcwd() reports the resolved path

        path = render_chart(pareto_payload, "run_pareto", str(alias / "c.png"))
        assert path == str((real / "c.png").resolve())
        assert (real / "c.png").exists()

    def test_alias_dir_pointing_outside_root_refused(
        self, pareto_payload, tmp_path, monkeypatch
    ) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        cwd = tmp_path / "cwd"
        cwd.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (cwd / "link").symlink_to(outside, target_is_directory=True)
        monkeypatch.chdir(cwd)

        with pytest.raises(ChartRenderError):
            render_chart(pareto_payload, "run_pareto", str(cwd / "link" / "x.png"))
        assert list(outside.iterdir()) == []

    def test_filesystem_root_refused(
        self, pareto_payload, tmp_path, monkeypatch
    ) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        monkeypatch.chdir("/")
        with pytest.raises(ChartRenderError, match="filesystem root"):
            render_chart(pareto_payload, "run_pareto", str(tmp_path / "x.png"))
        with pytest.raises(ChartRenderError, match="filesystem root"):
            render_chart(pareto_payload, "run_pareto")

    def test_outside_still_refused_with_alias_root(
        self, pareto_payload, tmp_path
    ) -> None:
        from traigent.analytics.render import ChartRenderError, render_chart

        real = tmp_path / "real"
        real.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(real, target_is_directory=True)
        with pytest.raises(ChartRenderError, match="must stay inside"):
            render_chart(
                pareto_payload,
                "run_pareto",
                str(tmp_path / "x.png"),
                output_root=alias,
            )
