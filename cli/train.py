"""Command line training entrypoint."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from axial_green_operator.config import load_config, save_config
from axial_green_operator.logging_mixin import LoggingMixin
from axial_green_operator.runner import Runner


class TrainCLI(LoggingMixin):
    """Parse CLI arguments and run an experiment."""

    def __init__(self, argv: Sequence[str] | None = None) -> None:
        self.args = self._parse_args(argv)
        self.work_dir = Path(self.args.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(logger_name="axial_green_operator.cli", work_dir=self.work_dir)

    def run(self) -> None:
        config = load_config(self.args.config)
        save_config(config, self.work_dir / "config_used.json")
        self.logger.info("Loaded config: %s", self.args.config)
        self.logger.info("Work directory: %s", self.work_dir)
        runner = Runner(config=config, work_dir=self.work_dir)
        runner.run()

    @staticmethod
    def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
        parser = argparse.ArgumentParser(
            description="Train the Axial Green-Wrapped Neural Operator."
        )
        parser.add_argument("--config", type=Path, required=True, help="Path to JSON config.")
        parser.add_argument("--work-dir", type=Path, required=True, help="Output work directory.")
        return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    TrainCLI(argv).run()


if __name__ == "__main__":
    main()
