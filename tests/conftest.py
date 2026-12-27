import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def launch(tmp_path):
    """Run the actual Hydra entry points on deterministic CPU datasets."""

    def command(*args, name="run", evaluation=False, distributed=False):
        root = Path(__file__).resolve().parents[1]
        output = tmp_path / name
        launcher = [sys.executable]
        if distributed:
            launcher += [
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
            ]
        cmd = [
            *launcher,
            "src/eval.py" if evaluation else "src/train.py",
            f"hydra.run.dir={output}",
            "data=synthetic",
            "trainer.max_epochs=1",
            "extras.print_config=false",
            *args,
        ]
        subprocess.run(
            cmd,
            check=True,
            cwd=root,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            timeout=150,
        )
        return output

    return command
