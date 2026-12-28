"""service.py on Modal: a GPU that is only paid for while grasps are being asked for. How to deploy: README.md.

Deploy it to an environment of its own (`--env graspgen`), away from everything else in the workspace.
"""

import os
from pathlib import Path

import modal

DATA = "/graspgen-data"


def download() -> None:
    from service import GraspGenX

    GraspGenX.download(Path(DATA))


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "libgl1", "libglib2.0-0", "libgomp1")
    .env({"GIT_LFS_SKIP_SMUDGE": "1"})
    .uv_sync(str(Path(__file__).parent))
    .add_local_python_source("service", copy=True)
    .run_function(download)
)
app = modal.App("graspgenx", image=image)


@app.cls(
    gpu="L4",  # the model takes about 1.1 GB; 200 grasps took 0.3 to 1.1 s on a slice of an A100 (2026-12-27)
    secrets=[modal.Secret.from_name("graspgen", required_keys=["GRASPGEN_TOKEN"])],
    max_containers=1,
    scaledown_window=300,
    timeout=300,
)
@modal.concurrent(max_inputs=8)
class Service:
    @modal.enter()
    def load(self) -> None:
        from service import GraspGenX

        self.planner = GraspGenX(Path(DATA))

    @modal.asgi_app()
    def web(self):
        from service import create_app

        return create_app(self.planner, os.environ["GRASPGEN_TOKEN"])
