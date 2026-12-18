"""Host-side owner of one LIBERO-PRO simulator subprocess (stdlib + msgpack + numpy only).

The subprocess runs ``python -m services.libero_pro.server`` in ``runtime/envs/libero_pro`` with the
pinned LIBERO-PRO checkout on PYTHONPATH (the package is not pip-installed, so the checkout stays
clean) and ``LIBERO_CONFIG_PATH`` at the runtime-owned config, so LIBERO never prompts for paths.
This module never imports libero, robosuite or mujoco.
"""

from __future__ import annotations

import os
from pathlib import Path

from services.libero_pro.tasks import data_root, layout, runtime_root, source_root
from services.simulator.process import SimulatorProcess


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def libero_pro_python() -> str:
    return os.environ.get("LIBERO_PRO_PYTHON") or str(runtime_root() / "envs" / "libero_pro" / "bin" / "python")


def egl_device_index(sim_gpu) -> str:
    """The simulator GPU's index among EGL devices (NVIDIA EGL follows the nvidia-smi PCI order)."""
    from services.simulator.gpu import physical_gpu_index
    return physical_gpu_index(sim_gpu)


def simulator_environment(sim_gpu, base=None) -> dict[str, str]:
    """Environment for the simulator subprocess: headless EGL rendering on the simulator GPU.

    robosuite 1.4 asserts that MUJOCO_EGL_DEVICE_ID is a substring of a non-empty
    CUDA_VISIBLE_DEVICES, which a GPU UUID would satisfy or fail by accident; the simulator needs no
    CUDA (torch only loads init states), so CUDA_VISIBLE_DEVICES is empty and MUJOCO_EGL_DEVICE_ID
    alone selects the EGL device."""
    env = dict(os.environ if base is None else base)
    for name in ("PYTHONHOME", "CONDA_PREFIX", "RAX_AGENT_TRIAL_ID", "PYOPENGL_PLATFORM"):
        env.pop(name, None)
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "MUJOCO_EGL_DEVICE_ID": egl_device_index(sim_gpu),
        "PYTHONPATH": os.pathsep.join([str(project_root()), str(source_root())]),
        "PYTHONUNBUFFERED": "1",
        "XDG_RUNTIME_DIR": str(runtime_root() / "xdg-runtime"),
        "LIBERO_PRO_SOURCE": str(source_root()),
        "LIBERO_PRO_DATA": str(data_root()),
        "LIBERO_CONFIG_PATH": str(data_root() / "config"),
    })
    if Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").is_file():
        env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    return env


class LiberoProProcess(SimulatorProcess):
    server_module = "services.libero_pro.server"
    policy_version = "libero-pro-mcp"

    def __init__(self, *, output_root: Path, python: str | None = None):
        super().__init__(output_root=output_root, python=python or libero_pro_python())

    def validate_episode(self, task, collection, layout_id, include_depth):
        layout(task, collection, layout_id)

    def environment(self, sim_gpu):
        return simulator_environment(sim_gpu)
