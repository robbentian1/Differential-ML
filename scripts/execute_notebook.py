"""Validate and execute the milestone notebook with the current Python kernel."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", nargs="?", default="notebooks/01_bachelier_benchmarks.ipynb")
    args = parser.parse_args()
    notebook_path = root / args.notebook
    # All writable runtime/cache files stay in this project; no global kernel install.
    cache = root / ".cache"
    for name, folder in (
        ("MPLCONFIGDIR", "matplotlib"),
        ("IPYTHONDIR", "ipython"),
        ("JUPYTER_RUNTIME_DIR", "jupyter-runtime"),
    ):
        destination = cache / folder
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(destination)
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    with TemporaryDirectory() as temp:
        kernel_dir = Path(temp) / "courant-project"
        kernel_dir.mkdir()
        (kernel_dir / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "Courant project (current Python)",
                    "language": "python",
                }
            )
        )
        manager = KernelSpecManager(kernel_dirs=[temp])
        client = NotebookClient(
            notebook,
            timeout=180,
            kernel_name="courant-project",
            resources={"metadata": {"path": str(root)}},
            kernel_manager_class="jupyter_client.KernelManager",
        )
        # Supply the temporary kernelspec to this execution only.
        client.create_kernel_manager()
        client.km.kernel_spec_manager = manager
        client.execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, notebook_path)
    print(f"Executed and saved {notebook_path.name}")
