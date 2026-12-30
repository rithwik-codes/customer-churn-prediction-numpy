"""Run this trusted notebook in a new in-process Jupyter kernel, without a server."""
import os
from pathlib import Path
import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager

def main():
    os.chdir(Path(__file__).resolve().parent)
    path = Path("Churn_Prediction.ipynb")
    notebook = nbformat.read(path, as_version=4)
    codes = [c for c in notebook.cells if c.cell_type == "code"]
    manager = InProcessKernelManager()
    manager.start_kernel()
    client = manager.client()
    client.start_channels()
    try:
        for i, cell in enumerate(codes, start=1):
            cell.outputs = []
            cell.metadata.pop("execution", None)
            request = client.execute(cell.source, store_history=True, allow_stdin=False)
            reply = client.get_shell_msg(timeout=60)
            assert reply["parent_header"]["msg_id"] == request
            while True:
                msg = client.get_iopub_msg(timeout=60)
                # A synchronous in-process stream may have no parent header.
                if msg["parent_header"].get("msg_id") not in (None, request):
                    continue
                kind = msg["msg_type"]
                if kind == "status" and msg["content"]["execution_state"] == "idle":
                    break
                if kind in ("stream", "display_data", "execute_result", "error"):
                    cell.outputs.append(nbformat.v4.output_from_msg(msg))
            if reply["content"]["status"] != "ok":
                raise RuntimeError(f"Cell {i} failed\n" + "\n".join(reply["content"]["traceback"]))
            cell.execution_count = reply["content"]["execution_count"]
            assert cell.execution_count == i
            print(f"Executed {i}/{len(codes)}", flush=True)
    finally:
        client.stop_channels()
        manager.shutdown_kernel()
    nbformat.validate(notebook)
    outputs = [o for c in codes for o in c.outputs]
    assert not any(o.output_type == "error" for o in outputs)
    plots = sum("image/png" in o.get("data", {}) for o in outputs)
    assert plots == 4, "Expected embedded figures"
    nbformat.write(notebook, path)
    from preview import export_html
    export_html(notebook)
    print(f"Saved {path} with {len(codes)} executed code cells and {plots} figures.")

if __name__ == "__main__":
    main()
