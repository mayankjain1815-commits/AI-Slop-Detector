import importlib.util
import sys
import types
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def _load_modules():
    if "openai" not in sys.modules:
        stub = types.ModuleType("openai")
        stub.OpenAI = object
        stub.types = types.SimpleNamespace(FileObject=object, Batch=object)
        sys.modules["openai"] = stub

    if "utils" not in sys.modules:
        spec = importlib.util.spec_from_file_location("utils", SRC / "utils.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["utils"] = module
        spec.loader.exec_module(module)

    # Force reload so the test sees the current source.
    sys.modules.pop("retrieve_batch", None)
    spec = importlib.util.spec_from_file_location("retrieve_batch", SRC / "retrieve_batch.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["retrieve_batch"] = module
    spec.loader.exec_module(module)
    return module


def test_save_batch_outputs_handles_missing_output_file(tmp_path):
    rb = _load_modules()

    class FakeBatch:
        output_file_id = None
        error_file_id = "err_1"
        id = "batch_123"

    class FakeFiles:
        def content(self, fid):
            assert fid == "err_1"
            return types.SimpleNamespace(text='{"error":"boom"}\n')

    client = types.SimpleNamespace(files=FakeFiles())

    rb.save_batch_outputs(FakeBatch(), client, "batch_123", output_dir=str(tmp_path))

    assert (tmp_path / "errors_batch_123.jsonl").read_text() == '{"error":"boom"}\n'
    assert not (tmp_path / "retrievals_batch_123.jsonl").exists()
