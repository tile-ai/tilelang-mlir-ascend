"""Device-free target for conformance and deterministic bench tests."""
from types import SimpleNamespace


class Runtime:
    def check_environment(self):
        return {"ok": True, "device": "fixture"}

    def synchronize(self):
        pass

    def flush_cache(self):
        return True

    def read_clocks_mhz(self):
        return None

    def time_callable(self, fn):
        return fn()

    def capture_profile(self, fn, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        fn()
        path = output_dir / "sample.txt"
        path.write_text("sample")
        return path

    def check_fallback(self, fn):
        return {"ok": True}


def create_plugin(manifest):
    return SimpleNamespace(name=manifest.name, manifest=manifest, runtime=Runtime(), hardware=None)
