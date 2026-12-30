"""The Mac package's rules that need no Mac: which licence text ships, and that names agree across files."""
import importlib.util
import plistlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "desktop" / "app" / "bundle"
SPEC = importlib.util.spec_from_file_location("collect_rust_licenses", ROOT / "scripts" / "collect_rust_licenses.py")
licenses = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(licenses)


def test_a_standard_text_stands_in_only_for_a_licence_the_package_offers():
    assert licenses.standard_text("MIT OR Apache-2.0") == "Apache-2.0"
    assert licenses.standard_text("Zlib OR Apache-2.0 OR MIT") == "Apache-2.0"
    assert licenses.standard_text("MIT/Apache-2.0") == "Apache-2.0"
    assert licenses.standard_text("MIT") == "MIT"
    # These stop the build: each needs its own text, or both of two.
    for other in ("GPL-3.0-or-later", "MPL-2.0", "Apache-2.0 AND MIT", "(MIT OR Apache-2.0) AND Unicode-3.0", ""):
        assert licenses.standard_text(other) is None, other
    for name in ("Apache-2.0", "MIT"):
        assert (BUNDLE / "licenses" / f"{name}.txt").is_file()


def test_the_cask_the_app_and_the_script_use_the_same_names():
    info = plistlib.loads((BUNDLE / "Info.plist").read_bytes())
    script = (ROOT / "scripts" / "package_mac_app.sh").read_text()
    cask = (BUNDLE / "qix-app.rb.in").read_text()
    assert f'uninstall quit: "{info["CFBundleIdentifier"]}"' in cask
    assert f'/MacOS/{info["CFBundleExecutable"]}"' in script
    assert (BUNDLE / f'{info["CFBundleIconFile"]}.icns').is_file()
    assert "/v#{version}/qix-#{version}-macos-arm64.dmg" in cask and 'name="qix-${version}-macos-arm64"' in script
