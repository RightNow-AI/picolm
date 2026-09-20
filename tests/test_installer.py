import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SourceFetchTests(unittest.TestCase):
    def fetch(self, use_git, complete=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = root / "fixture"
            source = repository / "picolm"
            source.mkdir(parents=True)
            files = {"picolm.c": "source", "model.h": "header", "Makefile": "build"}
            for name, content in files.items():
                if complete or name != "Makefile":
                    (source / name).write_text(content)
            archive = root / "source.tgz"
            with tarfile.open(archive, "w:gz") as bundle:
                bundle.add(repository, arcname="picolm-test-ref")
            commands = root / "bin"
            commands.mkdir()
            git = commands / "git"
            git.write_text(
                '#!/bin/bash\nfor destination in "$@"; do :; done\ncp -R "$FIXTURE_REPO" "$destination"\n'
                if use_git
                else "#!/bin/bash\nexit 1\n"
            )
            curl = commands / "curl"
            curl.write_text(
                '#!/bin/bash\nwhile [ "$1" != "-o" ]; do shift; done\ncp "$FIXTURE_ARCHIVE" "$2"\n'
            )
            git.chmod(0o755)
            curl.chmod(0o755)
            install = root / "install"
            (install / "src").mkdir(parents=True)
            downloads = root / "downloads"
            downloads.mkdir()
            environment = dict(
                os.environ,
                PATH=f"{commands}{os.pathsep}{os.environ['PATH']}",
                PICOLM_DIR=str(install),
                FIXTURE_REPO=str(repository),
                FIXTURE_ARCHIVE=str(archive),
                TMPDIR=str(downloads),
            )
            helpers = (
                (ROOT / "install.sh")
                .read_text()
                .split("# ---- Detect platform ----", 1)[0]
            )
            result = subprocess.run(
                ["bash", "-c", helpers + "\nfetch_picolm_src\n"],
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode == 0, complete, result.stderr)
            self.assertEqual(list(downloads.iterdir()), [])
            if complete:
                for name, content in files.items():
                    self.assertEqual((install / "src" / name).read_text(), content)

    def test_git_checkout(self):
        self.fetch(use_git=True)

    def test_tarball_fallback(self):
        self.fetch(use_git=False)

    def test_incomplete_source_reports_failure(self):
        for use_git in (True, False):
            with self.subTest(use_git=use_git):
                self.fetch(use_git=use_git, complete=False)


if __name__ == "__main__":
    unittest.main()
