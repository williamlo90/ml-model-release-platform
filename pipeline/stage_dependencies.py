"""Stage the locked Linux wheels and libgomp before the offline Docker build."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
PIPELINE=ROOT/"pipeline"
DEST=ROOT/"data-local/step-7/dependencies"


def main():
    lock=json.loads((PIPELINE/"dependencies.json").read_bytes())
    docker=shutil.which("docker") or "C:/Program Files/Docker/Docker/resources/bin/docker.exe"
    DEST.mkdir(parents=True,exist_ok=True)
    missing=[name for name in lock["files_sha256"] if not (DEST/name).is_file()]
    if missing:
        shutil.copyfile(PIPELINE/"requirements.lock",DEST/"requirements.lock")
        command=("python -m pip download --only-binary=:all: --require-hashes "
                 "--extra-index-url https://download.pytorch.org/whl/cpu "
                 "--dest /stage/wheels -r /stage/requirements.lock "
                 "&& apt-get update && mkdir -p /stage/debs && cd /stage/debs "
                 f"&& apt-get download libgomp1={lock['libgomp_version']}")
        subprocess.run([docker,"run","--rm","--platform","linux/amd64",
                        "--mount",f"type=bind,source={DEST},target=/stage",
                        lock["base_image"],"sh","-c",command],check=True)
    for name,expected in lock["files_sha256"].items():
        actual=hashlib.sha256((DEST/name).read_bytes()).hexdigest()
        if actual!=expected:
            raise ValueError(f"Dependency SHA-256 differs: {name}")
    print(f"Verified {len(lock['files_sha256'])} pinned Linux dependency files.")


if __name__=="__main__":
    main()
