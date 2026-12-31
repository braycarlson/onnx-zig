set shell := ["sh", "-c"]
set windows-shell := ["powershell.exe", "-c"]

deepfilternet_digest := "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"
depth_digest := "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
rvm_digest := "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828"
voxlock_chunk_digest := "11093eda6001794ffa03cd018dc343b12848fc739a2f151e26530e0a66f9659a"
voxlock_enroll_digest := "81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29"

[doc('Compile every artifact for Linux and Windows')]
check:
    zig build check

[doc('Run the continuous integration pipeline')]
ci:
    zig build ci
    zig build test:unit -Doptimize=safe

[doc('Run the ONNX node tests and hold the passing list: just conformance [arguments]')]
conformance *arguments:
    zig build conformance -- {{ arguments }}

[doc('Run real networks and compare their outputs with ONNX Runtime')]
conformance-models *arguments:
    zig build conformance:models -- {{ arguments }}

[doc('Build and run every example')]
example:
    zig build example

[doc('Format build.zig, the examples, and every source file')]
fmt:
    zig fmt build.zig examples src

[doc('Run a fuzzer: just fuzz <fuzzer> [seed] [events]')]
fuzz *arguments:
    zig build fuzz -- {{ arguments }}

[doc('Lint build.zig, the examples, and every source file with tigerstyle-lsp')]
lint:
    tigerstyle-lsp check build.zig examples src --format concise

[default]
[doc('List every recipe')]
list:
    @just --list

[doc('Verify the networks conformance:models runs and download any that differ')]
models:
    #!/bin/sh
    set -eu
    directory=models

    fetch() {
        target="$directory/$1"
        digest="$2"

        if [ -f "$target" ] && echo "$digest  $target" | sha256sum --check --status; then
            echo "$target: OK"
            return
        fi

        echo "$target: downloading"
        mkdir -p "$(dirname "$target")"
        curl --fail --location --silent --show-error --retry 5 --output "$target.part" "$3"

        if ! echo "$digest  $target.part" | sha256sum --check --quiet; then
            rm -f "$target.part"
            exit 1
        fi

        mv -f "$target.part" "$target"
        echo "$target: OK"
    }

    fetch rvm_mobilenetv3_fp32.onnx {{ rvm_digest }} https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx

    if [ -d "$directory/deepfilternet3" ]; then
        echo "$directory/deepfilternet3: present"
    else
        fetch DeepFilterNet3_onnx.tar.gz {{ deepfilternet_digest }} https://github.com/Rikorose/DeepFilterNet/raw/v0.5.6/models/DeepFilterNet3_onnx.tar.gz
        rm -rf "${directory:?}/deepfilternet3.part"
        mkdir "$directory/deepfilternet3.part"

        tar --extract --gzip --strip-components=2 --directory "$directory/deepfilternet3.part" \
            --file "$directory/DeepFilterNet3_onnx.tar.gz"

        mv "$directory/deepfilternet3.part" "$directory/deepfilternet3"
        rm "${directory:?}/DeepFilterNet3_onnx.tar.gz"
    fi

    fetch depth_anything_v2_small.onnx {{ depth_digest }} https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx
    fetch voxlock/chunk.onnx {{ voxlock_chunk_digest }} https://huggingface.co/arbazsiddiqui/voxlock/resolve/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/onnx/v2/chunk.onnx
    fetch voxlock/enroll.onnx {{ voxlock_enroll_digest }} https://huggingface.co/arbazsiddiqui/voxlock/resolve/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/onnx/v2/enroll.onnx

[doc('Generate the ONNX node tests into models/onnx')]
node-tests:
    uv run tools/onnx_conformance.py

[doc('Write the ONNX Runtime outputs that conformance:models compares against')]
references: models
    uv run tools/runtime_models.py

[doc('Run every test suite and the format check')]
test:
    zig build test

[doc('Run the unit tests and the tidy check: just test-unit [filter]')]
test-unit filter="":
    zig build test:unit {{ if filter == "" { "" } else { "-Dtest-filter=" + filter } }}
