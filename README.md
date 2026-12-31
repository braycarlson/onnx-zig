# onnx-zig

<p align="center">
    <em>An ONNX runtime written in Zig.</em>
</p>

<p align="center">
    <a href="build.zig.zon"><img alt="zig" src="https://img.shields.io/badge/zig-0.17.1%2B-blue.svg?style=flat-square"></a>
    <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square"></a>
</p>

<p align="center">
    <a href="docs/usage.md"><strong>Documentation</strong></a>
</p>

<br>

onnx-zig loads a model from its protobuf encoding and runs it on the CPU. It has no dependencies other than the standard library. The runtime passes 1,608 of the 1,615 ONNX node tests in version 1.19.1. The outputs of several pretrained networks are also compared with ONNX Runtime.
