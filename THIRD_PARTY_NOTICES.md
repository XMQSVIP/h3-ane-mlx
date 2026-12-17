# Dependencies and acknowledgements

- [VPIPE](https://github.com/tgo-app-dev/vpipe) inspired the division of work between the Apple Neural Engine and GPU. This project does not install VPIPE, import its code or redistribute its files.
- The runner loads the locally installed Phosphene H3 engine and model files. Phosphene, the H3 runner, model weights and generated Core ML graphs are separate dependencies. No rights to these components are granted here.
- [MLX](https://github.com/ml-explore/mlx/tree/v0.32.5) is the array runtime. Its Metal RMS normalization implementation was a reference for the normalization step in `h3ane/attention.py`. The experimental Q6 path also compiles selected parts of the locally installed MLX Metal headers, including Steel and quantized.h, at runtime. The dense attention kernel in `h3ane/flash.py` uses the MLX Steel attention layout and reduction order as references. The upstream notice follows.
- [coremltools](https://github.com/apple/coremltools) is used to build Core ML graphs on the target Mac.

## MLX v0.32.5

```text
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
