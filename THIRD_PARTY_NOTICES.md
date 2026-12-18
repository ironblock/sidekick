# Third-party notices

sidekick is MIT-licensed (see `LICENSE`). It includes, or is derived from, the following third-party work under other licenses. Rust crate dependencies carry their own licenses and are not listed here.

## laya

- **Source:** [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya), revision `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`
- **License:** Apache License 2.0 (full text below)
- **What sidekick uses:** `crates/sidekick-embed/src/laya.rs` is a Rust port of `render_options` and `build_sequence` from laya's `rl_common.py`. It is compiled into `sidekickd` and `libsidekick.dylib`.
- **Changes:** translated from Python to Rust. Tokenization goes through the `tokenizers` crate, and the special tokens are resolved from the model's `tokenizer.json`. The option, question and state budgets, cut points and default texts are unchanged. Additions: each text is capped at 16 bytes per token of its budget before tokenizing, which bounds the tokenizer's work; noul labels are parsed from sidekick's `"false: …"` / `"true: …"` request form; and labels that become identical at the token level after shrinking are rejected.

`tools/convert_laya.py` imports `rl_common.py` from a local copy of the checkpoint at the same revision. It does not vendor it.

## gliner2

- **Source:** [fastino-ai/GLiNER2](https://github.com/fastino-ai/GLiNER2), the `gliner2` Python package, version 2.0.0
- **License:** Apache License 2.0 (full text below)
- **What sidekick uses:** `crates/sidekick-embed/src/gliner2.rs` is a Rust port of the classification input layout from `processor.py` (`_transform_schema`, `_format_input_with_mapping`, and the terminal-punctuation rule of `collate_fn_inference`) and of `WhitespaceTokenSplitter`'s pattern from `processing/word_splitter.py`. It is compiled into `sidekickd` and `libsidekick.dylib`.
- **Changes:** translated from Python to Rust. Tokenization goes through the `tokenizers` crate, and the marker tokens are resolved from the model's `tokenizer.json`. The word-splitter pattern's character classes are spelled out to keep Python's `re` semantics under Rust's `regex` crate. The schema layout, marker positions, per-item tokenization, lowercasing and terminal punctuation are unchanged. Additions: one task per request; labels sent as `"key: description"` become gliner2 label descriptions; an over-length text is truncated at the word level before its terminal punctuation is added (gliner2 doesn't truncate by default); each text is capped at 16 bytes per token of the model's maximum before splitting; and empty names, duplicate names and labels identical at the token level are rejected.

`tools/classifier_reference.py` imports the installed `gliner2` package to generate references and the token-id fixture. It does not vendor it.

## Julia-1

- **Source:** [SupersonicLabs/Julia-1](https://huggingface.co/SupersonicLabs/Julia-1), revision `a85b127321d580d65176c89ced8273f305745d85`
- **License:** Apache License 2.0 (full text below)
- **What sidekick uses:** `crates/sidekick-embed/src/laya.rs`'s Julia-1 option rendering (`option_rendering = "julia"`) reproduces the option texts Julia-1's typed API builds (`julia/typed.py`): a choice option's description, score items as given, and `"false"`/`"true"` or both descriptions for noul. It is compiled into `sidekickd` and `libsidekick.dylib`. The sequence around the options is laya's (above), which Julia-1's `julia/data.py` also follows.
- **Changes:** sidekick takes options as candidate labels, so a choice option's description is the text after a label's first `": "`, and the label itself when it has none, which Julia-1's API, where every choice has a description, doesn't allow. An over-long state is truncated, as Julia-1's non-strict mode does; its strict mode, which rejects one, isn't implemented.

`tools/convert_julia.py` and `tools/classifier_reference.py` import `julia/data.py` and `julia/model.py` from a local copy of the checkpoint at the same revision, after checking their sha256. They don't vendor them. `fixtures/classify/julia-1.tokens.json` holds token ids that `julia/data.py` produced.

## Lumma-fev

- **Source:** [FrontiersMind/Lumma-fev-0.1b](https://huggingface.co/FrontiersMind/Lumma-fev-0.1b), revision `085f4705aa860a6404d6cc3ff17de8a2969ac0f4`. Its NOTICE reads: "Lumma-Fev. Copyright 2026 FrontiersMind. Portions of the model and serving code are adapted from work Copyright 2026 Jared Palmer, licensed under the Apache License, Version 2.0."
- **License:** Apache License 2.0 (full text below)
- **What sidekick uses:** the fev format's input builder (docs/design/classify.md, "The fev format") reproduces the row `modeling_fev.py` builds: its `render`, `option_text`, `pack` and `encode`, including the rewrite of `<|name|>` to `<¦name¦>` in request text.
- **Changes:** sidekick takes options as candidate labels, so a choice option is the label as given and a noul question's labels are `false` and `true` (rendered as fev's `no` and `yes`), and a request carries one question. States are strings only.

`tools/classifier_reference.py` imports `modeling_fev.py`, `modeling_nandi.py` and their configuration modules from a local copy of the checkpoint at the same revision, after checking their sha256. It doesn't vendor them. `fixtures/classify/lumma-fev-0.1b.tokens.json` holds token ids that `modeling_fev.py` produced.

## MiniCPM5-2B and SmolLM2-135M-Instruct chat templates

- **Source:** [openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B), revision `f97400052a43d642bbc6e9975e2397e3ae6a6b52` (`chat_template.jinja`), and [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` (the `chat_template` in `tokenizer_config.json`)
- **License:** Apache License 2.0 (full text below)
- **What sidekick uses:** `fixtures/chat-templates/minicpm5-2b.json` and `fixtures/chat-templates/smollm2-135m-instruct.json` hold each checkpoint's chat template verbatim, with the text and token ids transformers' `apply_chat_template` produced for a set of conversations, written by `tools/make_chat_template_fixture.py`. `crates/sidekick-llm/tests/chat_templates.rs` checks sidekick's renderer against them. The templates aren't compiled into `sidekickd`: it reads a model's template from its installed directory.
- **Changes:** none.

## ONNX Runtime

- **Source:** [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)'s prebuilt libraries: release v1.28.3 (`osx-arm64`, `linux-x64` and `linux-aarch64`), from its `onnxruntime-<platform>-1.28.3.tgz` archives, in the `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu` release archives; and version 1.23.2 (`osx-x86_64`, the last Intel macOS build Microsoft published), from the [Microsoft.ML.OnnxRuntime](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime) package on nuget.org, in the `x86_64-apple-darwin` release archive
- **License:** MIT License. The archive's or package's `LICENSE` and `ThirdPartyNotices.txt` ship in each release archive as `ONNXRUNTIME_LICENSE` and `ONNXRUNTIME_THIRD_PARTY_NOTICES.txt`.
- **What sidekick uses:** release archives include the unmodified shared library (`libonnxruntime.dylib` or `.so`) beside `sidekickd`, which loads it at startup only when an `onnx` embedding model is installed, to serve those models (D40). `tools/fetch_onnxruntime.sh` fetches it, with its licence and notices, and checks them against pinned sha256s; its header says where each comes from now that Microsoft's release archives are offline. Nothing from ONNX Runtime is compiled into sidekick.

## fast-decisions

- **Source:** [fastino/fast-decisions](https://huggingface.co/datasets/fastino/fast-decisions), revision `1a33070`
- **License:** Apache License 2.0 (full text below)
- **What sidekick uses:** `fixtures/classify/laya-en.corpus.toml` describes a mechanical translation of the dataset into laya's question format, used to measure laya-en's accuracy on each compute path; `fixtures/classify/laya-typed-decisions.corpus.toml`, `fixtures/classify/julia-1.corpus.toml` and `fixtures/classify/lumma-fev-0.1b.corpus.toml` reuse that translation for laya-typed-decisions, Julia-1 and Lumma-fev-0.1b. `fixtures/classify/gliner2.5-decide.corpus.toml` sends each of its classification heads as a gliner2-format request, to measure GLiNER2.5-Decide's parity on each compute path. The dataset is fetched when a reference is generated, not committed. As text and as token ids, `fixtures/classify/laya-en.tokens.json`, `laya-typed-decisions.tokens.json`, `julia-1.tokens.json` and `lumma-fev-0.1b.tokens.json` each include three of its rows, and `gliner2.5-decide.tokens.json` two.

## Wikipedia articles (chat benchmark; causal-LM calibration and evaluation)

- **Source:** for the causal-LM fixtures, the lead sections of 148 English Wikipedia articles and the opening sections of 2 more; for the chat benchmark, excerpts of the lead sections of 53 more. Each is pinned to the revision it was read from, and every entry's `source` is that revision's permanent link (`https://en.wikipedia.org/w/index.php?title=…&oldid=…`)
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/). Attribution: Wikipedia contributors, as each entry's `attribution` field names the article.
- **What sidekick uses:** `fixtures/causal-lm/calibration.jsonl` holds the lead sections as plain text (MediaWiki's TextExtracts rendering), beside text from this repository and conversations written for it (MIT); the causal-LM converter calibrates its weight quantisation on them. `fixtures/causal-lm/evaluation.jsonl` holds the other two articles' opening sections, one inside a request written for sidekick; the converter grades its builds on them (docs/CONVERTING.md, "Causal language models"). `fixtures/causal-lm/minicpm5-2b.tokens.json` holds the token ids of both. The chat benchmark (docs/CHAT-BENCHMARK.md) asks models for titles and tags of 56 items made from its 53 excerpts, in `fixtures/tasks/chat/titles.jsonl` (30) and `fixtures/tasks/chat/tags.jsonl` (26); each item carries its `source`, `licence` and `attribution`. Its committed results under `docs/data/chat-bench/` hold the models' replies, not the excerpts. Nothing from them is compiled into sidekick or shipped in a model.
- **Changes:** reduced to the lead section, or to the article's first sections (cut at a paragraph), and converted to plain text; otherwise unchanged. `tools/make_causal_lm_fixture.py` records how the causal-LM fixtures were fetched; the benchmark's excerpts are cut from the lead section, also as plain text.

## Verification corpus captures

`fixtures/tasks/verification/captures.jsonl` holds the output of command-line tools run on fixtures written for sidekick (`tools/tasks/capture.py`, `fixtures/tasks/verification/recipes.toml`). That output includes the tools' own help and documentation text, and error messages. The tools are not redistributed: `capture.py` downloads the pinned release binaries in `fixtures/tasks/verification/tools.lock.toml` and checks their sha256.

- **jj** ([jj-vcs/jj](https://github.com/jj-vcs/jj)), releases v0.46.0 and v0.30.0: Apache License 2.0 (full text below). The captures include `jj help` pages and the `jj help -k` documentation for bookmarks, config, filesets, glossary, revsets and templates.
- **dasel** ([TomWright/dasel](https://github.com/TomWright/dasel)), releases v3.11.2, v3.10.1 and v2.8.1: MIT License, "Copyright (c) 2020 Tom Wright" (text below).
- **GitHub CLI** ([cli/cli](https://github.com/cli/cli)), releases v2.95.0 and v2.94.0: MIT License, "Copyright (c) 2019 GitHub Inc." (text below). The captures include `gh --help` pages and help topics.
- **gh-stack** ([github/gh-stack](https://github.com/github/gh-stack)), release v0.2.1: MIT License, "Copyright GitHub, Inc." (text below).
- **jq** ([jqlang/jq](https://github.com/jqlang/jq)), release jq-1.7.1: MIT License, "jq is copyright (C) 2012 Stephen Dolan" (text below). The captures hold only jq's output of sidekick's own data.
- **Node.js** ([nodejs/node](https://github.com/nodejs/node)), release v26.5.0, with its bundled **npm** 11.17.0: Node.js is under the MIT License, "Copyright Node.js contributors. All rights reserved." (text below); npm is under the Artistic License 2.0 (https://github.com/npm/cli/blob/latest/LICENSE). The captures hold their version lines, npm's error messages and one Node.js stack trace for sidekick's own fixture.
- **pnpm** ([pnpm/pnpm](https://github.com/pnpm/pnpm)), release v11.21.0: MIT License, "Copyright (c) 2015-2016 Rico Sta. Cruz and other contributors" and "Copyright (c) 2016-2026 Zoltan Kochan and other contributors" (text below). The captures hold one pnpm error message.
- **Rust** 1.94.1 (cargo and rustc, a rustup toolchain): MIT or Apache-2.0. The captures hold their version lines and the output of `cargo test` on sidekick's own two-test crate.

Host tools also run during capture: git, `/usr/bin/python3`, `/bin/sh` and the C compiler driver `cc` (which links the Rust test binary), with the system's `cat`, `ls`, `mkdir`, `sed`, `head`, `tail` and `grep`. Their output in the captures is git's status, log and diff of sidekick's fixture repositories, Python tracebacks of a sidekick fixture, and single-line shell errors.

The MIT License, as it applies to dasel, the GitHub CLI, gh-stack, jq, Node.js and pnpm, with each project's copyright line above:

```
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

---

                                     Apache License
                               Version 2.0, January 2004
                            http://www.apache.org/licenses/

       TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

       1. Definitions.

          "License" shall mean the terms and conditions for use, reproduction,
          and distribution as defined by Sections 1 through 9 of this document.

          "Licensor" shall mean the copyright owner or entity authorized by
          the copyright owner that is granting the License.

          "Legal Entity" shall mean the union of the acting entity and all
          other entities that control, are controlled by, or are under common
          control with that entity. For the purposes of this definition,
          "control" means (i) the power, direct or indirect, to cause the
          direction or management of such entity, whether by contract or
          otherwise, or (ii) ownership of fifty percent (50%) or more of the
          outstanding shares, or (iii) beneficial ownership of such entity.

          "You" (or "Your") shall mean an individual or Legal Entity
          exercising permissions granted by this License.

          "Source" form shall mean the preferred form for making modifications,
          including but not limited to software source code, documentation
          source, and configuration files.

          "Object" form shall mean any form resulting from mechanical
          transformation or translation of a Source form, including but
          not limited to compiled object code, generated documentation,
          and conversions to other media types.

          "Work" shall mean the work of authorship, whether in Source or
          Object form, made available under the License, as indicated by a
          copyright notice that is included in or attached to the work
          (an example is provided in the Appendix below).

          "Derivative Works" shall mean any work, whether in Source or Object
          form, that is based on (or derived from) the Work and for which the
          editorial revisions, annotations, elaborations, or other modifications
          represent, as a whole, an original work of authorship. For the purposes
          of this License, Derivative Works shall not include works that remain
          separable from, or merely link (or bind by name) to the interfaces of,
          the Work and Derivative Works thereof.

          "Contribution" shall mean any work of authorship, including
          the original version of the Work and any modifications or additions
          to that Work or Derivative Works thereof, that is intentionally
          submitted to Licensor for inclusion in the Work by the copyright owner
          or by an individual or Legal Entity authorized to submit on behalf of
          the copyright owner. For the purposes of this definition, "submitted"
          means any form of electronic, verbal, or written communication sent
          to the Licensor or its representatives, including but not limited to
          communication on electronic mailing lists, source code control systems,
          and issue tracking systems that are managed by, or on behalf of, the
          Licensor for the purpose of discussing and improving the Work, but
          excluding communication that is conspicuously marked or otherwise
          designated in writing by the copyright owner as "Not a Contribution."

          "Contributor" shall mean Licensor and any individual or Legal Entity
          on behalf of whom a Contribution has been received by Licensor and
          subsequently incorporated within the Work.

       2. Grant of Copyright License. Subject to the terms and conditions of
          this License, each Contributor hereby grants to You a perpetual,
          worldwide, non-exclusive, no-charge, royalty-free, irrevocable
          copyright license to reproduce, prepare Derivative Works of,
          publicly display, publicly perform, sublicense, and distribute the
          Work and such Derivative Works in Source or Object form.

       3. Grant of Patent License. Subject to the terms and conditions of
          this License, each Contributor hereby grants to You a perpetual,
          worldwide, non-exclusive, no-charge, royalty-free, irrevocable
          (except as stated in this section) patent license to make, have made,
          use, offer to sell, sell, import, and otherwise transfer the Work,
          where such license applies only to those patent claims licensable
          by such Contributor that are necessarily infringed by their
          Contribution(s) alone or by combination of their Contribution(s)
          with the Work to which such Contribution(s) was submitted. If You
          institute patent litigation against any entity (including a
          cross-claim or counterclaim in a lawsuit) alleging that the Work
          or a Contribution incorporated within the Work constitutes direct
          or contributory patent infringement, then any patent licenses
          granted to You under this License for that Work shall terminate
          as of the date such litigation is filed.

       4. Redistribution. You may reproduce and distribute copies of the
          Work or Derivative Works thereof in any medium, with or without
          modifications, and in Source or Object form, provided that You
          meet the following conditions:

          (a) You must give any other recipients of the Work or
              Derivative Works a copy of this License; and

          (b) You must cause any modified files to carry prominent notices
              stating that You changed the files; and

          (c) You must retain, in the Source form of any Derivative Works
              that You distribute, all copyright, patent, trademark, and
              attribution notices from the Source form of the Work,
              excluding those notices that do not pertain to any part of
              the Derivative Works; and

          (d) If the Work includes a "NOTICE" text file as part of its
              distribution, then any Derivative Works that You distribute must
              include a readable copy of the attribution notices contained
              within such NOTICE file, excluding those notices that do not
              pertain to any part of the Derivative Works, in at least one
              of the following places: within a NOTICE text file distributed
              as part of the Derivative Works; within the Source form or
              documentation, if provided along with the Derivative Works; or,
              within a display generated by the Derivative Works, if and
              wherever such third-party notices normally appear. The contents
              of the NOTICE file are for informational purposes only and
              do not modify the License. You may add Your own attribution
              notices within Derivative Works that You distribute, alongside
              or as an addendum to the NOTICE text from the Work, provided
              that such additional attribution notices cannot be construed
              as modifying the License.

          You may add Your own copyright statement to Your modifications and
          may provide additional or different license terms and conditions
          for use, reproduction, or distribution of Your modifications, or
          for any such Derivative Works as a whole, provided Your use,
          reproduction, and distribution of the Work otherwise complies with
          the conditions stated in this License.

       5. Submission of Contributions. Unless You explicitly state otherwise,
          any Contribution intentionally submitted for inclusion in the Work
          by You to the Licensor shall be under the terms and conditions of
          this License, without any additional terms or conditions.
          Notwithstanding the above, nothing herein shall supersede or modify
          the terms of any separate license agreement you may have executed
          with Licensor regarding such Contributions.

       6. Trademarks. This License does not grant permission to use the trade
          names, trademarks, service marks, or product names of the Licensor,
          except as required for reasonable and customary use in describing the
          origin of the Work and reproducing the content of the NOTICE file.

       7. Disclaimer of Warranty. Unless required by applicable law or
          agreed to in writing, Licensor provides the Work (and each
          Contributor provides its Contributions) on an "AS IS" BASIS,
          WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
          implied, including, without limitation, any warranties or conditions
          of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
          PARTICULAR PURPOSE. You are solely responsible for determining the
          appropriateness of using or redistributing the Work and assume any
          risks associated with Your exercise of permissions under this License.

       8. Limitation of Liability. In no event and under no legal theory,
          whether in tort (including negligence), contract, or otherwise,
          unless required by applicable law (such as deliberate and grossly
          negligent acts) or agreed to in writing, shall any Contributor be
          liable to You for damages, including any direct, indirect, special,
          incidental, or consequential damages of any character arising as a
          result of this License or out of the use or inability to use the
          Work (including but not limited to damages for loss of goodwill,
          work stoppage, computer failure or malfunction, or any and all
          other commercial damages or losses), even if such Contributor
          has been advised of the possibility of such damages.

       9. Accepting Warranty or Additional Liability. While redistributing
          the Work or Derivative Works thereof, You may choose to offer,
          and charge a fee for, acceptance of support, warranty, indemnity,
          or other liability obligations and/or rights consistent with this
          License. However, in accepting such obligations, You may act only
          on Your own behalf and on Your sole responsibility, not on behalf
          of any other Contributor, and only if You agree to indemnify,
          defend, and hold each Contributor harmless for any liability
          incurred by, or claims asserted against, such Contributor by reason
          of your accepting any such warranty or additional liability.

       END OF TERMS AND CONDITIONS

       APPENDIX: How to apply the Apache License to your work.

          To apply the Apache License to your work, attach the following
          boilerplate notice, with the fields enclosed by brackets "[]"
          replaced with your own identifying information. (Don't include
          the brackets!)  The text should be enclosed in the appropriate
          comment syntax for the file format. We also recommend that a
          file or class name and description of purpose be included on the
          same "printed page" as the copyright notice for easier
          identification within third-party archives.

       Copyright [yyyy] [name of copyright owner]

       Licensed under the Apache License, Version 2.0 (the "License");
       you may not use this file except in compliance with the License.
       You may obtain a copy of the License at

           http://www.apache.org/licenses/LICENSE-2.0

       Unless required by applicable law or agreed to in writing, software
       distributed under the License is distributed on an "AS IS" BASIS,
       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
       See the License for the specific language governing permissions and
       limitations under the License.
