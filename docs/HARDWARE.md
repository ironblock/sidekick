# What's been measured on which Mac

The Neural Engine (ANE) and Core ML behave differently from one chip and
macOS version to the next, and Apple documents little of it. This page
records what has been measured, on which machine, and by whom. A number here
describes the machine it was measured on, and may not hold on another.

sidekick doesn't read this page. What it enforces is in
[DECISIONS.md](DECISIONS.md), and each model's results are in
[MODELS.md](MODELS.md).

## Sources

- **sidekick:** measured by this project through public Core ML.
- **silicon-ledger:** measured by
  [4rg0naut](https://github.com/4rg0naut), who contributed the results in
  [#104](https://github.com/ironblock/sidekick/issues/104). The raw captures
  are in
  [silicon-ledger-public](https://github.com/4rg0naut/silicon-ledger-public/tree/cc8c379dbced92d285bc3743254bf739686aa7ee)
  (MIT licence). Most use a private Apple interface below Core ML, so a
  limit there may not be the limit Core ML applies. Its timings were taken
  while the machines were doing other work.
- **Bryngelson:** Spencer H. Bryngelson,
  [*Apple Neural Engine: Architecture, Programming, and
  Performance*](https://arxiv.org/abs/2606.22283) (2026, CC BY 4.0). It also
  works below Core ML. It marks each claim as measured, read from decompiled
  code, or predicted, and this page says which.

sidekick hasn't reproduced the other two sources' results except where a
section says so.

## Program size

The most weight data one ANE program can hold:

| Chip | macOS | Accepted | Refused | Interface | Source |
|---|---|---|---|---|---|
| M1 Max | 27.0 | 0.964 GiB | 1.022 GiB | Core ML | sidekick (D32) |
| M4 Max | 26.5.2 | 1.110 GiB | not found | Core ML | sidekick (D32) |
| M4 (MacBook Air) | 26.6.2 | 12.27 GiB | not found | private | silicon-ledger |
| M4 (Mac mini) | 27.0.1 | 3.06 GiB | 4 GiB + 4 KiB | private | silicon-ledger |
| M5 Max | 27.0.1 | 3.94 GiB | 4 GiB + 4 KiB | private | silicon-ledger |

- "Refused" by Core ML means the program runs on the CPU without an error.
  The private interface returns an error.
- The two M4 machines have the same ANE generation, and only the one on
  macOS 27.0.1 refused a file over 4 GiB. silicon-ledger concludes that this
  limit comes from macOS 27 and not from the chip.
- This page has no measurement of Core ML's own limit on an M4 or M5 under
  macOS 27.
- silicon-ledger also found a limit on the number of weight tensors. With
  1024×1024 convolutions, the M5 Max compiled 248 and refused 256, and the
  M4 mini compiled 224 and refused 256. The refused program held only
  512 MiB, so this isn't the size limit.

## Programs in use together

On an M1 Max with macOS 27.0, programs reload on nearly every call once
those in active use pass about 2.8 GiB, across all processes. The
measurement is in [open-llm.md](design/open-llm.md#memory-budget).

A likely cause is the ANE's address window. Bryngelson read a 3.5 GiB window
from an M1-family Mac's device tree, and found in decompiled code that the
driver drops the least recently used mappings when the window fills. The
same M1 Max reports the same 3.5 GiB. The gap between 2.8 and 3.5 GiB isn't
explained, and the window's size on other chips isn't recorded here. To read
it on a Mac:

```sh
ioreg -p IODeviceTree -l -w0 -n dart-ane0 -r | grep '"vm-size"'
```

The value is little-endian: `<000000e0>` is 0xE0000000, or 3.5 GiB.

## Speed of reading weights

A chat model reads all of its weights for every token, so this rate sets its
top speed.

| Chip | macOS | Rate | Source |
|---|---|---|---|
| M1 Max | 27.0 | 50 GB/s | sidekick, `tools/probe_ane_limits.py weights` |
| M1 family | not stated per result | 51 GB/s | Bryngelson, measured |
| M4 (MacBook Air) | 26.6.2 | 67 GB/s | silicon-ledger |
| M5 | not stated per result | about 145 GB/s | Bryngelson, measured |
| M5 Max | 27.0.1 | about 160 GB/s | silicon-ledger, which marks this run's timing as not valid for speed claims |

## Compressed weights

Whether smaller weights also run faster depends on whether the ANE reads
them compressed or macOS expands them to fp16 first.

On an M1 Max with macOS 27.0, `tools/probe_ane_limits.py weights` times a
chain of large projections limited by reading weights:

| Format | Size | Time | Speed against fp16 |
|---|---|---|---|
| fp16 | 256 MiB | 5.3 ms | 1.00× |
| int8, one scale per channel | 128 MiB | 2.9 ms | 1.85× |
| 8-bit palettes, one per 16 channels | 129 MiB | 2.9 ms | 1.83× |
| 4-bit palettes, one per 16 channels | 64 MiB | 1.9 ms | 2.83× |

**This disagrees with Bryngelson on int8.** That work measured no speedup
from int8 on the M1, and found the weights expanded to fp16 in memory. Here
int8 is nearly twice as fast. That work used a private interface and was
checked on macOS 26.5, and this used Core ML on macOS 27.0. Which difference
matters isn't known. They agree that 4-bit
palettes are faster on the M1 (2.37× there), and Bryngelson measured all
the compressed formats as 1.6 to 1.8× faster on the M5.

**An 8-bit build can also be slower.** silicon-ledger measured one of a
97M-parameter embedding model against fp16, through Apple's Core AI
framework: 19.48 ms against 4.05 ms on an M4 with macOS 27.0, and 19.11 ms
against 12.17 ms on an M5 Max with macOS 27.0.1. The 8-bit builds were also
split into 13 and 14 pieces on the ANE, where fp16 ran as one, so weight
format alone may not explain the loss. Time the real model.

## Slicing the last axis

On some chips, slicing a tensor's last axis from a nonzero offset overflows
on the ANE: 4,094 comes through exact, and 4,096 becomes infinity. Offset 0
and the other axes are unaffected.

| Chip | Affected | Source |
|---|---|---|
| M1 | yes | Bryngelson, measured |
| M1 Max | yes, through Core ML on macOS 27.0 | sidekick, `tools/probe_ane_limits.py slice` |
| M2 | yes | Bryngelson, measured |
| M3, M4 | no | Bryngelson, read from decompiled code |
| M5 | no | Bryngelson, measured |

## Core ML's fp16 path on the CPU

Its accuracy depends on the machine. [MODELS.md](MODELS.md) has the results
for each model.

## Adding a machine

Run both probes with nothing else busy, and open an issue with their output,
which names the chip and the macOS build. macOS keeps compiled ANE programs
in a system cache that can't be cleared by hand, so expect each `weights`
run to use more than 1 GB of disk for good:

```sh
python tools/probe_ane_limits.py weights
python tools/probe_ane_limits.py slice
```
