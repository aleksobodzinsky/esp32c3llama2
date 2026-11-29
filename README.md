# ESP32-C3 Llama2.c

Run Andrej Karpathy's [`llama2.c`](https://github.com/karpathy/llama2.c) (`stories260K`) natively on an **ESP32-C3** (400 KB SRAM, no PSRAM) using the Arduino IDE.

## Highlights
- **Zero External Storage / Filesystem:** Model weights (~1.04 MB) and tokenizer (~4 KB) are embedded as `alignas(4)` `const` C headers and streamed directly from Flash (`.rodata`).
- **`int16` Quantized KV Cache:** Cuts KV cache SRAM usage in half (`Q10` fixed-point), enabling a 192-token context window with ~150 KB of free heap remaining.
- **Full On-Device BPE Tokenizer & Sampler:** Supports custom story prompts over Serial with configurable temperature sampling.

## Hardware & Benchmarks
- **Board:** ESP32-C3 SuperMini (RISC-V @ 160 MHz, 4 MB Flash, 400 KB SRAM)
- **Context Length:** 192 tokens, can be expanded modifying MAX_STEPS, though not recommended
- **Free SRAM at Runtime:** ~150 KB
- **Throughput:** ~1.4–1.7 tokens/sec (FP32 weights from QIO Flash)

## Setup & Usage

1. Open `ESP32-C3-stories260k.ino` in **Arduino IDE** with the following **Tools** settings:
   - **Board:** `MakerGO ESP32-C3 SuperMini`
   - **Partition Scheme:** `Huge APP (3MB No OTA/1MB SPIFFS)`
   - **CPU Frequency:** `160MHz (WiFi)`
   - **Flash Mode / Freq:** `QIO` / `80MHz`
   - **USB CDC On Boot:** `Enabled`
2. Upload and open the **Serial Monitor** at **115200 baud** (`Newline` line ending).

## File structure

esp32c3-tinyllama/
├── ESP32-C3-stories260k/
│   ├── ESP32-C3-stories260k.ino
│   ├── stories260K.h
│   └── tok512.h
├── scripts/
│   └── bin2h.py
└── README.md

