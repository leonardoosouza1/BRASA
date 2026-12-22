# BRASA

**Byte-Raw Adaptive Sequence Architecture.** A language model for Brazilian Portuguese that reads and writes raw bytes: no tokenizer, a vocabulary of the 256 byte values. Trained from scratch.

BRASA is the model; **[IARA](https://github.com/leonardoosouza1/IARA)** is the engine it runs on. IARA is written in Rust with hand-written HIP kernels for AMD GPUs, with no PyTorch and no Python. BRASA's code lives in IARA's `iara-brasa` crate. This repository holds what is specific to the model: its configurations, its results and its design notes.

> 🇧🇷 *Brasa* is an ember. It burns slowly and stays lit.

## Where it stands (2026-12-22)

The best BRASA is the 177 M V2 that read longer and was then closed with lessons and conversation
(2026-12-18). All exams use questions kept apart from training.

| Exam | V2, reading only | V2, closed | V2 long, closed with conversation |
|---|---|---|---|
| Error on held-out text (bits per byte, lower is better) | 1.071 | 0.982 | |
| Taught fact, asked in new words | 0.1 % | 72.5 % | **75.5 %** |
| Fact never taught | 0 % | 26.5 % | 27.5 % |
| Answer is in a short passage | 0 % | 94.2 % | **94.8 %** |
| Says "Não sei" when the passage lacks the answer | 0 % | 96.4 % | **99.6 %** |
| Stops by itself in conversation | 22 % | 100 % | no answer cut off |
| Conversation answer on topic **and** correct (strict judge) | 4.5 % | 27.3 % (27.1 % in the same call as the next column) | **30.7 %** |

- **It now:** answers in Brazilian Portuguese, short, stops by itself, introduces itself as BRASA and says when a text does not hold the answer.
- **It still:** gets most facts wrong in open conversation ("Como se faz um bolo de cenoura?" can still bring onion and garlic), and knows only about a quarter of the facts it was never taught. A 177 M model does not hold many facts. That is why the byte bank below exists.
- **The strict judge:** Qwen2.5-7B grades each answer against a reference answer, with separate marks for topic and facts, and fails answers that loop. Its own checks: the reference against itself 95.5 %, another question's reference 1.5 %, a reference with a planted error 32 % and 37.5 % in the two calls quoted here (it still lets about one error in three pass). An earlier lenient judge gave the closed V2 82 %.
- **One run each.** The difference between the last two columns is small for a 400-question exam.

## Versions

| Version | Size | What changed | Result |
|---|---|---|---|
| Early | 9.4 M – 171 M | byte model, attention, trained on 0.05–1.8 GB of Portuguese | error 1.89 → 1.39 bits per byte |
| V1 | 118 M | first full run on the MI300X | 1.443 |
| V2 | 177 M | window of 4,096 bytes, a liquid layer beside the attention; design chosen with three seeds | 1.227 at a third of its run |
| V2 closed | 177 M | 55,000 steps on clean pt-BR text with document ends marked, 5 % lessons, learning rate falling along a cosine to 1 % of its peak | table above |
| Lessons on top | 177 M | short lesson runs: concentrated lessons, best-of-8 answers, a teacher model (Qwen) | taught facts up to 78 %; no gain in conversation over the closed V2 |
| **V2 long, closed with conversation** | 177 M | the long run read on to step 202,000 (held-out error 0.978), then a closing run of 16,000 steps on 1.2 GB with 10 % lessons and conversation, learning rate falling to 1 % of its peak | strict judge **30.7 %**, taught facts 75.5 %, "Não sei" 99.6 %: the best BRASA so far |
| **Byte bank** | 177 M + 10 GB bank | see below | never-taught facts 26.5 → 31.3 % |
| Published designs compared | 9.4 M | MegaByte and SpaceByte reimplemented in the same trainer, same text and held-out line | none beats BRASA's two scales (below) |
| Norm gains fixed | 9.4 M | the block norm gains started random around zero instead of at 1 | 1.578 → 1.512 bits per byte with gains at 1 (1 seed; below) |

The long V2 run stopped at step 216,000 of about 254,000 planned, when the rented MI300X was no longer available; its learning-rate cosine never reached the end. Training now happens on one RX 6750 XT at home, which trains the 177 M model too slowly for long runs, so new ideas are tested at 9.4 M or on the 177 M model frozen.

### Published byte-level designs, at 9.4 M (2026-12-18 and 19)

We reimplemented the ideas of MegaByte (Yu et al., 2023) and SpaceByte (Slagle, 2024) inside IARA's trainer and compared them with BRASA at about 9.4 M parameters: the same 273 MB of Portuguese text (4,164 steps of 64 x 1,024 bytes), learning rate 4.8e-3 (2.4e-3 was worse for both published designs), the same held-out file read at the last step. Speed is training bytes per second on the RX 6750 XT at step 4,100.

| Design | Parameters | Seeds | Held-out error (bits per byte) | Training bytes/s |
|---|---|---|---|---|
| BRASA plain (one scale) | 9.15 M | 1 | 1.578 | 153,400 |
| **BRASA two scales, word cuts by a fixed rule** | 9.35 M | 3 | **1.532 ± 0.002** | 231,100 |
| SpaceByte (our reimplementation) | 9.15 M | 2 | 1.577 | 300,200 to 300,900 |
| SpaceByte + BRASA's liquid layer | 10.20 M | 2 | 1.541 ± 0.006 | 270,300 to 271,400 |
| MegaByte (our reimplementation) | 9.18 M | 1 | 1.615 | 329,100 |
| MegaByte + liquid layer | 9.71 M | 2 | 1.605 | 320,300 |

- At this size and length, none of the published designs beats BRASA's two scales in quality; both train faster.
- The liquid layer helped both (partly with more parameters).
- Cutting words where a "stress" signal rises instead of at spaces did not beat the fixed rule: 1.535 against 1.532 (3 seeds each).
- Small models, short runs, one text. These runs also carried the norm defect below, and they have not been repeated without it. A first version of this table compared some rows on a second held-out text: the table above reads the same held-out line everywhere.

### The norm gains (2026-12-21 and 22)

While writing a whole-model CPU oracle for the engine, we found that the gains of BRASA's block norms never started at 1. IARA's initialiser gives 1 only to parameters whose name contains `norm`; the block norms are called `ln1`/`ln2`, so their gains were drawn like weights: uniform in ±sqrt(3/d), about ±0.11 at d = 256, half of them negative. Every BRASA so far, the 177 M models included, was trained like this; in the trained 177 M model the block gains still average zero.

Plain 9.4 M, 4,164 steps, learning rate 4.8e-3, one seed, same held-out line:

| Block norm gains start | Held-out error |
|---|---|
| random, as so far | 1.578 |
| **at 1** | **1.512** |
| random size, all positive | 1.574 |
| all 0.1 | 1.575 |

Starting at 1 gives as much as the best architecture change we measured. The sign does not matter, the size does: a block whose gains are about 0.1 contributes almost nothing at the start, and the gains never catch up. One seed: more seeds, a learning-rate sweep and the two-scale design are queued before the default changes.

### Research in progress

Each line runs now on working branches of IARA; none has a final result.

- **A notebook written only with validated facts.** The model would keep a key → value table of checked facts and read it when it answers. With the best model frozen and the right record in front of the question, the best of six reading formats reaches 76.2 % (122 of 160), below the 80 % gate: the frozen model keeps its own guess about real people and places, because its reading lessons used invented names. Next: a reader trained to read records, and records in both directions.
- **Selection instead of generation.** The bank proposes candidate answers and BRASA chooses. Our first scoring rule was biased toward the model's own word: on 700 questions about facts that exist only in the bank, the model alone got 86, the bank's first candidate 592, our word-by-word choice 540, because it took a piece of the bank in only 10 answers (a short known name like "Dublin" beat the long invented one). Unbiased scoring and an arm trained to select are queued.
- **A bridge to a frozen Qwen.** BRASA reads the answer of a frozen Qwen2.5-1.5B as a passage. It helps where BRASA does not know (77 → 136 of 245 never-taught facts where Qwen's text is right) and hurts where it does (244 → 134 of 397 taught facts where Qwen's text is wrong), because BRASA copies any text in front of it. Overall 801 → 723 of 1,435. Next: ask Qwen only when BRASA is unsure.
- **Word hooks as search anchors.** Searching the bank from the rarest word of the question finds the right answer 38.1 points above chance on 536 real never-taught facts, against 8.2 for the current navigation rule and 25.9 for a random word, while reading about ten times more text. Retrieval only, counted on the CPU, no model in the loop.
- **Time scales and the laws.** Liquid neurons grouped by time scale with state carried across windows, and the training laws of the design (stress chooses what to learn, an energy account, sleep that consolidates a notebook, parts that die when they do not pay). Code written, GPU correctness gates pass, first runs queued.

## The byte bank: a small model that reads, a large bank that remembers

Keep the weights small, and let them learn to read, decide and speak. Facts live in a bank of raw bytes in GPU memory, and the model selects from it. Adding a fact means adding text, not retraining.

- **Built:**
  - a suffix array over 10.26 GB of text;
  - a container of raw blocks that loads into the MI300X's memory in 0.8 s;
  - a search at 0.3 ms per question, identical on GPU and CPU;
  - pins that remember earlier searches;
  - a cache of what the model already read.
- **First gain:** navigating from the question. The bank is searched for anchors like "capital do Paquistão," and the words that follow compete with the model's first word; a small learned gate picks. Never-taught facts went from 26.5 % to 31.3 %; a control using another question's anchors gave 25.0 %. "Cabul" became "Islamabad".
- **What did not work, and why:** putting a retrieved passage in front, a byte-level second voice, and fine-tuning on retrieved passages. Each one was measured against its own control.

Full design, numbers and limits: **[docs/BYTE-BANK.md](docs/BYTE-BANK.md)**.

## Run it

Build [IARA](https://github.com/leonardoosouza1/IARA#use-it) (Linux, an AMD GPU, Rust 1.85+, ROCm). Then:

```bash
# Train a BRASA with the V2 shape (bf16 on the MI300X, fp16 on Radeon)
./target/release/iara brasa train --config configs/brasa-v2-177m.json --data text.txt \
  --val-data heldout.txt --batch-size 16 --precision bf16 --lr 2.4e-3 --epochs 1 --output out

# Continue from trained weights with new data (lessons, a closing run)
./target/release/iara brasa train --config configs/brasa-v2-177m.json --init-from out/brasa-step-N.safetensors \
  --data lessons.txt --batch-size 16 --precision bf16 --lr 1e-3 --epochs 1 --output closed

# Write with it
./target/release/iara brasa generate --config configs/brasa-v2-177m.json \
  --checkpoint closed/brasa-step-N.safetensors --prompt "Pergunta: O que é um gato?
Resposta:" --max-bytes 300
```

Lesson format: `Pergunta: …\nResposta: …` and `Texto: …\nPergunta: …\nResposta: …`, documents separated by a blank line. The weights are not published yet.

## Documents

- [Teaching BRASA to answer](docs/LEARNING-TO-ANSWER.md): the first lessons, real answers before and after, and what failed.
- [The byte bank](docs/BYTE-BANK.md): design, engineering, every way of using it with its control.
- [IARA](https://github.com/leonardoosouza1/IARA): the engine, its benchmarks and changelog.

## License

MIT or Apache-2.0, at your choice, like IARA.
