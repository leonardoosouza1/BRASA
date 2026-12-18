# BRASA

**Byte-Raw Adaptive Sequence Architecture.** A language model for Brazilian Portuguese that reads and writes raw bytes: no tokenizer, a vocabulary of the 256 byte values. Trained from scratch.

BRASA is the model; **[IARA](https://github.com/leonardoosouza1/IARA)** is the engine it runs on. IARA is written in Rust with hand-written HIP kernels for AMD GPUs, with no PyTorch and no Python. BRASA's code lives in IARA's `iara-brasa` crate. This repository holds what is specific to the model: its configurations, its results and its design notes.

> 🇧🇷 *Brasa* is an ember. It burns slowly and stays lit.

## Where it stands (2026-12-18)

The 177 M V2, closed on clean Brazilian text with lessons. All exams use questions kept apart from training.

| Exam | V2, reading only | V2, closed |
|---|---|---|
| Error on held-out text (bits per byte, lower is better) | 1.071 | **0.982** |
| Taught fact, asked in new words | 0.1 % | **72.5 %** |
| Answer is in a short passage | 0 % | **94.2 %** |
| Says "Não sei" when the passage lacks the answer | 0 % | **96.4 %** |
| Stops by itself in conversation | 22 % | **100 %** |
| Conversation answer on topic **and** correct (strict judge) | 4.5 % | **27.3 %** |

- **It now:** answers in Brazilian Portuguese, short, stops by itself, introduces itself as BRASA and says when a text does not hold the answer.
- **It still:** gets many facts wrong in open conversation ("Como se faz um bolo de cenoura?" can still bring onion and garlic). A 177 M model does not hold many facts. That is why the byte bank below exists.
- **The strict judge:** Qwen2.5-7B grades each answer against a reference answer, with separate marks for topic and facts, and fails answers that loop. Its own checks: the reference against itself 95.5 %, another question's reference 1.5 %, a reference with a planted error 33 % (it still lets one error in three pass). An earlier lenient judge gave the same model 82 %.

## Versions

| Version | Size | What changed | Result |
|---|---|---|---|
| Early | 9.4 M – 171 M | byte model, attention, trained on 0.05–1.8 GB of Portuguese | error 1.89 → 1.39 bits per byte |
| V1 | 118 M | first full run on the MI300X | 1.443 |
| V2 | 177 M | window of 4,096 bytes, a liquid layer beside the attention; design chosen with three seeds | 1.227 at a third of its run |
| V2 closed | 177 M | 55,000 steps on clean pt-BR text with document ends marked, 5 % lessons, learning rate falling to zero | table above |
| Lessons on top | 177 M | short lesson runs: concentrated lessons, best-of-8 answers, a teacher model (Qwen) | taught facts up to 78 %; no gain in conversation over the closed V2 |
| **V2 long, closed with conversation** | 177 M | the long run read on to step 202,000 (held-out error 0.978), then a closing run with 10 % lessons and conversation | strict judge **30.7 %** (closed V2: 27.1 % in the same call), taught facts 75.5 %, "Não sei" 99.6 %: the best BRASA so far |
| **Byte bank** | 177 M + 10 GB bank | see below | never-taught facts 26.5 → 31.3 % |

The long V2 run (254,000 steps planned) continues on the side: about 170,000 steps done.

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
