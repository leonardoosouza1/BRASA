# The byte bank: a small model that reads, a large bank that remembers

*Design by the project's author, 2026-12-17 and 18. Results measured on one MI300X; one seed each.*

> "This will not be a traditional LLM: we spend resources on training, but in use it is selection."

## The idea

BRASA's weights learn to **read, decide and speak**. Facts live in a **bank of raw bytes** (10 to 20 GB of text) that sits in GPU memory. To answer, the model **selects** from the bank instead of memorizing.

- A new fact is added by putting text in the bank, not by retraining.
- The weights do not need to grow to know more.
- Training is spent on reading and deciding, not on memorizing.

## The pieces, in the order the author asked for them

| # | Piece | What it does | State |
|---|---|---|---|
| 1 | **Bank of bytes** | A suffix array over raw bytes. It finds any byte string of the question and gathers every mention with context to the left and to the right | built |
| 2 | **In GPU memory** | Text and index are loaded into VRAM; the search runs on the GPU | built |
| 3 | **Container of raw blocks** | One file of aligned blocks (text, index, pins) that goes to VRAM in a single copy, with no parsing | built |
| 4 | **Pin board** | A table: string → place in the index + windows already chosen. A later question with the same string skips the search | built |
| 5 | **Cached reading** | The model's state (KV cache) after reading each window. Reading it again costs nothing | built |
| 6 | **Garimpo against noise** | A candidate is kept only if it pays: the surprise it removes, in bits, minus the cost of its length | tested |
| 7 | **Stress decides** | The model's own uncertainty decides when to consult the bank and how much | tested |
| 8 | **Train together with the bank** | Fine-tune the trained model while it sees the bank, so it learns when to trust it | tested |

## The correction that mattered

The first version put a retrieved passage in front of the question and graded it by "is the answer in the passage?". The author's correction:

> "The bank is not the truth. It gives more data and context; the model should know how to navigate it and build the answer."

So the bank became something the model **navigates while it writes**, not a passage to copy.

## Engineering numbers (MI300X)

- 10.26 GB of Brazilian text, 1.6 billion word starts, a 76.5 s build with 16 threads, an 18.25 GB container.
- Loaded into VRAM in 0.8 s (22.6 GB/s).
- A batch of 4,304 questions: 0.30 ms per question on the GPU, 0.59 ms on the CPU. The GPU and CPU windows are identical for 4,304 of 4,304 questions.
- Pins and cached reading never change an answer (byte-identical). The search itself is not the cost: writing the answer is (about 2 s per question).

## What each way of using the bank gave

Model: closed V2 (177 M). "Never taught" means facts the lessons never contained, every third exam row (520 questions). The control consults the bank with **another** question; a way of using the bank counts only if it beats its control.

| How the bank is used | Never-taught facts | Control | Conversations, strict judge (no bank: 27.3 %) |
|---|---|---|---|
| Not used | 26.5 % | | 27.3 % |
| 1,500-byte passage in front of the question | 19.0 % | | 13.8 % |
| Fine-tuned on retrieved passages, then passage in front | — | | 35.6 % (control **37.2 %**) |
| Short sentences shaped like answers ("X é", "ingredientes") | 28.3 % | 23.7 % | 28.3 % (control 28.8 %) |
| Fine-tuned to extract from short sentences, answers planted among distractors | 29.6 % (best of 6) | | no gain |
| Second voice on every byte, keyed on the last bytes written | 26.5 % | 26.5 % | 27.1 % |
| **Navigating from the question** (below) | **31.3 %** | 25.0 % | no gain |

**Navigating from the question.**
- The bank is searched for anchors built from the question: "capital do Paquistão,", "Brasil foi descoberto por", "gato é".
- The words found right after those anchors compete with the first word BRASA would write, and a small learned gate (9 signals, fit outside the exam) picks one. BRASA writes the rest.
- 31 answers turned right and 6 turned wrong (sign test p = 4·10⁻⁵), with no loss on taught facts (72.5 → 73.1 %).
- Examples: "Cabul" → "Islamabad", "Não sei" → "Georgetown" (Guiana), "Vinicius de Moraes" → "Pedro Álvares Cabral". With another question's anchors, the control keeps the wrong answers.

**Why the others failed.**
- A web passage is a mention, not an answer: "bolo de cenoura" finds stories about the cake, not a recipe.
- In front of the question, the model either copies the passage and loops, or learns to ignore it.
- A byte-level voice keyed on what was just written almost never sees the question (0.4 % of bytes).
- When an answer also lives in the model's memory, the cheapest thing a fine-tune can learn is to ignore the text.

**Limits.**
- The right first word is among the bank's 40 best candidates for only 26 % of questions.
- The model is sometimes confidently wrong, so a stress gate based on its own doubt does not open.
- Conversation answers are explanations, where word navigation does not help yet. One seed each.

## Next

1. More anchors and multi-word candidates, ranked by how many independent documents support them (garimpo).
2. Stress by **disagreement**: consult the bank when it contradicts the model with strong support, even if the model is confident.
3. A gate that sends conversation questions to "no bank".
4. Train the model together with the navigation, so it learns when to trust the bank.

The code is in the IARA repository, branch `main`: `crates/iara-brasa/src/byte_memory.rs`, `nav_voice.rs`, `kernels/byte_memory.hip`. Later navigation versions and the research that followed are summarised in the [README](../README.md).
