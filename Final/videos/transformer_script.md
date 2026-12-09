# Movie 2: How a transformer works (voice-over script)

**Length:** about 3 min 20 s when read at a relaxed pace (~500 words). The limit is 2–4 min, so there is room to slow down.
**Style:** the same paper cut-out stop-action look as Movie 1. Hudson reads the voice-over, and the pictures are timed to his recording.
**The example the whole movie follows:** the glasses' own LLM (Qwen2.5-1.5B) turning *"what is in front of me?"* into a plan.

## How to record

- Record **one clip per numbered section** (01.m4a, 02.m4a, …). A phone voice memo is fine.
  - One long take also works if you leave about 2 seconds of silence between sections.
- Use a quiet room, and hold the phone about a hand's width from your mouth.
- Don't rush. If you stumble, pause and re-read the sentence; I'll cut the mistake out.
- You can reword anything so it sounds like you. Only the facts need to stay the same.

## The script

| # | Narration (you read this) | On screen (stop-action) |
|---|---|---|
| 1 | My smart glasses understand commands with a **transformer**: the same kind of AI behind ChatGPT, except mine is small enough to run on a 4-gigabyte Arduino. Let's follow one question through it: *"what is in front of me?"* | The glasses and the UNO Q slide in. A paper speech bubble reads "what is in front of me?". |
| 2 | First, the sentence is chopped into **tokens**: whole words or pieces of words. My model, Qwen 2.5, knows about 150,000 of them. "What is in front of me?" becomes seven tokens, and each one is really just a number. | Scissors cut the bubble into 7 paper tiles: `what` `is` `in` `front` `of` `me` `?`. A number stamp lands under each tile (the real token IDs, taken from the board). |
| 3 | Each token number is swapped for a list of **1,536 numbers**, called an **embedding**. Think of it as the word's address in a space of meanings: "mug" and "cup" live close together, and "mug" and "yaw" live far apart. The model also marks *where* each token sits in the sentence, by slightly rotating its list for each position. | Each tile unrolls a long strip of coloured squares. A paper "map" shows mug and cup next to each other and yaw far away. The strips get a small turn, one notch per position. |
| 4 | Now the key idea: **attention**. A word's meaning depends on its neighbours. Each token makes three things: a **query**, "what am I looking for?", a **key**, "what do I have?", and a **value**, "what will I share?". | Each tile sprouts three small cards labelled Q, K and V. |
| 5 | Every token compares its query with the keys of the tokens before it. Strong matches get big weights, and the token mixes in those tokens' values. So "front" pays attention to "in" and "of", and together they mean *a place*. Tokens can only look **backward**, never at words that haven't been written yet. | Yarn strings run from `front` back to the other tiles. Thick yarn goes to `in` and `of`, thin yarn to the rest. A paper wall blocks any string from going forward. |
| 6 | In Class 8, I built **one** attention head that predicted the next stripe on a flag. Qwen has **12 heads** in every layer, and each one learns its own pattern. One might follow grammar while another notices which skill I'm asking for. | The Class 8 flag predictor pops up beside one head. Then 12 small heads fan out, each with differently coloured yarn. |
| 7 | After attention, each token passes through a small **feed-forward network**, where much of what the model learned is stored. Attention plus feed-forward makes one **layer**, and Qwen stacks **28** of them. Layer by layer, the numbers go from spelling, to grammar, to meaning, to *"this person wants the identify skill."* | The strips go through a paper "machine", then up a stack of 28 sheets. Labels appear along the way: spelling, grammar, meaning, "identify!". |
| 8 | At the top, the last token's list is compared with all 150,000 tokens to **score what should come next**. The scores become probabilities. The model picks one token, adds it to the end, and runs everything again, **one token at a time**. On my board, that's about three tokens a second. | A bar chart of the top next-token choices grows (the real probabilities from the board). The winner tile slides onto the end of the row. Then the loop repeats quickly. |
| 9 | Here's my safety trick: before it picks, a **grammar** crosses out every token that would break the plan format. The model can only write real skills, like *identify*, then *say*, so it can't invent one that doesn't exist. | A red marker crosses out the bad bars (made-up words, broken JSON). The plan builds itself as cards: `identify` → `say "{object}"`. |
| 10 | All of this runs on **1.5 billion numbers** learned in training. Squeezed down to 4 bits each, they fit in about **one gigabyte**. And the board remembers the keys and values of my long instruction prompt, so it never has to read it twice. | A big pile of number cards is squashed in a paper press into a small box marked "1 GB". A filing cabinet labelled "remembered prompt (688 tokens)" closes. |
| 11 | So a transformer is really just this: chop the text into tokens, turn them into numbers, let them pay attention to each other, and predict the next token, again and again, until my glasses know what to do. And then they say: *"It looks like a computer mouse."* | A quick recap of the four steps as four paper cards. The glasses, the mouse photo, and the phone's speech bubble. End card. |

## Facts used (so the narration stays true)

| Claim | Value | Source |
|---|---|---|
| Model | Qwen2.5-1.5B-Instruct, 4-bit (Q4_K_M), llama.cpp | Final/PROGRESS.md, Stage 3 |
| Vocabulary | about 150,000 tokens (151,936 slots) | Qwen2.5 model config |
| Embedding size | 1,536 numbers per token | Qwen2.5-1.5B config |
| Layers / heads | 28 layers, 12 attention heads each (sharing 2 key/value heads) | Qwen2.5-1.5B config |
| Feed-forward width | 8,960 | Qwen2.5-1.5B config |
| Position | rotary position embedding (RoPE): the "slight rotation" | Qwen2.5 architecture |
| Speed on the board | about 3 tokens/s writing (3.1 measured, 2.2 with the wake word running) | Final/PROGRESS.md |
| Memory | about 1.1 GB loaded | Final/results/llm_comparison.md |
| Cached prompt | 688 tokens | Final/PROGRESS.md |
| Grammar | GBNF grammar, built from the skill list | smart-glasses/python/grammar.py |

## Real data for the pictures (I'll collect it when making the movie)

- **Token tiles and IDs (scene 2):** from the board's own llama.cpp server (`/tokenize`), so the split is exactly what the glasses see. If Qwen splits a word differently than shown above, I'll change the tiles. The narration says "seven tokens", so I'll check that number too.
- **Next-token bars (scenes 8–9):** the real top choices and probabilities from the board (`n_probs`), with and without the grammar.
- **Attention yarn (scene 5):** llama.cpp doesn't expose attention weights.
  - **Illustrative (default):** I'll make it clear the yarn thicknesses are a picture, not a measurement.
  - **Real:** I could get real weights by running the same model on the laptop with PyTorch. That's a ~3 GB download, so tell me if you want it.
