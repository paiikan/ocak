# Design: one model on several GPUs

Status: accepted 2026-12-29. All steps are done (1 and 3 to 5 are untested on two real cards; 2 ran on an RTX 4060 with an AMD integrated GPU under Windows).

## Goal

Run a model that is too large for one card on two or more cards, on Vulkan. Off by default: without the new option
nothing changes, not even which code runs.

Not a goal: making a model that already fits on one card faster. Splitting it by layers makes replies slightly slower.

## What users get

A layer split helps when part of the model is in system RAM today. Example: Muse Glimmer 30B Q4 (15.7 GB) on a 12 GB
RX 6700 XT writes about 12 tok/s, because part of it is computed by the CPU. On two such cards it would fit into VRAM.
Estimate: 18 to 20 tok/s (models that fit read their weights at 330 to 390 GB/s here, minus the losses below).

MoE models gain when the second card replaces experts in system RAM. No estimate yet; it depends on the model.

## How the model is split

By layers: the first card computes layers 0 to n, hands the result over, the next card computes the rest.

| Way | Data between cards per token | Verdict |
|---|---|---|
| **By layers** | one row of activations (8 to 24 KB) per cut | chosen; works with slow PCIe slots and different cards |
| Every matrix across cards | at least two exchanges per layer | no: at about 0.16 ms per exchange, 48 layers lose about 15 ms per token |
| Experts on the second card | one exchange per MoE layer | same problem, and a layer split already moves experts to the second card |

The hand-over goes through system RAM: read from card A, write to card B. This works between any two cards and drivers.
Sharing memory directly between cards could come later; it saves little for replies.

### Costs, measured on one RX 6700 XT

- **Hand-over:** a submit with read-back takes 0.08 to 0.1 ms, so about 0.2 ms per token and cut. At 20 tok/s that is
  0.4 %.
- **Prompts:** 2048 rows of 4096 values are 32 MB, a few milliseconds per batch. Small next to the batch itself.
- **Idle cards clock down.** This is the main loss. While one card works the other waits, and AMD cards lower their clock.
  The same work, with as much idle time as work time in between:

| Work per step | Without pauses | With pauses | Pauses filled with tiny jobs |
|---|---|---|---|
| 4 ms | 4.2 ms | 7.0 ms (+67 %) | 4.4 ms (+4 %) |
| 11 ms | 10.9 ms | 12.3 ms (+13 %) | 11.6 ms (+6 %) |
| 23 ms | 23.4 ms | 26.4 to 27.4 ms (+13 to 17 %) | 26.0 ms (+11 %) |

  With pauses three times as long as the work, the tiny jobs did not help reliably. They also cost power. So: keep-awake
  jobs only during a reply, and testers measure with and without. Not built for several
  cards yet; `VkContext::hold_clock` does it for one card that waits for the SSD.

## Structure

A new executor, `SplitExec`, holds one ordinary `VkExec` per card and runs them one after the other. The engine sees one
executor, as today.

```
SplitExec
  part 0: VkExec on card A, layers 0..n   (token table, first layers)
  part 1: VkExec on card B, layers n..N   (last layers, output norm, output matrix)
```

`VkExec` is the executor of most supported models. It needs three additions:

1. **Load a range of layers.** Today it always loads all. Layer numbers inside must stay those of the whole model
   (sliding windows, DeepStack, per-layer inputs and draft taps use them).
2. **Start from activations** in place of tokens. Image input already does this.
3. **Stop after the last layer of the range** and return the raw activations, without norm and output matrix.

Why not teach `VkExec` itself about two cards: it has some 60 working buffers and every step uses one device. Each of them
would have to exist per card, in code that all single-card users run.

### What each part owns

| Thing | Where |
|---|---|
| KV cache, recurrent state | with its layers; page tables are uploaded to every card |
| Expert caches, layers in system RAM, CPU share | each part plans its own, with today's code |
| Snapshots, prefix reuse, parked chats, slots | every part does the same operation; KV pages are routed by layer number |
| Kernel choice | per card already: an RX 6000 and an RX 9000 each get their own kernels |
| Vision and audio encoders | the first card with room |
| Sampling | CPU, or the last card for greedy replies |

### Where a model may be cut

- Between any two layers for most models.
- Gemma 4 E2B / E4B: not at all. Their last layers read the KV cache of earlier ones, and these models fit on one card.
- Looped models (Dory, SenseNova Loop): not at all, later rounds use the same weights.

A model that cannot be split loads on one card, with a message that says so.

### Dividing the layers

By free VRAM of each card after its fixed needs (KV cache, working buffers, reserve), using the real size of every layer.
If everything fits, the faster card gets as many layers as possible: every layer on the slower card costs time. If it does
not fit, all cards are filled and the rest goes to system RAM as today. `split.rs` estimates the time per token of every
possible division and takes the shortest.

"Faster" needs a measurement at load time (a few matvecs, as `measure_rates` does for the CPU), because Vulkan reports no
speed.

## Drafts and several cards

A DFlash or DFlash-2 drafter guesses several tokens at once, the model checks them in one step. This fits a split well:
the cards work longer per step, so they lose less to idling, and one hand-over serves several tokens.

- **Drafter alone on the second card** (`--draft-gpu`): the model stays on one card and gets the drafter's memory (about
  2 GB for Muse Glimmer 30B). Also useful with a small old second card. Much smaller than the split, so it comes first.
  Measured on the RX 6700 XT with the drafter of Muse Glimmer 30B: a draft of 15 tokens takes 69 ms with its weights in
  host memory (where they are next to the Q4 model on 12 GB) and 16 ms with them in VRAM.
- **Split model with a drafter:** by default the drafter runs on the last card.

The drafter reads the model's token table and output matrix, and the inputs of several layers. The two tables are shared
buffers today, so a drafter on another card needs its own copy of what is not there. The layer inputs already go through
system RAM.

## Options

| Option | Meaning |
|---|---|
| `--gpus 0,1` / `OCAK_GPUS` | Use these cards, by number or name, in this order. `all` takes every discrete card. Not set: one card, as today |
| `--gpu-split 3,1` / `OCAK_GPU_SPLIT` | Share of the layers per card, in place of the automatic division |
| `--draft-gpu 1` / `OCAK_DRAFT_GPU` | Run the draft model (DFlash, DFlash-2) on this card, with or without a split |

`ocak` and `ocakd` print the division when they load a model. The existing `--gpu` stays as it is; giving both is an error.

**Three and more cards** work the same way: one part per card in `--gpus`, sized by its free memory. The cards take turns
in a reply, so a card more than the model needs costs speed (another hand-over, longer pauses for every card). The
automatic division therefore uses the fewest of the listed cards that hold the model with its context, and says which
ones it left out; `--gpu-split` uses them all. Testable here with three parts on the same card.

## A bug to fix first

Free VRAM is read from the AMD card with the most memory, whichever card Ocak runs on. With two AMD cards, `--gpu 1` can
therefore plan with the other card's memory today. The fix: find the card by its PCI address (`VK_EXT_pci_bus_info`). It is
needed for multi-GPU and helps everybody with two AMD cards now. On Windows and other vendors the driver's own number per
device is used already.

## Steps

Each step is useful by itself and can be released.

| Step | Content | Can be tested here |
|---|---|---|
| **0** | Read free VRAM from the right card | mostly (made-up device folders); real check by a tester |
| **1** | `--draft-gpu`: the drafter on another card | correctness yes, speed no |
| **2** | `SplitExec` for models on `VkExec`: dense and MoE, prompts, replies, long contexts, prefix reuse. `--gpus`, `--gpu-split`, automatic division | correctness yes, speed no |
| **3** | Drafts on a split model (DFlash, MTP, lookup), then several chats at once and images | correctness yes |
| **4** | Both cards at once for long prompts: card A reads the next batch while card B finishes the last one. Up to nearly twice the prompt speed with equal cards | correctness yes, speed no |
| **5** | Qwen4, which has its own executor | correctness yes |

Step 3 is done. Drafts: verifying, rolling back and the layer inputs a DFlash drafter reads go through all cards. The
last card has the drafter or MTP head, and its share of the layers leaves room for the MTP head. With the card used twice,
texts and accepted drafts are those of the unsplit model. Several chats: one step carries a row per chat through all
cards, each of which has the chats' recurrent states and KV rings for its own layers. Pictures and audio: the rows of the
encoder go in where the tokens would, and every card gets their positions and the DeepStack features of its layers.

Step 4 is done: each card has a thread, the rows of a batch go from one to the next through a queue of one batch, and every
card sees the same batches in the same order, so the results are the same bits. With the card used twice both parts were
at work over 96 % of the time (16K tokens, Gemma 3 4B); what two real cards gain has to be measured. Models with a recurrent
state read prompts in pieces of 2048 tokens to keep snapshots, so with batches of 1024 at most a quarter is saved there.

Step 5 is done: `Qwen4VkExec::new_part` loads a range of the layers and plans the experts of that range for its own card
(VRAM, cache, system RAM). The rows between the cards are the residuals of all four hyper-connection streams, and the MTP head is
on the last card. `SplitExec` works with any executor that implements `split::Part`. When both runs keep all experts in system
RAM, everything is the same bits: prompts, steps, drafts, parked chats, several chats, pictures. Otherwise texts can differ in
wording, as they do between cards of different size, because an expert is computed by another kernel in VRAM than from system RAM.

Not planned: HIP, more than one computer, and the other executors with their own code (Nemotron-H, NemoChonk, ZAYA, Xing,
Inkling, GigaChat 4, Ling) until someone asks.

## Testing without a second card

- **The same card twice.** Two contexts on one GPU go through all the code: ranges, hand-over, KV, snapshots. With the same
  kernels the text must be exactly that of the unsplit model. This becomes a normal test, for every supported model.
- **A card and lavapipe** (Vulkan on the CPU): two really different devices with different kernels. The text may differ by
  rounding; the probabilities must agree closely.
- **What this cannot show:** speed, PCIe, drivers with two cards, Windows. Steps 1 to 5 stay marked experimental until
  testers with two equal cards, and with two different ones, have confirmed them. paiikan asked for this feature and for
  mixed generations.

Testers need one command that prints everything: `ocak bench` with `--gpus`, on each card alone and on both.

## Risks

- **Little gain on some setups.** A slow second card can be worse than the CPU share. The load-time measurement should
  prevent that; `ocak bench` shows it.
- **Two devices, one lost.** If either card is lost, the whole model is unloaded and reloaded, as today with one.
- **More paths to keep correct.** The "same card twice" test runs in the normal local check, so a new model or feature
  that breaks the split is noticed at once.
