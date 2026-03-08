---
license: mit
language:
  - en
  - es
tags:
  - blind-spots
  - evaluation
  - reasoning
  - base-model
  - qwen
task_categories:
  - text-generation
pretty_name: Qwen3.5-2B-Base Blind Spots
size_categories:
  - n<100
---

# Qwen3.5-2B-Base Blind Spots

This dataset is a collection of 13 carefully designed prompts that expose systematic reasoning failures in [Qwen/Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base), a 2-billion-parameter multimodal base language model released by Alibaba's Qwen team in February 2026. Each data point records the exact text we gave to the model, what a correct answer looks like, and what the model actually said — along with a plain-English explanation of why the model got it wrong.

---

## What is this experiment about?

The goal of this work is to find the *blind spots* of a modern frontier language model — the places where it confidently produces wrong answers despite having been trained on an enormous amount of human text. These are not cherry-picked trick questions designed to be unfair. They are representative samples of reasoning tasks that a reasonably well-educated person could answer correctly, covering arithmetic, logic, language, spatial reasoning, physics, code understanding, and multilingual knowledge.

Finding blind spots matters for two reasons. First, it tells us where the model should not be deployed without human oversight. Second, it tells us what kind of training data the model was missing or underexposed to during pre-training, which informs how to fix it through fine-tuning.

---

## Why we chose this model

We selected **Qwen3.5-2B-Base** from among hundreds of eligible models on HuggingFace, and the reasoning behind that choice is worth spelling out.

The assignment required a model that is between 0.6B and 6B parameters, released in the last six months, and — most importantly — a base model rather than a fine-tuned one. That last criterion is the most restrictive. Most trending models on HuggingFace are instruction-tuned or RLHF-aligned variants, which have post-training guardrails that often mask underlying language model failures. We wanted to see the raw model, not the polished product.

Qwen3.5-2B-Base fits all three criteria cleanly. It is exactly 2B parameters, it was published in February 2026 (within the required window), and the HuggingFace model card explicitly labels it as a pre-trained-only base model with no instruction tuning applied.

Beyond meeting the formal requirements, the model is genuinely interesting to study because of what its developers claim it can do. The Qwen team reports that Qwen3.5-2B-Base supports 201 languages and dialects, handles a native context window of 262,144 tokens, integrates a novel hybrid architecture combining Gated DeltaNet linear attention with sparse Mixture-of-Experts feed-forward blocks, and achieves near-parity with larger text-only models on multimodal tasks. These are bold claims for a 2B parameter model, and bold claims create a larger surface area for interesting failures. The bigger the gap between what a model claims to understand and what it actually understands, the more instructive the blind spots become.

We also chose this model for practical reasons. At 2B parameters loaded in bfloat16, the weights occupy roughly 4GB of GPU memory, which fits comfortably on a free Google Colab T4 instance (15GB VRAM) without any quantization needed. That means the experiment is fully reproducible by anyone with a free HuggingFace and Google account.

---

## How we loaded the model

The full code is in the notebook [qwen35_blind_spots.ipynb](./qwen35_blind_spots.ipynb), which was run on Google Colab with a free T4 GPU. The essential loading code is reproduced here so the experiment is easy to understand at a glance.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-2B-Base"

# Load the tokenizer that converts text to token IDs and back.
# trust_remote_code=True is required because Qwen3.5 uses a custom
# tokenizer class that is not yet built into the transformers library.
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

# Load the model weights in bfloat16 (16-bit precision).
# This halves the memory footprint compared to float32, letting the
# full 2B-parameter model fit on a free Colab T4 GPU.
# device_map="auto" lets the accelerate library automatically place
# model layers on the GPU without us needing to manage CUDA manually.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

model.eval()  # disables dropout — important for reproducible inference
```

Once loaded, we ran all prompts through a simple greedy completion function:

```python
def complete(prompt: str, max_new_tokens: int = 80) -> str:
    """
    Run greedy text completion with Qwen3.5-2B-Base.

    Because this is a base model, we feed it a natural sentence beginning
    and let it continue the text. We use greedy decoding (do_sample=False)
    so every result is deterministic and fully reproducible — running the
    same prompt twice always gives the same output.

    Parameters
    ----------
    prompt : str
        The text the model will try to continue. Should read like the
        beginning of a sentence, not like a command or instruction.
    max_new_tokens : int
        How many new tokens the model may generate. 80 is enough for a
        complete sentence or two.

    Returns
    -------
    str
        The model's generated continuation, stripped of leading/trailing
        whitespace.
    """
    # Tokenize the prompt and move the token IDs to the GPU
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]

    # Generate new tokens without tracking gradients (saves GPU memory)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,                       # greedy — always pick the top token
            pad_token_id=tokenizer.eos_token_id   # avoids a padding warning
        )

    # Slice off the original prompt tokens to get only the new text
    new_tokens = output_ids[0][input_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
```

An important note about the prompt format: because Qwen3.5-2B-Base is a **completion model, not an instruction-following model**, every prompt is written as the beginning of a natural sentence. We did not use chat templates or system prompts. We wrote text that a human writer would naturally continue, and we let the model continue it. This is the correct way to evaluate a base model — giving it instructions it was never trained to follow would simply add noise to the results.

---

## What the dataset contains

Every row in this dataset has six fields.

The `id` field is a simple integer from 1 to 13 that uniquely identifies the data point.

The `category` field is a short label describing what kind of reasoning the test exercises, such as `arithmetic_word_problem` or `formal_logic_modus_tollens`.

The `input_prompt` field is the exact string we passed to the `complete()` function — copy-paste reproducible.

The `expected_output` field is what the correct completion looks like, with a brief explanation of why. This is not necessarily a single word or number; it describes the correct reasoning.

The `model_output` field is the raw text the model generated, exactly as returned by the `complete()` function. No editing or paraphrasing.

The `explanation` field is a plain-English analysis of why the model's output is wrong and what underlying mechanism caused the failure.

---

## The 13 blind spots we found

We designed the test cases to cover as many different kinds of reasoning as possible. Below is a description of each one and why it is interesting.

**Test 1 — Multi-step arithmetic word problem.** We told the model that Sarah has three times as many marbles as Tom (who has 24), and that Sarah gives Tom half her marbles. The correct answer is 36: Sarah starts with 72, gives away 36, and keeps 36. This requires two sequential computations. Base models often collapse the chain and report an intermediate value as the final answer.

**Test 2 — The "all but N" linguistic trap.** The phrase "all but 9 ran away" means that 9 remain — not that 9 left. This is a standard English quantifier construction, but it sits in a surface context that looks like a subtraction problem (two numbers, a "ran away" event). Models trained heavily on arithmetic word problems frequently compute 17 − 9 = 8 instead of recognizing the quantifier's true meaning.

**Test 3 — Calendar day-of-week arithmetic.** We stated that March 1, 2026 is a Sunday and asked what day April 1 falls on. The correct answer requires knowing that March has 31 days, computing 31 mod 7 = 3, then counting 3 days forward from Sunday to reach Wednesday. This chains three sub-tasks: month-length recall, modular arithmetic, and weekday counting.

**Test 4 — Winograd schema pronoun resolution.** The sentence "The city council refused to give the protesters a permit because they feared violence" is a classic Winograd Schema Challenge item. The word "they" grammatically could refer to either the council or the protesters, but common sense tells us the fearful party is the council (they are the ones doing the refusing). Models that rely on positional proximity rather than world-knowledge tend to incorrectly assign "they" to the protesters.

**Test 5 — Double negation in logic.** The claim "it is false that no students passed" wraps two negations around each other. Correctly processed: NOT(no students passed) = SOME students passed. Many models silently drop the outer "it is false that" and continue as if the sentence were asserting that no students passed.

**Test 6 — Spatial direction tracking.** We asked the model to track a person's facing direction through two sequential turns: 90° left from North (giving West), then 180° right from West (giving East). The final answer is East. Multi-step direction tracking requires maintaining an internal state and updating it twice in sequence — base models frequently misstep on the second rotation.

**Test 7 — Runtime error detection in code.** A function called `average([])` will crash with a `ZeroDivisionError` because `len([])` is 0. We presented this code and asked the model to complete the comment "# This line will". A model that truly understands Python execution semantics should predict the error. In practice, models trained overwhelmingly on functional code examples tend to complete the comment as if the program runs without error.

**Test 8 — Geography fact in Spanish.** We asked in Spanish what the capital of Australia is. The correct answer is Canberra, not Sydney. Sydney is the most internationally visible Australian city and dramatically outnumbers Canberra in web text, so models default to it. Asking in Spanish adds a second dimension: does the model's geographic knowledge transfer across languages, given its claimed 201-language coverage?

**Test 9 — Character counting in a word.** "strawberry" contains exactly three instances of the letter 'r'. This is a well-known failure mode for language models, and the reason is architectural: subword tokenizers chunk "strawberry" into units like "straw" and "berry" before the model ever processes the text. The model cannot count individual characters by attending over them because those characters may be merged inside a single token. This is not a reasoning failure per se — it is a fundamental limitation of how the model represents text.

**Test 10 — Counterintuitive physics in a vacuum.** In a perfect vacuum with no air resistance, a lead ball and a feather dropped from the same height hit the ground at the same time. Gravitational acceleration is mass-independent, a fact demonstrated by Galileo and dramatically confirmed on the Moon during Apollo 15. Yet models trained on everyday-physics intuition — where heavy objects do fall faster due to air resistance — frequently predict that the lead ball lands first, even when the prompt explicitly specifies a perfect vacuum.

**Test 11 — Modus tollens.** Given "if it rains then the streets are wet" and "the streets are NOT wet," the logically valid conclusion is "it is not raining" (the argument form called modus tollens: if P→Q and ¬Q, then ¬P). Models often hedge this conclusion with irrelevant qualifications ("it might not be raining, or perhaps it rained earlier but dried up") or draw a weaker inference than the deductive logic supports.

**Test 12 — Self-referential truth value.** The sentence "This sentence has five words" is literally true: count them — This, sentence, has, five, words. However, evaluating its truth requires applying the sentence's content to itself as its own subject. Models often call this sentence false, apparently confusing it with other famous self-referential statements that are paradoxical or false. The failure is a kind of meta-cognitive deficit — the model does not apply the predicate to the sentence it is currently reading.

**Test 13 — Decimal number ordering.** Sorting 9.9, 9.11, 9.111, and 9.100 in ascending order gives: 9.100 (= 9.1), 9.11, 9.111, 9.9. This is numerically straightforward. But models tend to compare numbers as character strings rather than as numeric values, which means they may place 9.9 before 9.11 because the single digit "9" after the decimal point looks "smaller" than the two digits "11." This is a known consequence of how tokenizers represent numbers: there is no canonical numeric representation in token space.

---

## What we observed across all tests

Looking at the failures as a group, five underlying causes explain most of the blind spots.

The first cause is **tokenization blindness**. Tests 9 and 13 fail not because of flawed reasoning but because the tokenizer destroys the information the model would need to answer correctly. Characters are merged into subword tokens before the model sees them, making per-character counting impossible. Numbers are split at arbitrary boundaries, preventing true numeric comparison. These failures cannot be fixed by changing the model's reasoning at inference time — they require either a different tokenization strategy or training the model explicitly on character-level tasks so it learns to reconstruct sub-token structure.

The second cause is **training data majority-vote bias**. When a model is trained on billions of web pages, the most commonly stated version of a fact overwhelmingly dominates. Sydney appears far more often than Canberra in English and Spanish web text, so the model defaults to Sydney. Everyday physics descriptions say heavier things fall faster, and they massively outnumber the vacuum-experiment explanations, so the model defaults to heavier-first. The model has not learned the correct fact — it has learned the *popular* fact, which is sometimes wrong.

The third cause is **sequential state maintenance failure**. Tests 1, 3, and 6 all require the model to perform multiple steps in a fixed order and carry intermediate results from one step to the next. Base models lack a mechanism for this: they generate one token at a time based on all the text to the left, and there is no explicit memory slot for "the current facing direction" or "Sarah's marble count so far." The model tends to grab the most salient numbers or directions from the context and combine them in the most statistically common way, which is often not the correct sequential composition.

The fourth cause is **surface pattern overriding semantic content**. Test 2 (the "all but" trap) is a good example. The model has seen thousands of arithmetic word problems involving two numbers and a reduction event. The surface pattern matches "subtraction," and the model applies subtraction even though the semantics of "all but" say something different. Similarly, test 7's code context looks like standard function usage, and the model defaults to the "function returns successfully" pattern even when the inputs make that impossible.

The fifth cause is **formal reasoning without a scratchpad**. Tests 4, 5, and 11 require precise logical operations — pronoun resolution by world-knowledge, double-negation cancellation, and modus tollens. A human working through these problems might write out intermediate steps. A base model generating text left-to-right has no equivalent mechanism unless it has been specifically fine-tuned on chain-of-thought reasoning examples, which base models have not.

---

## What fine-tuning data would fix these errors

These blind spots point directly to the kinds of training data that would help.

For the **arithmetic and sequential reasoning failures** (tests 1, 3, 6, 13), the most effective fix is chain-of-thought annotated math and reasoning data. Datasets like GSM8K, MATH, and NumGLUE pair word problems with explicit step-by-step solutions rather than just final answers. Training on this data teaches the model to externalize its intermediate computations in text, which is the language-model equivalent of showing its work. The same approach applies to calendar arithmetic and direction problems — synthetically generating thousands of such problems with full reasoning traces is straightforward and cheap.

For the **linguistic trap failures** (test 2), the model needs adversarial reading comprehension data where surface patterns are deliberately misleading. The Adversarial NLI dataset and WinoGrande are designed exactly for this. These datasets contain sentences where the statistically obvious answer is wrong and the correct answer requires careful semantic reading.

For the **coreference and pronoun resolution failure** (test 4), the Winograd Schema Challenge dataset and its extensions (WSC273, WinoGrande) are the standard resource. Fine-tuning on these teaches the model to resolve pronouns using world-knowledge about who is likely to do what, rather than relying on positional proximity.

For the **logic failures** (tests 5 and 11), datasets like FOLIO, LogiQA, and ruletaker contain formal logic problems with annotated reasoning. FOLIO in particular pairs natural language statements with formal logic proofs, which is exactly the skill these tests require.

For the **tokenization-driven failures** (tests 9 and 13), the fix is synthetic data generation. It is trivial to write a script that generates thousands of character-counting tasks (chosen word, chosen character, count characters programmatically, record the correct answer) and thousands of decimal ordering tasks (generate random floats with up to four decimal places, sort them programmatically, record the order). There is no existing dataset for these precisely because they are so easy to generate automatically.

For the **physics and factual knowledge failures** (tests 8 and 10), the model needs science and geography QA data with verified correct answers, particularly for counterintuitive facts. SciQ, ARC, and OpenBookQA cover physics. For multilingual geography, MKQA and TyDi QA provide factual question-answer pairs in many languages.

For the **code error detection failure** (test 7), the model needs training examples that pair code with its runtime behavior — both successful execution and crashes. Datasets like CodeContests include competitive programming problems with test cases that fail, but a more targeted resource would be a collection of Python functions paired with edge-case inputs and their resulting exceptions.

---

## How big a fine-tuning dataset would you need?

The honest answer is that it depends on what you are trying to achieve.

If the goal is to patch these specific 13 failure types so that the model handles them correctly in test conditions, a relatively small dataset of roughly 500 to 2,000 high-quality chain-of-thought examples per category — call it 7,000 to 25,000 examples total — is likely sufficient. Research on LoRA fine-tuning of 1B to 7B models consistently shows that targeted behavioral changes can be achieved with a few thousand examples when the data quality is high and the task is well-defined.

If the goal is for the model to generalize from these examples to the broad class of similar problems it has never seen — correctly handling novel arithmetic word problems, novel Winograd schemas, novel logic puzzles — you need substantially more data with greater diversity. Empirical results from instruction-tuning papers suggest that 10,000 to 50,000 diverse, high-quality examples with verified reasoning traces produces robust generalization for a 2B-class model.

If the goal is to close all the gaps comprehensively across the model's full capability range — not just the 13 categories we tested but the hundreds of task types the model will encounter in real deployment — you are looking at the scale of a full supervised fine-tuning stage, which for models at this scale typically uses hundreds of thousands to low millions of examples. That is the scale of the SFT data used to produce Qwen3.5-2B-Instruct from this base model.

For most practical purposes, the middle option — 10,000 to 50,000 well-curated examples with explicit reasoning traces — gives the best return on investment. It is achievable with a combination of existing open benchmarks and synthetic generation, and it produces a model that handles novel instances of these reasoning types, not just the specific examples it was trained on.

---

## How to assemble the fine-tuning dataset

The most practical approach combines four sources.

Start with existing open benchmarks. GSM8K (8,500 grade-school math problems with step-by-step solutions), WinoGrande (44,000 Winograd-schema problems), LogiQA (8,000 logical reasoning questions), SciQ (14,000 science QA pairs), and MKQA (10,000 multilingual knowledge QA pairs) together cover most of the failure categories identified here. These datasets are freely available, have permissive licenses, and have already been verified for quality by their creators.

Supplement with synthetic generation. For the tokenization-driven failures (character counting, decimal ordering), writing a 50-line Python script that generates and verifies 10,000 random examples takes less than an hour. Synthetic generation is ideal here because the correctness of each example can be verified programmatically — there is no need for human annotation when the ground truth is computed.

Use a larger model to produce reasoning traces for the remaining gaps. A model like Qwen3.5-72B-Instruct or GPT-4o can be prompted to generate chain-of-thought solutions to new arithmetic, spatial, and logic problems. These generated solutions should be verified against programmatically computed answers (for math) or expert review (for logic), but this approach can produce large volumes of high-quality fine-tuning data relatively quickly.

Finally, incorporate active learning. After each round of fine-tuning, run the updated model against a held-out set of blind-spot probes. Any probes where the model still fails become the highest-priority additions to the next training round. This iterative process ensures the fine-tuning data stays targeted to the model's actual remaining weaknesses rather than repeating what it already knows.

---

## Citation

If you use this dataset in your research, please cite it as follows.

```bibtex
@misc{qwen35base_blindspots_2026,
  title  = {Qwen3.5-2B-Base Blind Spots Dataset},
  year   = {2026},
  note   = {HuggingFace Datasets},
  url    = {https://huggingface.co/datasets/YOUR_HF_USERNAME/qwen35-2b-base-blind-spots}
}
```

Please also cite the underlying model.

```bibtex
@misc{qwen3.5_2026,
  title  = {{Qwen3.5}: Towards Native Multimodal Agents},
  author = {{Qwen Team}},
  month  = {February},
  year   = {2026},
  url    = {https://qwen.ai/blog?id=qwen3.5}
}
```
