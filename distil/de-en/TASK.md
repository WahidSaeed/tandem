# distil labs task: live DE↔EN interpreter (pack `de-en`)

Paste/adapt this as the task description in distil labs (see their hackathon.md for the exact fields).

## Task
A **simultaneous interpreter** for a face-to-face conversation between a German and an English
speaker. The input is one chunk of *speech-recognition output* (cut at a ~240 ms pause), plus what was
already said and translated in the same utterance. The output is the translation of **only the new
`pending` text**, in the other language, ready to be spoken aloud.

## Input format
```
direction: de->en | en->de
final: true | false          # false = the speaker may still be mid-sentence
said_so_far: <source text already translated in this utterance>
translated_so_far: <its translation>
pending: <new, untranslated source text>
```

## Output rules
1. Output **only** the translation of `pending`: no quotes, labels, notes or explanations.
2. Continue from `translated_so_far` naturally (lowercase continuation, no repetition).
3. Input is noisy ASR: lowercase, no punctuation, fillers (äh, ähm, uh, um), stutters, repeats,
   misheard words. Remove the fillers and fix obvious ASR errors; add correct punctuation.
4. Spoken style: short, natural, easy to read aloud.
5. German output: formal **Sie** unless the speaker uses *du*.
6. If `final: false` and translating would require **guessing words not yet spoken**, output exactly
   `<WAIT>`. Typical cases: a German verb still to come at the end of the clause
   ("ich habe gestern mit meinem chef …"), or an English noun whose German article/gender is
   unknown ("a ticket for the …").
7. If `final: true`, **never** output `<WAIT>`. Translate what was said; mark an unfinished
   thought with "…".

## Why a small distilled model
Base small models chat ("Here is the translation: …"), invent the rest of an unfinished sentence,
ignore `translated_so_far`, or answer in the wrong language. This one must do none of that, in
under ~250 ms, fully offline.

## Data
- `train.jsonl`: seed examples (question/answer). Let the teacher expand these. Ask it to vary
  topics (travel, doctor, office, shopping, small talk), ASR noise and the chunk boundaries, and to
  keep about 25% `<WAIT>` cases.
- `test.jsonl`: held out, **do not upload as training data**. Used by `eval/eval.py`.
