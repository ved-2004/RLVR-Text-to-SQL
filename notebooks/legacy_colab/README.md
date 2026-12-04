These are the original Colab runs.
Their numbers are superseded by results/modal/.
With the same model and prompts, the Colab base predictions differ from the Modal ones on 566 of 1,034 dev questions.
The cause is unknown. It is not prompt truncation: generation cut prompts at 1,536 tokens, but no dev prompt exceeds 312 tokens.
