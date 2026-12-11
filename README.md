# Gcodea

Self-trained experimental language model without third-party AI API keys. It can run locally on a Windows, Linux, or macOS computer with Python and PyTorch.

## Run locally
`python -m pip install -r requirements.txt`
`python -m gcodea.train`

The default context window is 512 characters. Training is possible on CPU, but a supported NVIDIA GPU generally makes it faster. On CPU, training may take considerably longer.

## GitHub keyword search and multi-file source context
`python -m gcodea.github_search --query "python discord bot"`
Choose a result interactively; it saves repository metadata and up to 16 relevant public source files to github_analysis.txt. Files are ranked using query terms and common entry-point filenames. This retrieval is independent from model inference.

## Pass retrieved context through the local model
Train a new checkpoint first, then run:
`python -m gcodea.repo_assistant --query "python discord bot 코드 구조 설명" --select 1`
This searches repositories, retrieves a bounded multi-file report, and invokes the local checkpoint. It writes gcodea_github_answer.txt.

## Existing checkpoints
A checkpoint trained with the previous 128-character setting cannot be loaded with the new 512-character positional embedding size. Back up or rename the old checkpoints folder if you want to keep it, then train again with `python -m gcodea.train`. Do not delete the old checkpoint unless you no longer need it.

## Limitations and safety
The GitHub collector reads public text files only, does not execute repository code, and is subject to GitHub's anonymous API rate limits. It collects at most 16 source files, not an entire repository. The model is a small character-level experimental language model; a larger context window does not by itself make it understand code well or improve its intelligence. Outputs are not reliable code reviews. Use the separate rule-based checker with `python -m gcodea.repo_review` for heuristic pattern checks; findings are not confirmed vulnerabilities.
