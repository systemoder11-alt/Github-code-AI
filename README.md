# Gcodea

Self-trained experimental language model without third-party AI API keys.

## Train
`python -m pip install -r requirements.txt`
`python -m gcodea.train`

## GitHub keyword search and source context export
`python -m gcodea.github_search --query "discord bot python"`
Choose a result interactively; it saves bounded public repository metadata and selected source excerpts to github_analysis.txt.

## Pass retrieved context through the local model
Train and create checkpoints first, then run:
`python -m gcodea.repo_assistant --query "python discord bot 코드 구조 설명" --select 1`
This searches repositories, fetches limited source context, and invokes checkpoints/best.pt, writing gcodea_github_answer.txt. `--select` chooses result number.

## Limitations
This is only an integration smoke path. The current character-level model defaults to a 128-character context; unsupported characters are substituted and only the tail of the prompt fits. It does not meaningfully comprehend full repositories and outputs are not trustworthy code reviews. No training/intelligence improvement is implied. GitHub anonymous API rate limits apply. Public source is not executed.


## Rule-based source review (no AI API)
After creating `github_analysis.txt`, run:
`python -m gcodea.repo_review`
This scans retrieved source excerpts for selected review patterns (dynamic execution, shell usage, credential-like literals, broad exception handling, TODO/FIXME, and debug flags) and writes `gcodea_repository_review.txt`. Findings are heuristic candidates, not confirmed vulnerabilities; absence of findings does not prove code is safe.
