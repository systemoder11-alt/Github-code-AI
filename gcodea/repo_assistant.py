"""Connect GitHub repository retrieval to Gcodea's local experimental model."""
import argparse
from pathlib import Path
import re
import torch
from gcodea.config import Config
from gcodea.model import GcodeaLM
from gcodea.tokenizer import CharTokenizer
from gcodea.github_search import search_repositories, build_report

def main():
    p = argparse.ArgumentParser(description="Search GitHub and run Gcodea's local checkpoint.")
    p.add_argument("--query", "-q", required=True, help="Search phrase and analysis request")
    p.add_argument("--select", type=int, default=1, help="Repository result number")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    p.add_argument("--tokens", type=int, default=80)
    args = p.parse_args()
    cp, tp = Path(args.checkpoint), Path(args.tokenizer)
    if not cp.exists() or not tp.exists():
        raise FileNotFoundError("Checkpoint not found. Run python -m gcodea.train first.")
    repos = search_repositories(args.query, args.limit)
    if not repos:
        print("No GitHub repositories found.")
        return
    for i, repo in enumerate(repos, 1):
        print(f"{i}. {repo['full_name']} | stars={repo.get('stargazers_count', 0)} | {repo.get('language')}")
    if not 1 <= args.select <= len(repos):
        raise ValueError("Selection is outside search results.")
    repo = repos[args.select - 1]
    report = build_report(repo, args.query)
    Path("github_analysis.txt").write_text(report, encoding="utf-8")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CharTokenizer.load(tp)
    checkpoint = torch.load(cp, map_location=device, weights_only=False)
    cfg = Config()
    saved_config = checkpoint.get("config", {})
    for key in ("block_size", "n_embd", "n_head", "n_layer", "dropout"):
        if key in saved_config:
            setattr(cfg, key, saved_config[key])
    model = GcodeaLM(checkpoint["vocab_size"], cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    vocab = tokenizer.stoi
    fallback = " " if " " in vocab else next(iter(vocab))
    keywords = [w.lower() for w in re.findall(r"[A-Za-z0-9_가-힣]{2,}", args.query)]
    sections = re.split(r"(?=^### )", report, flags=re.MULTILINE)
    sections.sort(key=lambda s: sum(s.lower().count(w) for w in keywords), reverse=True)
    relevant = "\n".join(sections[:4])
    prompt = f"요청 {args.query}\n저장소 {repo['full_name']}\n관련 자료\n{relevant}\n응답\n"
    prompt = "".join(ch if ch in vocab else fallback for ch in prompt)
    original_length = len(prompt)
    prompt = prompt[-max(2, cfg.block_size - 1):]
    if original_length > len(prompt):
        print(f"주의: 체크포인트 문맥 제한으로 프롬프트를 {original_length}자에서 {len(prompt)}자로 잘랐습니다.")
    print(f"실제 모델 문맥 한도: {cfg.block_size}자 | 실행 장치: {device}")
    if cfg.block_size < 512:
        print("안내: 현재 체크포인트는 짧은 문맥으로 학습되었습니다. 512자 문맥을 쓰려면 새 설정으로 재학습하세요.")
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        result = model.generate(ids, max_new_tokens=max(1, min(args.tokens, 200)), temperature=0.7, top_k=30)
    generated = tokenizer.decode(result[0].tolist())
    answer = generated[len(prompt):]
    output = ("실험적 자체 모델 출력. 정확한 코드 리뷰/검증으로 간주하지 마세요.\n"
              f"Repository: {repo['full_name']} ({repo['html_url']})\n"
              f"Model context: {cfg.block_size} characters\n\n{answer}")
    Path("gcodea_github_answer.txt").write_text(output, encoding="utf-8")
    print("\nGcodea local model output:\n" + output)
    print("\nSaved github_analysis.txt and gcodea_github_answer.txt")

if __name__ == "__main__":
    main()
