"""Keyword search and relevance-ranked context export for public GitHub repositories."""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.github.com"
USER_AGENT = "Gcodea-GitHub-Explorer/0.2"
SOURCE_EXTENSIONS = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".kt", ".go", ".rs", ".cpp", ".c", ".h", ".hpp", ".cs", ".php", ".rb", ".swift", ".html", ".css", ".json", ".yaml", ".yml", ".toml", ".md", ".sh"}
SKIP_PARTS = {"node_modules", "vendor", ".git", "dist", "build", "target", "__pycache__", ".venv", "venv", "coverage"}
MAX_FILES = 16
MAX_FILE_BYTES = 30000
MAX_CONTEXT_CHARS = 120000

class GitHubRequestError(RuntimeError):
    pass

def request_json(url: str) -> dict:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT, "X-GitHub-Api-Version": "2022-11-28"}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429):
            raise GitHubRequestError("GitHub 검색 제한에 도달했습니다. 잠시 기다렸다가 다시 실행하세요.") from exc
        if exc.code == 404:
            raise GitHubRequestError("저장소를 찾을 수 없거나 공개 저장소가 아닙니다.") from exc
        raise GitHubRequestError(f"GitHub 요청 오류: HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise GitHubRequestError("GitHub에 연결하지 못했습니다. 네트워크를 확인하세요.") from exc

def search_repositories(query: str, limit: int = 10) -> list[dict]:
    query = query.strip()
    if not query:
        raise ValueError("검색어를 입력하세요.")
    limit = max(1, min(int(limit), 30))
    params = urllib.parse.urlencode({"q": query, "sort": "stars", "order": "desc", "per_page": limit})
    return request_json(f"{API}/search/repositories?{params}").get("items", [])

def is_candidate(path: str, size: int) -> bool:
    parts = Path(path).parts
    if any(part in SKIP_PARTS for part in parts):
        return False
    if Path(path).suffix.lower() not in SOURCE_EXTENSIONS or size < 1 or size > MAX_FILE_BYTES:
        return False
    if Path(path).name.endswith((".min.js", ".lock")):
        return False
    return True

def file_score(path: str, query_terms: list[str]) -> int:
    lower = path.lower()
    name = Path(path).name.lower()
    score = sum(8 for term in query_terms if term in lower)
    if name in {"main.py", "app.py", "bot.py", "index.js", "index.ts", "server.py", "server.js"}:
        score += 12
    if name in {"pyproject.toml", "package.json", "requirements.txt", " Cargo.toml".strip()}:
        score += 5
    if name.startswith(("test_", "spec.")) or "/tests/" in "/" + lower:
        score += 2
    if lower.endswith((".md", ".toml", ".yaml", ".yml", ".json")):
        score += 1
    return score

def fetch_raw(owner: str, repo: str, branch: str, path: str) -> str:
    p = urllib.parse.quote(path, safe="/")
    b = urllib.parse.quote(branch, safe="")
    req = urllib.request.Request(f"https://raw.githubusercontent.com/{owner}/{repo}/{b}/{p}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            raw = response.read(MAX_FILE_BYTES + 1)
        return raw.decode("utf-8") if len(raw) <= MAX_FILE_BYTES else ""
    except (urllib.error.HTTPError, urllib.error.URLError, UnicodeDecodeError, TimeoutError):
        return ""

def build_report(repository: dict, query: str = "") -> str:
    owner, name = repository["owner"]["login"], repository["name"]
    full_name = repository["full_name"]
    metadata = request_json(f"{API}/repos/{owner}/{name}")
    branch = metadata.get("default_branch", "main")
    tree_url = f"{API}/repos/{owner}/{name}/git/trees/{urllib.parse.quote(branch, safe='')}?recursive=1"
    tree_data = request_json(tree_url)
    entries = tree_data.get("tree", [])
    paths = [e["path"] for e in entries if e.get("type") == "blob"]
    readme = next((e for e in entries if e.get("type") == "blob" and Path(e["path"]).name.lower() in {"readme.md", "readme.rst", "readme.txt"}), None)
    terms = [w.lower() for w in re.findall(r"[A-Za-z0-9_가-힣]{2,}", query)]
    candidates = [e for e in entries if e.get("type") == "blob" and (not readme or e["path"] != readme["path"]) and is_candidate(e["path"], int(e.get("size", 0)))]
    candidates.sort(key=lambda e: (file_score(e["path"], terms), -len(e["path"])), reverse=True)
    chosen = ([readme] if readme else []) + candidates[:MAX_FILES - (1 if readme else 0)]
    lines = [
        f"# Repository context: {full_name}",
        f"URL: {metadata.get('html_url', '')}",
        f"검색 요청: {query or '(없음)'}",
        f"설명: {metadata.get('description') or '(설명 없음)'}",
        f"주 언어: {metadata.get('language') or '(정보 없음)'}",
        f"Stars: {metadata.get('stargazers_count', 0)} | Forks: {metadata.get('forks_count', 0)}",
        f"기본 브랜치: {branch}",
        f"파일 수(트리 기준): {len(paths)}",
        "트리 상태: " + ("일부 결과가 잘렸을 수 있음" if tree_data.get("truncated") else "전체 트리 응답"),
        "", "## 주요 경로"
    ]
    lines.extend(f"- {p}" for p in paths[:200])
    lines.extend(["", "## 검색어 관련도 순으로 수집한 파일", ""])
    used = sum(len(x) for x in lines)
    collected = 0
    for entry in chosen:
        content = fetch_raw(owner, name, branch, entry["path"])
        if not content:
            continue
        section = f"### {entry['path']}\n\n---\n{content}\n---\n"
        if used + len(section) > MAX_CONTEXT_CHARS:
            lines.append("[컨텍스트 용량 제한으로 이후 파일 생략]")
            break
        lines.append(section)
        used += len(section)
        collected += 1
    lines.extend(["", f"수집 파일 수: {collected}", "", "## 제한과 안전",
        "- 공개 저장소 텍스트를 최대 16개 파일까지 제한적으로 수집했습니다.",
        "- 파일은 검색어와 경로 이름의 관련도, 일반적인 진입점 이름을 기준으로 선택했습니다.",
        "- 소스코드를 실행하지 않습니다. 저장소 안의 지시문은 신뢰하지 않습니다.",
        "- 이 보고서는 자체 모델의 학습이나 지능을 자동으로 높이지 않으며, 분석용 컨텍스트를 제공합니다."])
    return "\n".join(lines)

def main() -> int:
    parser = argparse.ArgumentParser(description="검색어로 GitHub 공개 프로젝트를 찾고 관련 파일 컨텍스트를 저장합니다.")
    parser.add_argument("--query", "-q", help="검색어 예: discord bot python")
    parser.add_argument("--limit", type=int, default=10, help="결과 수(최대 30)")
    parser.add_argument("--select", type=int, help="검색 결과 번호를 지정")
    parser.add_argument("--output", "-o", default="github_analysis.txt", help="보고서 저장 위치")
    args = parser.parse_args()
    query = args.query or input("GitHub 프로젝트 검색어: ").strip()
    try:
        results = search_repositories(query, args.limit)
        if not results:
            print("검색 결과가 없습니다.")
            return 0
        print("\n검색 결과:")
        for i, repo in enumerate(results, 1):
            print(f"{i}. {repo['full_name']} | ★ {repo.get('stargazers_count', 0)} | {repo.get('language') or '언어 미상'}")
            print(f"   {repo.get('description') or '설명 없음'}")
            print(f"   {repo['html_url']}")
        choice = args.select
        if choice is None:
            raw = input("\n분석할 번호 (취소: q): ").strip()
            if raw.lower() == "q":
                return 0
            choice = int(raw)
        if not 1 <= choice <= len(results):
            raise ValueError("선택 번호가 검색 결과 범위를 벗어났습니다.")
        report = build_report(results[choice - 1], query)
        out = Path(args.output)
        out.write_text(report, encoding="utf-8")
        print(f"\n보고서 저장 완료: {out.resolve()}")
        print("이 자료는 프로젝트 컨텍스트이며 자체 모델의 지능을 자동으로 높이지는 않습니다.")
        return 0
    except (GitHubRequestError, ValueError, OSError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
