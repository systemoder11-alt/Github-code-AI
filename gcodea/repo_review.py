"""Grounded, rule-based checks for source excerpts collected from GitHub."""
from __future__ import annotations
import argparse
import re
from pathlib import Path

SECTION = re.compile(r"^### (?P<path>[^\n]+)\n\n---\n(?P<body>.*?)\n---\n", re.M | re.S)
RULES = [
    ("HIGH", re.compile(r"\b(eval|exec)\s*\("), "동적 코드 실행 호출 확인 필요"),
    ("HIGH", re.compile(r"subprocess\.(?:run|Popen|call|check_output)\([^\n]*shell\s*=\s*True"), "shell=True 사용: 입력값 전달과 명령 주입 위험 검토"),
    ("HIGH", re.compile(r"(?:api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]{8,}['\"]", re.I), "코드에 자격증명처럼 보이는 문자열이 포함됨"),
    ("MEDIUM", re.compile(r"\bexcept\s*:\s*(?:pass)?\s*$"), "예외를 광범위하게 무시하는 처리"),
    ("MEDIUM", re.compile(r"\bTODO\b|\bFIXME\b"), "미완료 작업 표시"),
    ("MEDIUM", re.compile(r"\bdebug\s*[:=]\s*True\b", re.I), "디버그 설정 활성화 여부 확인"),
]
def review(report: str) -> list[str]:
    findings = []
    for match in SECTION.finditer(report):
        path, body = match.group("path"), match.group("body")
        for number, line in enumerate(body.splitlines(), 1):
            for severity, pattern, message in RULES:
                if pattern.search(line):
                    findings.append(f"[{severity}] {path}:{number} — {message}\n    {line.strip()[:240]}")
    return findings
def main():
    parser = argparse.ArgumentParser(description="Rule-based checks on retrieved GitHub source excerpts.")
    parser.add_argument("--input", default="github_analysis.txt")
    parser.add_argument("--output", default="gcodea_repository_review.txt")
    args = parser.parse_args()
    source = Path(args.input)
    if not source.exists():
        parser.error(f"{args.input} not found; run gcodea.github_search first")
    findings = review(source.read_text(encoding="utf-8", errors="replace"))
    report = ["Gcodea rule-based source review", "주의: 검색 규칙 기반 후보이며 실제 취약점 판정이 아닙니다.", ""]
    report += findings or ["검출된 규칙 후보가 없습니다. 이는 안전함을 보장하지 않습니다."]
    Path(args.output).write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\n저장: {Path(args.output).resolve()}")
if __name__ == "__main__":
    main()
