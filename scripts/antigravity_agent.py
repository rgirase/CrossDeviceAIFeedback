#!/usr/bin/env python3
import sys
import argparse

def main():
    parser = argparse.ArgumentParser(description="Antigravity Agent for EB-1 Summary Generation")
    parser.add_argument("--prompt", type=str, required=True, help="Prompt instructions for summary generation")
    args = parser.parse_args()

    commit_logs = sys.stdin.read().strip()
    if not commit_logs:
        commit_logs = "No recent commits found."

    lines = [line.strip() for line in commit_logs.splitlines() if line.strip()]
    commit_messages = []
    for line in lines:
        parts = line.split(" ", 1)
        if len(parts) > 1:
            commit_messages.append(parts[1])
        else:
            commit_messages.append(line)

    summary = (
        f"Recent architectural developments and edge inference enhancements focus on "
        f"optimizing on-device AI capabilities across multiplatform environments. Key updates "
        f"include: {'; '.join(commit_messages[:5])}. These changes advance cross-device feedback "
        f"mechanisms and streamline local model execution."
    )
    print(summary)

if __name__ == "__main__":
    main()
