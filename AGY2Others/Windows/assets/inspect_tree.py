"""Verify a review packet and its checkout without changing either."""
import hashlib
import json
from pathlib import Path
import sys

from repository import verify_review_checkout


def verify(packet_file, checkout):
    packet = json.loads(packet_file.read_text(encoding="utf-8"))
    stamp = packet.pop("sha256")
    actual = hashlib.sha256(json.dumps(packet, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if stamp != actual:
        raise ValueError("验收快照摘要不匹配")
    verify_review_checkout(checkout, packet["repository"]["tree"])
    return f"验收资料摘要 {stamp}。工作副本与约定版本一致，差异清单含 {packet['repository']['changed_count']} 个文件。"


if __name__ == "__main__":
    print(verify(Path(sys.argv[1]), Path(sys.argv[2])))
