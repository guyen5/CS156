#!/usr/bin/env python3
"""
parse_gmail.py - turn a Google Takeout Gmail export (.mbox) into tidy CSV tables.

Run it from the folder that holds the .mbox:
    python3 parse_gmail.py "All mail Including Spam and Trash.mbox"

It only uses Python's standard library, so there is nothing to install.

Output (in gmail_out/):
    emails.csv   one row per email: sender, date, subject, text, opened, has_unsubscribe
    dataset.csv  only senders with >= 10 unsubscribe-able emails; each sender's first 5
                 emails are tagged split="clue", the rest split="answer"
    report.txt   quick checks on the "opened" label

Why it is fast:
    1. The file is read once, top to bottom (the mailbox module reads it twice).
    2. Headers are checked first, so spam and sent mail are skipped without
       parsing their bodies or attachments.
    3. Emails are parsed in parallel on every CPU core.
"""

import argparse
import csv
import html
import os
import re
from collections import defaultdict
from datetime import timezone
from email import message_from_bytes
from email.header import decode_header, make_header
from email.parser import BytesHeaderParser
from email.utils import parseaddr, parsedate_to_datetime
from multiprocessing import Pool

MIN_EMAILS = 10      # a sender needs at least this many newsletter emails to be kept
N_CLUES = 5          # each sender's first N emails are the clues the model sees
TEXT_LIMIT = 2000    # characters of cleaned body text kept per email
SKIP_LABELS = {"Spam", "Sent", "Chat"}   # Gmail labels we don't want at all

# Pieces of text that carry no meaning for the model: links, and the invisible
# padding characters newsletters use to fill the inbox preview line.
URL = re.compile(r"https?://\S+|www\.\S+")
INVISIBLE = re.compile(r"[­͏​-‏  - ⁠-⁯﻿]")
STYLE_OR_SCRIPT = re.compile(r"<(style|script)\b.*?</(style|script)>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")


def decode(value):
    """Turn an encoded header like '=?utf-8?q?Hall=C3=B6?=' into plain text."""
    try:
        return str(make_header(decode_header(value or "")))
    except Exception:
        return str(value or "")


def clean_text(text):
    """Strip links and invisible padding, and squeeze whitespace."""
    text = URL.sub(" ", text)
    text = INVISIBLE.sub(" ", text)
    text = re.sub(r"[ \t\r]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def body_text(msg):
    """Return the email's readable text: the plain-text part if there is one, else the HTML with tags removed."""
    plain, rich = "", ""
    for part in msg.walk():
        if part.get_content_disposition() == "attachment":
            continue
        kind = part.get_content_type()
        if kind not in ("text/plain", "text/html"):
            continue
        raw = part.get_payload(decode=True) or b""
        text = raw.decode(part.get_content_charset() or "utf-8", errors="replace")
        if kind == "text/plain" and not plain:
            plain = text
        elif kind == "text/html" and not rich:
            rich = html.unescape(TAG.sub(" ", STYLE_OR_SCRIPT.sub(" ", text)))
    return clean_text(plain if plain.strip() else rich)[:TEXT_LIMIT]


def split_mbox(path):
    """Yield each email as raw bytes. In an mbox file every email starts with a line beginning 'From '."""
    with open(path, "rb") as f:
        lines = []
        for line in f:
            if line.startswith(b"From ") and lines:
                yield b"".join(lines)
                lines = []
            lines.append(line)
        if lines:
            yield b"".join(lines)


def parse_email(raw):
    """Turn one raw email into a row (a dict), or return a short reason string if we skip it."""
    try:
        # Cheap step: read only the headers and decide whether this email is worth parsing.
        headers = BytesHeaderParser().parsebytes(raw)
        labels = [l.strip() for l in decode(headers.get("X-Gmail-Labels")).split(",")]
        if SKIP_LABELS.intersection(labels):
            return "spam/sent/chat"
        name, sender = parseaddr(decode(headers.get("From")))
        if not sender:
            return "no sender"
        date = parsedate_to_datetime(headers.get("Date"))
        if date.tzinfo is None:          # a few emails have no time zone; treat them as UTC
            date = date.replace(tzinfo=timezone.utc)
        date = date.astimezone(timezone.utc)   # same time zone for all, so dates sort correctly

        # Expensive step: parse the full email only for the ones we keep.
        return {
            "message_id": headers.get("Message-ID", "").strip(),
            "sender": sender.lower(),
            "sender_name": name,
            "date": date.isoformat(),
            "subject": " ".join(decode(headers.get("Subject")).split()),
            "text": body_text(message_from_bytes(raw)),
            # Gmail adds the label "Unread" to emails you never opened.
            "opened": 0 if "Unread" in labels else 1,
            "has_unsubscribe": 1 if headers.get("List-Unsubscribe") else 0,
        }
    except Exception:
        return "unreadable"


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mbox")
    ap.add_argument("--out", default="gmail_out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Step 1: parse every email in parallel.
    rows, skipped, seen = [], defaultdict(int), set()
    with Pool() as pool:
        for i, result in enumerate(pool.imap(parse_email, split_mbox(args.mbox), chunksize=32), 1):
            if i % 2000 == 0:
                print(f"  {i:,} emails read")
            if isinstance(result, str):
                skipped[result] += 1
            elif result["message_id"] in seen:     # Gmail sometimes stores the same email twice
                skipped["duplicate"] += 1
            else:
                seen.add(result["message_id"])
                rows.append(result)

    rows.sort(key=lambda r: (r["sender"], r["date"]))   # group by sender, oldest first
    columns = list(rows[0].keys())
    write_csv(os.path.join(args.out, "emails.csv"), rows, columns)

    # Step 2: keep senders with enough newsletter emails (ones with an unsubscribe link).
    by_sender = defaultdict(list)
    for r in rows:
        if r["has_unsubscribe"]:
            by_sender[r["sender"]].append(r)
    kept = {s: emails for s, emails in by_sender.items() if len(emails) >= MIN_EMAILS}

    # Step 3: the first N_CLUES emails per sender are clues, the rest are the answer.
    dataset = []
    for emails in kept.values():
        for position, r in enumerate(emails):
            split = "clue" if position < N_CLUES else "answer"
            dataset.append({**r, "split": split, "position": position})
    write_csv(os.path.join(args.out, "dataset.csv"), dataset, columns + ["split", "position"])

    # Step 4: a short report so you can sanity-check the "opened" label.
    answers = [r for r in dataset if r["split"] == "answer"]
    never_opened = sum(1 for e in kept.values() if not any(r["opened"] for r in e[N_CLUES:]))
    report = "\n".join([
        f"Emails kept: {len(rows):,}   skipped: {dict(skipped)}",
        f"Opened overall: {sum(r['opened'] for r in rows) / len(rows):.1%}",
        f"Senders kept (>= {MIN_EMAILS} newsletter emails): {len(kept)}",
        f"Answer emails: {len(answers):,}, of which opened: {sum(r['opened'] for r in answers):,}",
        f"Senders whose answer emails were never opened: {never_opened}",
    ])
    print("\n" + report)
    with open(os.path.join(args.out, "report.txt"), "w") as f:
        f.write(report + "\n")
    print(f"\nDone. Files are in {os.path.abspath(args.out)}")


if __name__ == "__main__":   # required for multiprocessing on macOS
    main()
