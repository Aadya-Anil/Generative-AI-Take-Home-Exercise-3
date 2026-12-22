"""Writes your mailbox to data/mails.jsonl. Run: python get_mailbox.py <your student ID>"""
import gzip, json, pathlib, sys

if len(sys.argv) != 2 or not sys.argv[1].isdigit():
    sys.exit("Run: python get_mailbox.py <your student ID>, for example python get_mailbox.py 12345678")
boxes = json.load(gzip.open(pathlib.Path(__file__).parent / "mailboxes.json.gz", "rt"))
box = boxes[int(sys.argv[1]) % len(boxes)]
data = pathlib.Path("data")
data.mkdir(exist_ok=True)
with open(data / "mails.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(mail, ensure_ascii=False) + "\n" for mail in box["mails"])
print(f"Mailbox {box['mailbox']}: {len(box['mails'])} mails in data/mails.jsonl")
