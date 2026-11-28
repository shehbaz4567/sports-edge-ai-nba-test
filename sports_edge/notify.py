import urllib.request

def send_ntfy(topic: str, message: str):
    if not topic or "/" in topic.strip("/"):
        raise ValueError("Use a valid private ntfy topic name.")
    req = urllib.request.Request(
        f"https://ntfy.sh/{topic}",
        data=message.encode("utf-8"),
        headers={"Title": "Sports Edge AI paper-trading alert"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        return response.status
