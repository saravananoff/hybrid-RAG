import re
import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as md

URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

try:
    response = requests.get(URL, headers=headers, timeout=15)
    response.raise_for_status()
    response.encoding = response.apparent_encoding
except requests.RequestException as e:
    print(f"Error fetching page: {e}")
    exit(1)

soup = BeautifulSoup(response.text, "html.parser")

# Remove script, style, navigation menus, and images
for tag in soup(["script", "style", "noscript", "iframe", "img"]):
    tag.decompose()

body = soup.find("body")
html_content = str(body) if body else str(soup)
markdown_text = md(html_content, heading_style="ATX")

# Clean up noise without deleting the actual scheme lines
noise_tokens = [
    "[HOME](Index.html)",
    "[ABOUT US](aboutus.html)",
    "[CONTACT US](contactus.html)",
    "[Top](Schemes.html)",
    "Copyright © TNAU | All Rights Reserved",
]

cleaned_lines = []
blank_count = 0

for line in markdown_text.splitlines():
    # 1. Remove only the noise tokens, keep the rest of the line intact
    for token in noise_tokens:
        line = line.replace(token, "")
    stripped = line.rstrip()

    # 2. Skip lines that contain ONLY pipes, dashes, colons, and spaces
    if re.fullmatch(r"[\s\|\-:]*", stripped) and stripped != "":
        continue

    # 3. Limit consecutive blank lines to max 1
    if stripped == "":
        blank_count += 1
        if blank_count <= 1:
            cleaned_lines.append("")
    else:
        blank_count = 0
        cleaned_lines.append(stripped)

final_md = "\n".join(cleaned_lines).strip()

with open("schemes.md", "w", encoding="utf-8") as f:
    f.write(final_md)

print("Successfully saved clean schemes.md!")
print(f"Total lines saved: {len(cleaned_lines)}")