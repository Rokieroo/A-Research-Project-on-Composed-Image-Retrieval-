import html
import os
import re

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD_PATH = os.path.join(ROOT_DIR, "CIRCO_Query_Taxonomy_Report.md")
HTML_PATH = os.path.join(ROOT_DIR, "CIRCO_Query_Taxonomy_Report.html")

with open(MD_PATH, "r", encoding="utf-8") as f:
    md_text = f.read()

lines = md_text.splitlines()
toc = []
body_parts = []
sec_counter = 0

def inline_fmt(txt: str) -> str:
    txt = html.escape(txt, quote=False)
    # Links [label](url)
    txt = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', txt)
    # Inline code `...`
    txt = re.sub(r"`([^`]+)`", r"<code>\1</code>", txt)
    # Bold **...**
    txt = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", txt)
    # Italic *...*
    txt = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", txt)
    # Simple LaTeX math $...$
    txt = re.sub(r"\$([^$]+)\$", lambda m: f'<span class="math">{m.group(1)}</span>', txt)
    return txt

i = 0
in_ul = False
in_ol = False

def close_lists():
    global in_ul, in_ol
    if in_ul:
        body_parts.append("</ul>")
        in_ul = False
    if in_ol:
        body_parts.append("</ol>")
        in_ol = False

while i < len(lines):
    line = lines[i]
    s = line.strip()

    if not s:
        close_lists()
        i += 1
        continue

    if s == "---":
        close_lists()
        body_parts.append("<hr/>")
        i += 1
        continue

    # Image ![alt](src)
    m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
    if m_img:
        close_lists()
        alt = html.escape(m_img.group(1))
        src = html.escape(m_img.group(2))
        body_parts.append(f'<figure><img src="{src}" alt="{alt}" loading="lazy"/><figcaption>{alt}</figcaption></figure>')
        i += 1
        continue

    # Headings
    if s.startswith("# "):
        close_lists()
        body_parts.append(f'<h1 id="top">{inline_fmt(s[2:])}</h1>')
        i += 1
        continue
    if s.startswith("## "):
        close_lists()
        sec_counter += 1
        sid = f"sec-{sec_counter}"
        title = s[3:]
        toc.append((2, sid, title))
        body_parts.append(f'<h2 id="{sid}">{inline_fmt(title)}</h2>')
        i += 1
        continue
    if s.startswith("### "):
        close_lists()
        sec_counter += 1
        sid = f"sec-{sec_counter}"
        title = s[4:]
        toc.append((3, sid, title))
        body_parts.append(f'<h3 id="{sid}">{inline_fmt(title)}</h3>')
        i += 1
        continue

    # Blockquote
    if s.startswith("> "):
        close_lists()
        bq_lines = []
        while i < len(lines) and lines[i].strip().startswith(">"):
            cur = lines[i].strip()[1:].strip()
            if cur.startswith("[!NOTE]"):
                cur = "<strong>Lưu ý:</strong> " + cur[7:].strip()
            if cur:
                bq_lines.append(inline_fmt(cur))
            i += 1
        body_parts.append("<blockquote>" + "<br/>".join(bq_lines) + "</blockquote>")
        continue

    # Markdown table
    if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
        close_lists()
        headers = [c.strip() for c in s.strip("|").split("|")]
        i += 2  # skip header and separator
        rows_html = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            cols = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            tds = "".join(f"<td>{inline_fmt(c)}</td>" for c in cols)
            rows_html.append(f"<tr>{tds}</tr>")
            i += 1
        ths = "".join(f"<th>{inline_fmt(h)}</th>" for h in headers)
        body_parts.append(f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>')
        continue

    # Unordered list
    if s.startswith("- "):
        if in_ol:
            body_parts.append("</ol>")
            in_ol = False
        if not in_ul:
            body_parts.append("<ul>")
            in_ul = True
        body_parts.append(f"<li>{inline_fmt(s[2:])}</li>")
        i += 1
        continue

    # Ordered list
    m_ol = re.match(r"^\d+\.\s+(.*)$", s)
    if m_ol:
        if in_ul:
            body_parts.append("</ul>")
            in_ul = False
        if not in_ol:
            body_parts.append("<ol>")
            in_ol = True
        body_parts.append(f"<li>{inline_fmt(m_ol.group(1))}</li>")
        i += 1
        continue

    close_lists()
    body_parts.append(f"<p>{inline_fmt(s)}</p>")
    i += 1

close_lists()

toc_html = "\n".join(
    f'<a class="toc-l{lvl}" href="#{sid}">{html.escape(title)}</a>'
    for lvl, sid, title in toc
)

full_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Báo cáo Phân tích Chuyên sâu &amp; Kiểm toán Dữ liệu Benchmark CIRCO</title>
<style>
:root {{ --bg:#f8fafc; --card:#ffffff; --text:#0f172a; --muted:#475569; --border:#e2e8f0; --accent:#2563eb; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:'Segoe UI',Arial,sans-serif; background:var(--bg); color:var(--text); line-height:1.65; display:flex; align-items:flex-start; }}
nav {{ width:290px; position:sticky; top:0; height:100vh; overflow-y:auto; background:#fff; border-right:1px solid var(--border); padding:24px 18px; flex-shrink:0; }}
nav h4 {{ margin:0 0 12px; font-size:13px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); }}
nav a {{ display:block; text-decoration:none; color:#334155; padding:6px 8px; border-radius:6px; font-size:13.5px; margin-bottom:2px; }}
nav a:hover {{ background:#eff6ff; color:var(--accent); }}
nav a.toc-l3 {{ padding-left:20px; font-size:12.5px; color:var(--muted); }}
main {{ flex:1; min-width:0; max-width:1120px; margin:28px auto; background:var(--card); padding:40px 48px; border-radius:12px; box-shadow:0 1px 4px rgba(15,23,42,.06); }}
h1 {{ font-size:26px; line-height:1.3; margin-top:0; color:#0f172a; }}
h2 {{ font-size:20px; margin-top:34px; padding-bottom:6px; border-bottom:2px solid #e2e8f0; color:#1e293b; }}
h3 {{ font-size:16.5px; margin-top:24px; color:#1e293b; }}
blockquote {{ margin:16px 0; padding:12px 18px; background:#eff6ff; border-left:4px solid var(--accent); border-radius:0 8px 8px 0; color:#1e3a8a; }}
code {{ background:#f1f5f9; padding:2px 6px; border-radius:4px; font-size:90%; color:#0f172a; }}
.math {{ font-family:'Cambria Math','Times New Roman',serif; font-size:103%; }}
figure {{ margin:24px 0; text-align:center; background:#fff; border:1px solid var(--border); border-radius:10px; padding:12px; }}
figure img {{ max-width:100%; height:auto; border-radius:6px; }}
figcaption {{ margin-top:8px; font-size:13px; color:var(--muted); font-style:italic; }}
.table-wrap {{ overflow-x:auto; margin:18px 0; }}
table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
th, td {{ border:1px solid var(--border); padding:9px 12px; text-align:left; }}
th {{ background:#f1f5f9; font-weight:700; color:#0f172a; }}
tr:nth-child(even) td {{ background:#f8fafc; }}
ul, ol {{ padding-left:22px; }}
li {{ margin:6px 0; }}
hr {{ border:none; border-top:1px solid var(--border); margin:28px 0; }}
@media (max-width:960px) {{ nav {{ display:none; }} main {{ margin:10px; padding:20px; }} }}
</style>
</head>
<body>
<nav>
<h4>Mục lục Báo cáo</h4>
{toc_html}
</nav>
<main>
{"".join(body_parts)}
</main>
</body>
</html>
"""

with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(full_html)
print("Generated HTML:", HTML_PATH)
