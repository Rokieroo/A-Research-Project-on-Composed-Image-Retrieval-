import html
import re
from pathlib import Path
import markdown

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "CIRR_Query_Taxonomy_Report.md"
HTML_PATH = BASE_DIR / "CIRR_Query_Taxonomy_Report.html"

CSS = """
:root { --bg:#f8fafc; --card:#ffffff; --text:#0f172a; --muted:#475569; --border:#e2e8f0; --accent:#2563eb; }
* { box-sizing:border-box; }
body { margin:0; font-family:'Segoe UI',Arial,sans-serif; background:var(--bg); color:var(--text); line-height:1.65; display:flex; align-items:flex-start; }
nav { width:290px; position:sticky; top:0; height:100vh; overflow-y:auto; background:#fff; border-right:1px solid var(--border); padding:24px 18px; flex-shrink:0; }
nav h4 { margin:0 0 12px; font-size:13px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); }
nav a { display:block; text-decoration:none; color:#334155; padding:6px 8px; border-radius:6px; font-size:13.5px; margin-bottom:2px; }
nav a:hover { background:#eff6ff; color:var(--accent); }
nav a.toc-l3 { padding-left:20px; font-size:12.5px; color:var(--muted); }
main { flex:1; min-width:0; max-width:1120px; margin:28px auto; background:var(--card); padding:40px 48px; border-radius:12px; box-shadow:0 1px 4px rgba(15,23,42,.06); }
h1 { font-size:26px; line-height:1.3; margin-top:0; color:#0f172a; }
h2 { font-size:20px; margin-top:34px; padding-bottom:6px; border-bottom:2px solid #e2e8f0; color:#1e293b; }
h3 { font-size:16.5px; margin-top:24px; color:#1e293b; }
blockquote { margin:16px 0; padding:12px 18px; background:#eff6ff; border-left:4px solid var(--accent); border-radius:0 8px 8px 0; color:#1e3a8a; }
code { background:#f1f5f9; padding:2px 6px; border-radius:4px; font-size:90%; color:#0f172a; }
.math { font-family:'Cambria Math','Times New Roman',serif; font-size:105%; white-space:nowrap; }
figure { margin:24px 0; text-align:center; background:#fff; border:1px solid var(--border); border-radius:10px; padding:12px; }
figure img { max-width:100%; height:auto; border-radius:6px; }
figcaption { margin-top:8px; font-size:13px; color:var(--muted); font-style:italic; }
.table-wrap { overflow-x:auto; margin:18px 0; }
table { width:100%; border-collapse:collapse; font-size:13.5px; }
th, td { border:1px solid var(--border); padding:9px 12px; text-align:left; }
th { background:#f1f5f9; font-weight:700; color:#0f172a; }
tr:nth-child(even) td { background:#f8fafc; }
ul, ol { padding-left:22px; }
li { margin:6px 0; }
hr { border:none; border-top:1px solid var(--border); margin:28px 0; }
@media (max-width:960px) { nav { display:none; } main { margin:10px; padding:20px; } }
"""


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])

    # Wrap tables in .table-wrap
    body = re.sub(r"(<table>.*?</table>)", r'<div class="table-wrap">\1</div>', body, flags=re.S)

    # Convert <p><img ... alt="..."/></p> to <figure><img .../><figcaption>...</figcaption></figure>
    def img_to_fig(m):
        tag = m.group(1)
        alt_m = re.search(r'alt="([^"]*)"', tag)
        alt = alt_m.group(1) if alt_m else ""
        tag = tag.replace("<img ", '<img loading="lazy" ')
        return f"<figure>{tag}<figcaption>{alt}</figcaption></figure>"

    body = re.sub(r"<p>(<img [^>]+>)</p>", img_to_fig, body)

    # Add IDs to h2 and h3 and build TOC
    toc_links = []
    sec_idx = [0]

    def add_heading_id(m):
        level = m.group(1)
        inner = m.group(2)
        sec_idx[0] += 1
        sid = f"sec-{sec_idx[0]}"
        plain = re.sub(r"<[^>]+>", "", inner)
        cls = "toc-l2" if level == "2" else "toc-l3"
        toc_links.append(f'<a class="{cls}" href="#{sid}">{plain}</a>')
        return f'<h{level} id="{sid}">{inner}</h{level}>'

    body = re.sub(r"<h([23])>(.*?)</h\1>", add_heading_id, body, flags=re.S)

    html_out = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Báo cáo Phân tích Chuyên sâu Bộ dữ liệu CIRR</title>
<style>{CSS}</style>
</head>
<body>
<nav>
<h4>Mục lục Báo cáo</h4>
{chr(10).join(toc_links)}
</nav>
<main>
{body}
</main>
</body>
</html>
"""
    HTML_PATH.write_text(html_out, encoding="utf-8")
    print(f"[HTML] Saved {HTML_PATH}")


if __name__ == "__main__":
    main()
