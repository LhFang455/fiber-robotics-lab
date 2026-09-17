"""Portable Chinese instructions; download only, without adding a heavy UI view."""
import html
import io
import re
from functools import lru_cache
from pathlib import Path
import streamlit as st

SOURCE = Path(__file__).resolve().parents[1] / "docs" / "STEP_BY_STEP_GUIDE.md"


def inline(text):
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)


@lru_cache(maxsize=2)
def manual_html(source):
    # The authored source uses headings, paragraphs and numbered lists only.
    blocks, contents = [], []
    for block in re.split(r"\n\s*\n", source.strip()):
        if block.startswith("#"):
            match = re.fullmatch(r"(#{1,3}) (.+)", block)
            if match is None:
                raise ValueError("Unsupported manual heading")
            level, title = len(match[1]), match[2]
            anchor = "manual-title" if level == 1 else f"section-{len(contents)}"
            if level > 1:
                contents.append((anchor, title))
            blocks.append(f'<h{level} id="{anchor}">{inline(title)}</h{level}>')
        elif re.match(r"\d+\. ", block):
            lines = block.splitlines()
            if not all(re.match(r"\d+\. ", line) for line in lines):
                raise ValueError("Unsupported manual list")
            start = int(lines[0].split(".", 1)[0])
            blocks.append(f'<ol start="{start}">' + "".join(
                "<li>" + inline(line.split(". ", 1)[1]) + "</li>" for line in lines) + "</ol>")
        else:
            blocks.append("<p>" + inline(block) + "</p>")
    toc = "".join(f'<a href="#{anchor}">{html.escape(title)}</a>' for anchor, title in contents)
    return ('''<!doctype html><html lang="zh-Hans"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>光纤机器人传感仿真实验室 · 逐步操作手册</title>
<style>body{margin:0;color:#173047;background:#f4f7fa;font:17px/1.85 system-ui,sans-serif}
nav{position:fixed;inset:0 auto 0 0;width:260px;padding:24px;overflow:auto;background:#e7eef4}
nav a{display:block;color:#174e70;text-decoration:none;margin:8px 0;font-size:14px}
main{max-width:900px;margin-left:310px;padding:32px 48px;background:white}
h1{font-size:30px}h2{border-top:2px solid #bed7df;padding-top:24px;margin-top:44px;font-size:24px}
h3{font-size:20px}li{padding:5px 0}code{background:#eef2f5;padding:2px 5px;overflow-wrap:anywhere}
@media(max-width:850px){nav{position:static;width:auto}main{margin:0;padding:22px}}
@media print{nav{display:none}main{margin:0;max-width:none;padding:0}body{font-size:11pt;background:white}h2,h3{break-after:avoid}li{break-inside:avoid}@page{margin:18mm}}
</style><nav aria-label="章节目录"><strong>章节目录</strong>''' + toc + '</nav><main>' + "\n".join(blocks) + '</main></html>').encode("utf-8")


def render_download():
    document = manual_html(SOURCE.read_text(encoding="utf-8"))
    # Explicitly Chinese content: pass a file object so display localization
    # does not partially translate the authored manual or rewrite its commands.
    st.download_button("下载使用手册", io.BytesIO(document),
                       file_name="fiber_robotics_step_by_step_zh.html", mime="text/html",
                       key="download_user_manual", on_click="ignore", width="content")
