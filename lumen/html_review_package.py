"""Self-Contained Interactive HTML Client-Review Package Exporter & Timecode Feedback CSV Importer."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import html
import json
from pathlib import Path
import shutil
from typing import Sequence


@dataclass(frozen=True)
class ReviewCommentItem:
    timecode_sec: float
    author: str
    category: str    # 'Edit' | 'Color' | 'Audio' | 'VFX' | 'Approved'
    note: str


def _fmt_tc(sec: float, fps: float = 30.0) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    f = int(round((sec - int(sec)) * fps)) % max(1, int(round(fps)))
    return f'{h:02d}:{m:02d}:{s:02d}:{f:02d}'


def export_interactive_html_review_package(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    project_title: str = 'CutCat Studio Review Cut',
    fps: float = 30.0,
    initial_comments: Sequence[ReviewCommentItem] = (),
    copy_video: bool = True,
) -> Path:
    """Export a zero-server portable HTML5 client-review package with interactive timecode annotations & CSV export."""
    src = Path(video_path)
    if not src.is_file():
        raise ValueError(f'Source review video not found: {src}')
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    if copy_video:
        vid_rel = src.name
        dst_vid = out_dir / vid_rel
        if src.resolve() != dst_vid.resolve():
            shutil.copy2(src, dst_vid)
    else:
        vid_rel = src.resolve().as_uri()

    seed_json = json.dumps([
        {'sec': round(float(c.timecode_sec), 3), 'author': c.author, 'category': c.category, 'note': c.note}
        for c in initial_comments
    ], ensure_ascii=False)

    safe_title = html.escape(project_title or 'CutCat Studio Review Cut')
    safe_vid = html.escape(vid_rel)
    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{safe_title} · CutCat Client Review</title>
<style>
  :root {{ --bg:#0d1018; --panel:#151a27; --border:#273046; --accent:#7c5cff; --text:#eef2ff; --muted:#94a3b8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; min-height:100vh; }}
  header {{ padding:14px 20px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:#111521; }}
  .badge {{ background:rgba(124,92,255,.18); color:#c4b5fd; border:1px solid rgba(124,92,255,.45); padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; }}
  main {{ flex:1; display:grid; grid-template-columns:1.6fr 1fr; gap:16px; padding:16px 20px; }}
  @media (max-width:920px) {{ main {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px; display:flex; flex-direction:column; gap:10px; }}
  video {{ width:100%; border-radius:8px; background:#000; max-height:66vh; }}
  .tc-bar {{ display:flex; align-items:center; justify-content:space-between; font-family:Consolas,monospace; font-size:15px; background:#0f131f; padding:8px 12px; border-radius:8px; border:1px solid var(--border); }}
  input, select, textarea {{ width:100%; background:#0f131f; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 10px; font-size:13px; }}
  button {{ background:var(--accent); color:#fff; border:none; border-radius:8px; padding:9px 14px; font-weight:600; cursor:pointer; }}
  button.secondary {{ background:#222a3d; color:#e2e8f0; }}
  .notes {{ flex:1; overflow-y:auto; max-height:46vh; display:flex; flex-direction:column; gap:8px; }}
  .note {{ background:#101420; border:1px solid var(--border); border-left:4px solid var(--accent); border-radius:8px; padding:10px; cursor:pointer; }}
  .note:hover {{ border-color:#7c5cff; }}
  .note-meta {{ display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:4px; }}
</style>
</head>
<body>
<header>
  <div><strong>{safe_title}</strong> <span style="color:var(--muted);font-size:12px;margin-left:8px;">CutCat Offline Review Package ({fps:.2f} fps)</span></div>
  <div style="display:flex;gap:8px;align-items:center;">
    <span class="badge" id="countBadge">0 Notes</span>
    <button class="secondary" onclick="exportCsv()">导出批注 CSV（导回剪辑猫时间线）</button>
  </div>
</header>
<main>
  <section class="card">
    <video id="vid" controls preload="metadata" src="{safe_vid}"></video>
    <div class="tc-bar">
      <span>TC: <strong id="tcDisplay">00:00:00:00</strong></span>
      <div style="display:flex;gap:6px;">
        <button class="secondary" onclick="stepFrame(-1)">-1 帧</button>
        <button class="secondary" onclick="stepFrame(1)">+1 帧</button>
      </div>
    </div>
  </section>
  <aside class="card">
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
      <input id="author" placeholder="审片人姓名 / Reviewer" value="Client" />
      <select id="category">
        <option value="Edit">剪辑 / Edit</option>
        <option value="Color">调色 / Color</option>
        <option value="Audio">音频 / Audio</option>
        <option value="VFX">特效 / VFX</option>
        <option value="Approved">通过 / Approved</option>
      </select>
    </div>
    <textarea id="noteText" rows="2" placeholder="在当前时间码写下修改意见..."></textarea>
    <button onclick="addNote()">+ 在当前时间码添加审片批注</button>
    <div class="notes" id="noteList"></div>
  </aside>
</main>
<script>
const FPS = {float(fps):.4f};
let notes = {seed_json};
const vid = document.getElementById('vid');
function fmtTc(sec) {{
  sec = Math.max(0, Number(sec) || 0);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = Math.floor(sec % 60);
  const f = Math.floor((sec - Math.floor(sec)) * FPS);
  return [h,m,s,f].map(v => String(v).padStart(2,'0')).join(':');
}}
function stepFrame(d) {{ vid.pause(); vid.currentTime = Math.max(0, vid.currentTime + d / FPS); }}
vid.addEventListener('timeupdate', () => {{ document.getElementById('tcDisplay').textContent = fmtTc(vid.currentTime); }});
function render() {{
  notes.sort((a,b) => a.sec - b.sec);
  document.getElementById('countBadge').textContent = notes.length + ' 条批注';
  const box = document.getElementById('noteList');
  box.innerHTML = '';
  notes.forEach((n, i) => {{
    const el = document.createElement('div');
    el.className = 'note';
    el.onclick = () => {{ vid.currentTime = n.sec; vid.pause(); }};
    el.innerHTML = '<div class="note-meta"><span><strong>' + fmtTc(n.sec) + '</strong> · ' + n.category + ' · ' + n.author + '</span><span onclick="event.stopPropagation();delNote(' + i + ')" style="color:#fb7185;">删除</span></div><div>' + n.note.replace(/</g,'&lt;') + '</div>';
    box.appendChild(el);
  }});
}}
function addNote() {{
  const text = document.getElementById('noteText').value.trim();
  if (!text) return;
  notes.push({{ sec: Number(vid.currentTime.toFixed(3)), author: document.getElementById('author').value.trim() || 'Client', category: document.getElementById('category').value, note: text }});
  document.getElementById('noteText').value = '';
  render();
}}
function delNote(i) {{ notes.splice(i, 1); render(); }}
function exportCsv() {{
  const rows = [['Timecode','Seconds','Author','Category','Comment']];
  notes.forEach(n => rows.push([fmtTc(n.sec), n.sec.toFixed(3), n.author, n.category, n.note]));
  const csv = rows.map(r => r.map(v => '"' + String(v).replace(/"/g,'""') + '"').join(',')).join('\\r\\n');
  const blob = new Blob(['\\ufeff' + csv], {{ type: 'text/csv;charset=utf-8;' }});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'cutcat_review_notes.csv'; a.click();
}}
render();
</script>
</body>
</html>
"""
    index_html = out_dir / 'index.html'
    index_html.write_text(page_html, encoding='utf-8')
    return index_html


def parse_review_feedback_csv(csv_path: str | Path) -> list[ReviewCommentItem]:
    """Parse returned client-review CSV annotations for importing back into CutCat timeline markers."""
    p = Path(csv_path)
    items: list[ReviewCommentItem] = []
    with p.open('r', encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sec_raw = (row.get('Seconds') or row.get('seconds') or '0').strip()
            try:
                sec = max(0.0, float(sec_raw))
            except ValueError:
                sec = 0.0
            note = (row.get('Comment') or row.get('Note') or row.get('note') or '').strip()
            if not note:
                continue
            items.append(ReviewCommentItem(
                timecode_sec=sec,
                author=(row.get('Author') or 'Client').strip() or 'Client',
                category=(row.get('Category') or 'Edit').strip() or 'Edit',
                note=note,
            ))
    items.sort(key=lambda c: c.timecode_sec)
    return items
