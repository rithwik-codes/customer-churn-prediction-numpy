"""Render the trusted notebook as one local, script-free HTML document."""
from html import escape
from pathlib import Path
import mistune
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter

def export_html(book):
    md = mistune.create_markdown(escape=True)
    fmt = HtmlFormatter(style="friendly")
    css = """
    *{box-sizing:border-box}body{margin:0;background:#f2f6f7;color:#162f49;font:17px/1.55 system-ui,sans-serif}
    main{width:min(1080px,100%);margin:auto;background:white;padding:3vw 5vw}
    header{background:#122d48;color:white;font-weight:600;letter-spacing:2px;padding:16px;text-align:center;font-size:13px}
    h1{font-size:2.1em;line-height:1.1}h2{border-top:1px solid #cbd6da;padding-top:22px;color:#076d68}
    h3{color:#076d68}a{color:#006966}pre,code{font:14px/1.55 Consolas,monospace}
    p{overflow-wrap:anywhere}pre{margin:0}article{margin:24px 0;border:1px solid #dae3e7;border-radius:8px;overflow:hidden}
    .highlight,.out{padding:14px;overflow:auto}.out{border-left:4px solid #028677}
    .out pre{white-space:pre-wrap}small{display:block;padding:5px 14px;font-weight:bold;color:#52718b}
    img{width:100%;height:auto}table{font-size:14px;border:0;border-collapse:collapse;text-align:right}
    th,td{border:none;padding:6px 9px;white-space:nowrap}tr:nth-child(odd){background:#ecf5f5}
    thead tr{background:#173858!important;color:white}@media print{article{break-inside:avoid}pre{white-space:pre-wrap}}
    """
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
           '<title>Customer churn | Executed notebook</title><style>'+fmt.get_style_defs('.highlight')+css+'</style>',
           '<header>OPTION 2 &nbsp; / &nbsp; EXECUTED NOTEBOOK &nbsp; / &nbsp; READ-ONLY PREVIEW</header><main>']
    for c in book.cells:
        if c.cell_type=="markdown":
            parts.append(md(c.source))
            continue
        parts.append(f'<article><small>IN [{c.execution_count}]</small>'+highlight(c.source,PythonLexer(),fmt))
        for o in c.outputs:
            d=o.get("data",{})
            if "image/png" in d:
                body='<img alt="Notebook figure from cell '+str(c.execution_count)+'" src="data:image/png;base64,'+d["image/png"]+'">'
            elif "text/html" in d:
                body=d["text/html"]
            else:
                body="<pre>"+escape(o.get("text", d.get("text/plain","")))+"</pre>"
            parts.append('<div class="out">'+body+'</div>')
        parts.append('</article>')
    Path('Churn_Prediction.html').write_text('\n'.join(parts)+'</main></html>',encoding="utf-8")
