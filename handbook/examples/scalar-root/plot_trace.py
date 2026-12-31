"""Plot real scalar-root callback traces only, after independently verified run.
No synthetic data fallback. All run files are private generated artifacts.
Run: python plot_trace.py /path/to/validated/plot-receipt.json
Receipt schema is specified in README.md; a native runner/peer must produce it.
"""
from pathlib import Path
import csv, hashlib, json, math, sys
if not __debug__: raise RuntimeError('optimized Python is unsupported')
if len(sys.argv)!=2: raise SystemExit(__doc__)
receipt_path=Path(sys.argv[1]).resolve(strict=True)
base=receipt_path.parent
r=json.loads(receipt_path.read_text(encoding='utf-8'))
def fail(s): raise RuntimeError(s)
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def member(rec):
    p=(base/rec['relative_path']).resolve(strict=True)
    if not p.is_relative_to(base) or p==receipt_path or not p.is_file(): fail('unsafe evidence path')
    if len(rec['sha256'])!=64 or digest(p)!=rec['sha256'] or p.stat().st_size!=rec['bytes']: fail('evidence hash drift')
    return p
if r.get('kind')!='SCALAR_ROOT_HANDBOOK_ACTUAL_VERIFIED_RUN' or r.get('run_exit')!=0 or r.get('independent_validation')!='GREEN': fail('actual verified run required')
if r.get('owner_cpp_sha256')!='ed393ac5b0f3b68e480b1581a86c3e01c5dd850c53d626a9d38fbad882211101': fail('unsupported owner source')
if r.get('public_header_sha256')!='b3f1064c876ac364e8fca797457f53add18ab9173eb5663705405f515f25e64d': fail('unsupported header source')
if r.get('example_cpp_sha256')!=digest(Path(__file__).with_name('example.cpp')): fail('example source drift')
trace=member(r['actual_trace_csv']); terminal=member(r['actual_terminal_csv'])
for artifact in ['native_command_log','native_link_and_dependency_proof','independent_run_proof','actual_executable']:
    member(r[artifact])
with trace.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f));
with terminal.open(newline='',encoding='utf-8') as f: summaries=list(csv.DictReader(f));
cases={'affine':'success','cosine':'success','same_sign':'infeasible','adjacent':'tolerance_not_met'}
if len(summaries)!=4 or {x['case'] for x in summaries}!=set(cases): fail('terminal cases')
sum_by={x['case']:x for x in summaries}
by={c:[] for c in cases}
for row in rows:
    c=row['case']; i=int(row['call']); x=float(row['x']); y=float(row['residual'])
    if c not in cases or i!=len(by[c])+1 or not (math.isfinite(x) and math.isfinite(y)): fail('invalid trace')
    by[c].append((i,x,y))
for c,s in sum_by.items():
    tr=by[c]
    if not tr or s['status']!=cases[c] or len(tr)!=int(s['evaluations']): fail('terminal/trace parity')
    est,res=float(s['estimate']),float(s['residual'])
    if not any((est,res)==(x,y) for _,x,y in tr): fail('estimate not sampled')
    if s['bracketed']!=('0' if c=='same_sign' else '1'): fail('bracket status')
    if not float(s['lower'])<=est<=float(s['upper']): fail('estimate outside retained interval')
if by['affine']!=[(1,-2.,-3.25),(2,4.,2.75),(3,1.25,0.)]: fail('affine known answer')
if len(by['same_sign'])!=2 or len(by['adjacent'])!=2: fail('negative control chronology')
if not abs(float(sum_by['cosine']['estimate'])-.7390851332151607)<2e-12: fail('cosine known answer')
# Plot only after the actual run proof and all inputs passed source and trace checks.
# ReportLab and pypdf are preinstalled in the validated runtime. No installation.
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from pypdf import PdfReader
import reportlab
out=base/'scalar-root-trace.pdf'
INK='#253544'; GRID='#D9E1E7'; BLUE='#0072B2'; ORANGE='#D55E00'
# Explicit fixed page/axes design: only actual callback points; affine and cosine.
with out.open('xb') as f:
    page=canvas.Canvas(f,pagesize=(612,440),invariant=1,pageCompression=1)
    page.setTitle('Actual ControlLibrary scalar-root callback chronology')
    page.setAuthor('ControlLibrary handbook')
    page.setFillColor(HexColor(INK));page.setFont('Helvetica-Bold',14)
    page.drawString(33,413,'Actual ControlLibrary callback chronology')
    page.setFont('Helvetica',9);page.drawString(33,398,'Verified public API run; sampled values, not interpolated estimates.')
    def panel(x0,y0,w,h,case,kind,coords):
        calls,xs,ys=zip(*coords);values=xs if kind=='x' else ys
        lo=min(values);hi=max(values);span=hi-lo
        pad=.09*span if span else max(1e-12,.1*abs(lo));lo-=pad;hi+=pad
        left=x0+44;right=x0+w-12;bottom=y0+28;top=y0+h-22
        require_panel=math.isfinite(lo) and math.isfinite(hi) and lo<hi and len(calls)>=2 and calls[-1]>calls[0]
        if not require_panel:fail('invalid actual plot range')
        xx=lambda i:left+(i-calls[0])/(calls[-1]-calls[0])*(right-left)
        yy=lambda val:bottom+(val-lo)/(hi-lo)*(top-bottom)
        page.setFont('Helvetica-Bold',10);page.setFillColor(HexColor(INK));page.drawString(left,top+8,case.capitalize()+(' : evaluated x' if kind=='x' else ' : sampled f(x)'))
        page.setFont('Helvetica',8);page.setLineWidth(.45);page.setStrokeColor(HexColor(GRID))
        for i in range(3):
            value=lo+(hi-lo)*i/2;value_y=yy(value);page.line(left,value_y,right,value_y)
            page.setFillColor(HexColor(INK));page.drawRightString(left-5,value_y-3,f'{value:.3g}')
        if lo<=0<=hi:
            page.setStrokeColor(HexColor('#76828B'));page.setDash(2,2);page.line(left,yy(0),right,yy(0));page.setDash()
        page.setStrokeColor(HexColor(INK));page.setLineWidth(.65);page.line(left,bottom,left,top);page.line(left,bottom,right,bottom)
        ticks=sorted({calls[0],calls[(len(calls)-1)//2],calls[-1]})
        for i in ticks:
            px=xx(i);page.line(px,bottom,px,bottom-3);page.drawCentredString(px,bottom-12,str(i))
        page.drawCentredString((left+right)/2,bottom-23,'Callback evaluation')
        color=HexColor(BLUE if kind=='x' else ORANGE);page.setStrokeColor(color);page.setFillColor(color);page.setLineWidth(1.25)
        path=page.beginPath();path.moveTo(xx(calls[0]),yy(values[0]))
        for i,v in zip(calls[1:],values[1:]):path.lineTo(xx(i),yy(v))
        page.drawPath(path)
        for i,v in zip(calls,values):page.circle(xx(i),yy(v),2.6,stroke=0,fill=1)
    for i,c in enumerate(('affine','cosine')):
        x=31+i*278;panel(x,217,270,166,c,'x',by[c]);panel(x,36,270,166,c,'residual',by[c])
    page.setFillColor(HexColor(INK));page.setFont('Helvetica',8);page.drawString(33,15,'Actual observed callback chronology; analytical reference and exact receipt retained separately.')
    page.showPage();page.save()
reader=PdfReader(str(out))
if len(reader.pages)!=1 or tuple(float(x) for x in reader.pages[0].mediabox[2:])!=(612.,440.):fail('unexpected generated figure geometry')
resources=reader.pages[0]['/Resources'];xobj=resources.get('/XObject')
if xobj:fail('unexpected raster/external object in vector figure')
proof={'kind':'TRACE_FIGURE_FROM_ACTUAL_VERIFIED_RUN','run_receipt_sha256':digest(receipt_path),'trace_sha256':digest(trace),'figure_sha256':digest(out),'figure_bytes':out.stat().st_size,'renderer':'ReportLab','renderer_version':reportlab.Version,'one_page_vector_no_XObject':True}
with (base/'trace-figure-proof.json').open('x',encoding='utf-8') as f: json.dump(proof,f,sort_keys=True,indent=2)
print(json.dumps(proof,sort_keys=True))
