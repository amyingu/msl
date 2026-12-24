"""Run /usr/bin/python3 experiment/weak_formal/merge_reports.py after seven_overview."""
import csv
import subprocess
import tempfile
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

root = Path(__file__).resolve().parent/'results/seed_study'
out = root/'seven_tta'
data = dict(pamap2='PAMAP2', dsads='DSADS', cremad='CREMA-D', uci_har='UCI-HAR',
            kuhar='KU-HAR', mhealth='MHEALTH')
clocks = {'training':'协同训练', 'end-to-end':'端到端'}
seeds = [1,42,7,3407,101,202,303]
pdfmetrics.registerFont(TTFont('cn','/usr/share/fonts/truetype/arphic/ukai.ttc'))


def curves(root=root, out=out):
    files = [out/'overview/curves'/f'{k}.pdf' for k in clocks]
    titles = ['Mean | '+k for k in clocks]
    for variant in ['full200','budget','budget_zoom','budget_lines','budget_lines_zoom']:
        for s in seeds:
            for clock in clocks:
                files.append(root/str(s)/clock/(variant+'.pdf'))
                titles.append(f'{variant} | Seed {s} | {clock}')
    with tempfile.TemporaryDirectory() as tmp:
        marks = Path(tmp)/'index.ps'
        marks.write_text('\n'.join(f'[ /Title ({t}) /Page {i} /OUT pdfmark'
                                   for i,t in enumerate(titles,1)))
        subprocess.run(['gs','-q','-dBATCH','-dNOPAUSE','-sDEVICE=pdfwrite',
                        '-sOutputFile='+str(out/'accuracy_curves.pdf'),*files,marks], check=True)


def read(file):
    with file.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def tables(out=out, prefix=""):
    c = Canvas(str(out/'target_latency.pdf'), pagesize=(1080,800))
    c.setTitle(prefix+'七种子首次达标时延')
    def text(x,y,v,size=12,font='cn',color='#173652'):
        c.setFont(font,size)
        c.setFillColor(color)
        c.drawCentredString(x,y,v)

    def page(title):
        key = str(c.getPageNumber())
        c.bookmarkPage(key)
        c.addOutlineEntry(title,key)
        text(540,761,prefix+title,22)
        text(540,735,'单位为模拟秒，取第 0 至 200 轮首次达标时间。均值仅计入达标种子，绿色标出每个种子的最短时间及全部达标方法中的最小均值。',13)
        text(540,17,'MSL 使用 Warm-20 + decay。横线表示未达标或统计量不可用。括号内为达标种子数，未标注时均值覆盖全部七个种子。       '+key+' / 26',12)

    def row(y,values,kind='',best=()):
        bg = {'head':'#193958','avg':'#d6e8f8','alt':'#eff5fa'}.get(kind,'#ffffff')
        c.setFillColor(bg)
        c.rect(27,y-4,1026,15,fill=1,stroke=0)
        for j,v in enumerate(values):
            font = 'cn' if not v.isascii() else 'Helvetica-Bold' if j in best or kind in ('head','avg') else 'Helvetica'
            color = '#ffffff' if kind=='head' else '#00744d' if j in best else '#173652'
            text(84+j*114,y,v,11.5,font,color)

    for clock,title in clocks.items():
        page(title+'   /   七种子平均时延')
        rows = read(out/'overview/tables'/(clock+'.csv'))
        methods = list(rows[0])[2:10]
        assert len(rows)==36
        row(700,['数据集 / 目标']+methods,'head')
        for i,r in enumerate(rows):
            counts = [int(r[m+' 达标数']) for m in methods]
            vals = [float(r[m]) if r[m] else None for m in methods]
            best = min((v for v,n in zip(vals,counts) if n==7),default=None)
            cells = ['-' if not n else f'{v:.2f}'+(f' ({n}/7)' if n<7 else '') for n,v in zip(counts,vals)]
            row(683-i*17-i//6*6,[r['数据集']+' / '+r['目标精度']]+cells,
                'alt' if i//6%2==0 else '',[j+1 for j,v in enumerate(vals) if counts[j]==7 and v==best])
        c.showPage()
    for d,name in data.items():
        for clock,title in clocks.items():
            rows = read(out/'by_dataset'/f'{d}-{clock}.csv')
            assert len(rows)==66 and list(rows[0])[2:]==methods
            for start in [0,33]:
                page(f"{name}   /   {title}   /   {rows[start]['目标精度']} - {rows[start+32]['目标精度']}")
                for block in range(3):
                    pos = start+block*11
                    group = rows[pos:pos+11]
                    y = 700-block*224
                    row(y,['目标 '+group[0]['目标精度']]+methods,'head')
                    for i,r in enumerate(group):
                        vals = [float(r[m]) if r[m] else None for m in methods]
                        eligible = [j for j,m in enumerate(methods) if vals[j]!=None and
                                    (i<7 or (i==7 and group[-1][m]=='7'))]
                        best = min((vals[j] for j in eligible),default=None)
                        cells = ['-' if v is None else f'{v:.2f}' if i!=10 else f'{int(v)}/7' for v in vals]
                        row(y-17*(i+1),[('种子 ' if i<7 else '')+r['种子 / 统计量']]+cells,
                            'avg' if i==7 else 'alt' if i%2==0 else '',
                            [j+1 for j in eligible if vals[j]==best])
                c.showPage()
    c.save()


if __name__=='__main__':
    tables()
    curves()
