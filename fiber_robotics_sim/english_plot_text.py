"""English text layout only. Never change chart backgrounds or trace palettes."""
import re
import textwrap
from .i18n import english


def wrap(text, width):
    lines = []
    for line in re.split(r'<br\s*/?>|\n', text):
        bold = line.startswith('<b>') and line.endswith('</b>')
        plain = line[3:-4] if bold else line
        if '<' in plain:  # Preserve mathematical markup.
            lines.append(line)
        else:
            value = '<br>'.join(textwrap.wrap(plain, width, break_long_words=False, break_on_hyphens=False))
            lines.append('<b>' + value + '</b>' if bold else value)
    return '<br>'.join(lines)


def format_text(figure):
    layout = figure.get('layout', {})
    title = layout.get('title', {})
    original_title = title.get('text', '')
    if original_title:
        title['text'] = wrap(original_title, 58)
        title.update(automargin=True)
        if '<br>' in title['text']:
            margin = layout.setdefault('margin', {})
            margin['t'] = max(margin.get('t', 0), 40 + 24 * (title['text'].count('<br>') + 1))
    for trace in figure.get('data', []):
        if isinstance(trace.get('name'), str):
            trace['name'] = wrap(trace['name'], 36)
    matching_title = original_title.replace('<br>', ' ')
    overview = matching_title == english('从复装到步态：可更换足底组件一图读懂')
    component = matching_title == english('足底组件数字样机：结构、受力、密封与信号分层可读')
    short = {
        '可更换耐磨外底 / 分区传力模块': 'Replaceable outsole /<br>load-transfer modules',
        '柔性隔离膜：受力与密封分离': 'Isolation membrane:<br>load transfer / sealing',
        '固定光纤感知芯：FBG 与布线通道': 'Fixed sensing core:<br>FBGs + fiber routing',
        '基板 / 轴向限位台阶': 'Baseplate / axial stop',
        '定位柱 + 锁止件\n控制复装位置': 'Locating pins + locks:<br>set reassembly position',
        '复装方向': 'Reassembly ↓',
        '感知芯不随外底更换': 'Sensing core stays in place',
        '温度补偿后比较空载基线': 'Compare unloaded baselines<br>after temperature compensation',
        '<b>装配预测通过</b>': '<b>Predicted<br>assembly pass</b>',
        '<b>空载自检\n（必须卸载）</b>': '<b>Unloaded self-check<br>(remove load first)</b>',
        '<b>载荷 / 步态读取</b>': '<b>Load / gait<br>readout</b>',
    }
    short = {english(k): v for k, v in short.items()}
    short.update({v: v for v in list(short.values())})
    for annotation in layout.get('annotations', []):
        text = annotation.get('text', '')
        annotation['text'] = short.get(text, wrap(text, 28 if overview else 40)) if overview else wrap(text, 40)
        if overview:
            x, y = annotation.get('x'), annotation.get('y')
            if (x, y) == (29, 61):
                annotation.update(x=16, y=63, ax=0, ay=0, showarrow=False)
            if (x, y) == (16, 85):
                annotation.update(ax=0, ay=0, showarrow=False)
                annotation.setdefault('font', {})['color'] = '#173445'
            if y == 98 or (annotation.get('yref') == 'paper' and y == -.08):
                annotation.update(text=wrap(text, 95), xref='paper', yref='paper', x=0, y=-.08,
                                  xanchor='left', yanchor='top', align='left')
                annotation.setdefault('font', {}).pop('color', None)  # Inherit theme on the bare canvas.
                layout.setdefault('margin', {})['b'] = 100
                layout['height'] = max(layout.get('height', 610), 710)
            if y in (11, 32.5) and annotation.get('text'):
                # Dark text on the existing teal status/readout boxes only.
                if x in (48, 65, 88):
                    annotation.setdefault('font', {})['color'] = '#08131b'
        if component and (annotation.get('y') in (8, 98) or
                          (annotation.get('yref') == 'paper' and annotation.get('y') in (-.14, 1.03))):
            bottom = annotation['y'] in (8, -.14)
            annotation.update(text=wrap(text, 88), xref='paper', yref='paper', x=0,
                              y=-.14 if bottom else 1.03, xanchor='left',
                              yanchor='top' if bottom else 'bottom', align='left')
            annotation.setdefault('font', {}).pop('color', None)
            layout.setdefault('margin', {}).update(t=140, b=130)
            layout['height'] = max(layout.get('height', 570), 750)
    if overview:
        for trace in figure.get('data', []):
            if trace.get('text') == ['CoP']:
                trace.setdefault('textfont', {})['color'] = '#173445'
    return figure
