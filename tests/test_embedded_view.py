import base64
import json
import re

from fiber_robotics_sim import embedded_view


def config_from_markup(markup):
    return json.loads(re.search(r"const config = (.*);", markup).group(1))


def test_isolated_frame_preserves_unicode_and_script_content():
    document = '<html><body>三轴力<script>const x = "</script>";</script></body></html>'
    markup = embedded_view.frame_html(document, key="taxel", title="三轴演示")
    config = config_from_markup(markup)
    assert config["title"] == "三轴演示"
    assert config["source"].startswith("data:text/html;charset=utf-8;base64,")
    decoded = base64.b64decode(config["source"].split(",", 1)[1]).decode()
    assert decoded.startswith(document)
    assert "fiber-frame-height" in decoded
    assert config["autoHeight"] is True
    assert '<iframe srcdoc=' not in markup


def test_fixed_height_view_keeps_its_original_dimensions():
    markup = embedded_view.frame_html("<svg></svg>", key="chain", height=220, title="感知链")
    config = config_from_markup(markup)
    assert config["height"] == 220
    assert config["autoHeight"] is False
    decoded = base64.b64decode(config["source"].split(",", 1)[1]).decode()
    assert decoded.startswith("<svg></svg>")
    assert "html{background:#0e1117}" in decoded
    assert "fiber-frame-height" not in decoded


def test_frame_identity_is_stable_per_slot_and_distinct_between_slots():
    a = config_from_markup(embedded_view.frame_html("A", key="a"))
    changed = config_from_markup(embedded_view.frame_html("B", key="a"))
    other = config_from_markup(embedded_view.frame_html("A", key="b"))
    assert a["id"] == changed["id"]
    assert a["id"] != other["id"]
    assert a["source"] != changed["source"]


def test_lazy_frames_wait_for_visibility_reuse_and_cleanup(tmp_path):
    import shutil
    import subprocess
    node = shutil.which('node')
    if not node:
        import pytest
        pytest.skip('Node is required for the iframe lifecycle check')
    template = embedded_view.Path(embedded_view.__file__).with_name('embedded_view.html').read_text()
    script = re.search(r'<script>(.*?)</script>', template, re.S)[1]
    harness = r'''
const assert = require('node:assert/strict');
const vm = require('node:vm');
const template = TEMPLATE;
let created=0, intersection, mutation;
const mount={child:null,querySelector(){return this.child},replaceChildren(frame){if(this.child)this.child.isConnected=false;this.child=frame}};
const context={window:{addEventListener(){}},document:{body:{},getElementById(){return mount},createElement(){created++;return {dataset:{},style:{},isConnected:true,setAttribute(){}}}},
 requestAnimationFrame:fn=>fn(),IntersectionObserver:class{constructor(fn){intersection=fn;this.targets=new Set()}observe(x){this.targets.add(x)}unobserve(x){this.targets.delete(x)}},
 MutationObserver:class{constructor(fn){mutation=fn}observe(){}}};
vm.createContext(context);
const run=source=>vm.runInContext(template.replace('__CONFIG__',JSON.stringify({id:'sample',title:'Demo',height:650,autoHeight:true,source})),context);
run('first');const first=mount.child;
assert.equal(first.src,undefined);assert.equal(context.window.__fiberLazyViews.pending.size,1);
intersection([{isIntersecting:false,target:first}]);assert.equal(first.src,undefined);
intersection([{isIntersecting:true,target:first}]);assert.equal(first.src,'first');
assert.equal(context.window.__fiberLazyViews.pending.size,0);
run('first');assert.equal(created,1);assert.equal(mount.child,first);
run('second');assert.equal(created,2);assert.equal(mount.child.src,undefined);
const second=mount.child;second.isConnected=false;mutation();
assert.equal(context.window.__fiberLazyViews.pending.size,0);
assert.equal(second.__fiberSource,undefined);
// Fallback still loads on browsers without IntersectionObserver.
delete context.window.__fiberLazyViews;delete context.IntersectionObserver;
run('third');assert.equal(mount.child.src,'third');
'''.replace('TEMPLATE', json.dumps(script))
    path = tmp_path / 'lazy-frames.cjs'
    path.write_text(harness)
    subprocess.run([node, str(path)], check=True, capture_output=True, text=True)
